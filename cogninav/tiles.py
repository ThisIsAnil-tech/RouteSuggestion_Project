"""Lazy map tiles: build a ~33 km square of road graph from Overture on first use,
cache it (in MongoDB when configured, else on disk), keep a few in memory, and
assemble the tiles a trip needs into a RoadMap. Lets the app route anywhere the
data covers without shipping a nationwide graph.

Enabled when LAZY_TILES=1. The first trip in a new area waits ~30-60 s while its
tiles build; after that they are served from the cache.
"""
import io
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import overture as ov
from .routing import NoRoute, RoadMap

STEP = 0.30                                   # tile size in degrees (~33 km)
MARGIN = 0.03                                 # grow a trip's box so edge routes still work
TILE_KEYS = ("u", "v", "cls", "flag", "length", "name", "names", "geo_off", "geo_pts", "cid", "cid_xy")


def tile_of(lon, lat):
    return int(np.floor(lon / STEP)), int(np.floor(lat / STEP))


def tile_bbox(ix, iy):
    return [ix * STEP, iy * STEP, (ix + 1) * STEP, (iy + 1) * STEP]


def tiles_covering(points, margin=MARGIN):
    lons = [p[1] for p in points]
    lats = [p[0] for p in points]
    x0, y0 = tile_of(min(lons) - margin, min(lats) - margin)
    x1, y1 = tile_of(max(lons) + margin, max(lats) + margin)
    return [(ix, iy) for ix in range(x0, x1 + 1) for iy in range(y0, y1 + 1)]


def build_tile(ix, iy, release=ov.DEFAULT_RELEASE):
    """Fetch and build one tile's roads and places. Slow: this hits Overture S3."""
    bbox = tile_bbox(ix, iy)
    with ThreadPoolExecutor(3) as ex:
        seg = ex.submit(ov.fetch, release, "theme=transportation/type=segment", bbox, ov.SEG_COLS)
        div = ex.submit(ov.fetch, release, "theme=divisions/type=division", bbox,
                        ["geometry", "bbox", "subtype", "names"])
        poi = ex.submit(ov.fetch, release, "theme=places/type=place", bbox,
                        ["geometry", "bbox", "names", "basic_category", "confidence"])
        edges = ov.build_edges(seg.result())
        places = ov.build_places(div.result(), poi.result())
    edges["places"] = places
    return edges


def pack_tile(tile):
    """Tile -> bytes (arrays) + places list, for the cache."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: tile[k] for k in TILE_KEYS})
    return buf.getvalue(), tile["places"]


def unpack_tile(blob, places):
    z = np.load(io.BytesIO(blob), allow_pickle=False)
    tile = {k: z[k] for k in TILE_KEYS}
    tile["places"] = places
    return tile


def assemble(tiles):
    """Join tiles into the array pack RoadMap.from_arrays expects. Junctions shared
    across tiles (same connector id) merge, then only the largest strongly-connected
    component is kept, so every point in the region can reach every other."""
    name_id = {"": 0}
    names_list = [""]
    cid_xy = {}
    cls, flag, length, name, lines = [], [], [], [], []
    us, vs = [], []
    for t in tiles:
        for c, xy in zip(t["cid"].tolist(), t["cid_xy"]):
            cid_xy.setdefault(c, xy)
        remap = np.empty(len(t["names"]), np.int32)
        for i, nm in enumerate(t["names"]):
            nm = str(nm)
            if nm not in name_id:
                name_id[nm] = len(names_list)
                names_list.append(nm)
            remap[i] = name_id[nm]
        off, pts = t["geo_off"], t["geo_pts"]
        us.append(t["u"]); vs.append(t["v"])
        cls.append(t["cls"]); flag.append(t["flag"]); length.append(t["length"])
        name.append(remap[t["name"]])
        lines += [pts[off[e]:off[e + 1]] for e in range(len(t["u"]))]
    cids = np.fromiter(cid_xy, np.int64, len(cid_xy))
    idx = {int(c): i for i, c in enumerate(cids)}
    node = np.array([cid_xy[int(c)] for c in cids], np.int32)
    g = np.vectorize(idx.get)
    uu, vv = g(np.concatenate(us)).astype(np.int32), g(np.concatenate(vs)).astype(np.int32)
    cls = np.concatenate(cls); flag = np.concatenate(flag)
    length = np.concatenate(length); name = np.concatenate(name)
    n = len(node)
    f, b = (flag & 1) > 0, (flag & 2) > 0
    s, dst = np.r_[uu[f], vv[b]], np.r_[vv[f], uu[b]]
    _, lab = connected_components(csr_matrix((np.ones(len(s)), (s, dst)), (n, n)),
                                  directed=True, connection="strong")
    good = lab == np.bincount(lab).argmax()
    ke = np.flatnonzero(good[uu] & good[vv])
    remap = (np.cumsum(good) - 1).astype(np.int32)
    lines = [lines[i] for i in ke]
    flat = np.vstack(lines) if lines else np.zeros((0, 2), np.int32)
    return {"node": node[good], "names": np.array(names_list), "classes": np.array(ov.CLASSES),
            "u": remap[uu[ke]], "v": remap[vv[ke]], "cls": cls[ke], "flag": flag[ke],
            "length": length[ke], "name": name[ke],
            "geo_off": np.cumsum([0] + [len(x) for x in lines]).astype(np.int32),
            "geo_delta": np.diff(flat, axis=0, prepend=np.zeros((1, 2), np.int32)).astype(np.int32)}


class TileCache:
    """Builds each tile once and remembers it. Stored tiles survive restarts in Mongo
    (or a disk folder); a small set stays decoded in memory."""

    def __init__(self, mongo_db=None, dirpath=None, release=ov.DEFAULT_RELEASE,
                 mem_tiles=24, builder=build_tile):
        self.release, self.builder = release, builder
        self.col = mongo_db["tiles"] if mongo_db is not None else None
        self.dir = Path(dirpath) if dirpath else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.mem = OrderedDict()
        self.mem_cap = mem_tiles
        self.gate = threading.Lock()
        self.locks = {}

    def _load_store(self, key):
        if self.col is not None:
            d = self.col.find_one({"_id": key, "release": self.release})
            return unpack_tile(bytes(d["blob"]), d["places"]) if d else None
        if self.dir:
            f = self.dir / f"{self.release}_{key}.npz"
            pf = self.dir / f"{self.release}_{key}.json"
            if f.exists():
                return unpack_tile(f.read_bytes(), json.loads(pf.read_text()))
        return None

    def _save_store(self, key, blob, places):
        if self.col is not None:
            self.col.replace_one({"_id": key}, {"_id": key, "release": self.release,
                                 "built": time.time(), "blob": blob, "places": places}, upsert=True)
        elif self.dir:
            (self.dir / f"{self.release}_{key}.npz").write_bytes(blob)
            (self.dir / f"{self.release}_{key}.json").write_text(json.dumps(places))

    def _remember(self, key, tile):
        self.mem[key] = tile
        self.mem.move_to_end(key)
        while len(self.mem) > self.mem_cap:
            self.mem.popitem(last=False)

    def get(self, ix, iy):
        key = f"{ix},{iy}"
        with self.gate:
            if key in self.mem:
                self.mem.move_to_end(key)
                return self.mem[key]
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:                             # one builder per tile; others wait here
            if key in self.mem:
                return self.mem[key]
            tile = self._load_store(key)
            if tile is None:
                built = self.builder(ix, iy, self.release)
                blob, places = pack_tile(built)
                self._save_store(key, blob, places)
                tile = unpack_tile(blob, places)
            with self.gate:
                self._remember(key, tile)
            return tile


class RegionProvider:
    """Serves a RoadMap for a trip's area and searches places near a point. Assembled
    regions are cached by their tile set, so repeat trips in one area are instant."""

    def __init__(self, cache, mem_regions=6):
        self.cache = cache
        self.regions = OrderedDict()
        self.cap = mem_regions
        self.lock = threading.Lock()

    def _region(self, keys):
        ckey = tuple(sorted(keys))
        with self.lock:
            if ckey in self.regions:
                self.regions.move_to_end(ckey)
                return self.regions[ckey]
        tiles = [self.cache.get(ix, iy) for ix, iy in ckey]
        road = RoadMap.from_arrays(assemble(tiles))
        places = [p for t in tiles for p in t["places"]]
        region = (road, places)
        with self.lock:
            self.regions[ckey] = region
            self.regions.move_to_end(ckey)
            while len(self.regions) > self.cap:
                self.regions.popitem(last=False)
        return region

    def router_for(self, points):
        keys = tiles_covering(points)
        if not keys:
            raise NoRoute("That point is outside the mapped area.")
        return self._region(keys)[0]

    def places_near(self, lat, lon, q, limit=8):
        q = q.lower().strip()
        if len(q) < 2:
            return []
        items = self._region([tile_of(lon, lat)])[1]
        hits = []
        for name, kind, plat, plon, rank in items:
            low = name.lower()
            at = low.find(q)
            if at < 0:
                continue
            word = at == 0 or not low[at - 1].isalnum()
            hits.append((0 if low == q else 1 if at == 0 else 2 if word else 3,
                         rank, len(name), name, kind, plat, plon))
        hits.sort()
        return [dict(name=h[3], kind=h[4], lat=h[5], lon=h[6]) for h in hits[:limit]]
