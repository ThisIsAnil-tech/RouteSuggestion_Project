"""Read road segments and places from the public Overture Maps S3 bucket, and turn
them into compact arrays. Used both by tools/build_map.py (offline city pack) and,
when lazy tiles are enabled, by cogninav/tiles.py at run time.

Road data (c) OpenStreetMap contributors and Overture Maps Foundation, ODbL.
"""
import hashlib
import io
import math
import re
import struct
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com/"
DEFAULT_RELEASE = "2026-12-16.0"
CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "unclassified", "residential", "living_street"]
PLACE_KINDS = {"college_university", "hospital", "shopping_mall", "movie_theater",
               "high_school", "historic_site", "government_office", "train_station",
               "metro_station", "airport", "park", "stadium_arena", "bus_station"}
SEG_COLS = ["geometry", "bbox", "subtype", "class", "names", "connectors",
            "access_restrictions", "road_flags"]


class HttpFile(io.RawIOBase):
    """Seekable file over HTTP range requests, so only needed row groups are read."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else n
        if n == 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(req, timeout=120).read()
                break
            except OSError:
                if attempt == 4:
                    raise
        self.pos += len(data)
        return data


def list_keys(prefix):
    keys, token = [], ""
    while True:
        url = f"{BUCKET}?list-type=2&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        xml = urllib.request.urlopen(url, timeout=60).read().decode()
        keys += re.findall("<Key>(.*?)</Key>", xml)
        more = re.search("<NextContinuationToken>(.*?)<", xml)
        if not more:
            return keys
        token = more[1]


def fetch(release, theme, bbox, columns, contain=False):
    """Rows whose bbox meets `bbox`. contain=True keeps only rows fully inside (city
    pack); the default keeps rows that merely overlap, so a tile includes the roads
    crossing its border and neighbouring tiles join up."""
    w, s, e, n = bbox

    def one(key):
        f = pq.ParquetFile(HttpFile(BUCKET + key))
        md = f.metadata
        paths = [md.schema.column(i).path for i in range(md.num_columns)]
        col = {q: paths.index("bbox." + q) for q in ("xmin", "xmax", "ymin", "ymax")}
        parts = []
        for g in range(md.num_row_groups):
            st = {q: md.row_group(g).column(i).statistics for q, i in col.items()}
            if st["xmin"].min > e or st["xmax"].max < w or st["ymin"].min > n or st["ymax"].max < s:
                continue
            t = f.read_row_group(g, columns=columns)
            b = t["bbox"].combine_chunks()
            if contain:
                keep = pc.and_(pc.and_(pc.greater_equal(b.field("xmin"), w), pc.less_equal(b.field("xmax"), e)),
                               pc.and_(pc.greater_equal(b.field("ymin"), s), pc.less_equal(b.field("ymax"), n)))
            else:
                keep = pc.and_(pc.and_(pc.less_equal(b.field("xmin"), e), pc.greater_equal(b.field("xmax"), w)),
                               pc.and_(pc.less_equal(b.field("ymin"), n), pc.greater_equal(b.field("ymax"), s)))
            parts.append(t.filter(keep))
        return parts

    with ThreadPoolExecutor(16) as ex:
        parts = [p for ps in ex.map(one, list_keys(f"release/{release}/{theme}/")) for p in ps]
    return pa.concat_tables(parts).to_pylist() if parts else []


def linestring(wkb):
    order = "<" if wkb[0] == 1 else ">"
    n = struct.unpack_from(order + "I", wkb, 5)[0]
    return np.frombuffer(wkb, dtype=order + "f8", count=2 * n, offset=9).reshape(-1, 2)


def seg_lengths(pts):
    lat = math.radians(float(pts[0, 1]))
    d = np.diff(pts, axis=0) * [111320 * math.cos(lat), 110540]
    return np.hypot(d[:, 0], d[:, 1])


def access(rules):
    """(usable by a private motor vehicle, forward allowed, backward allowed)"""
    fwd = bwd = True
    for r in rules or []:
        when = r["when"] or {}
        modes = when.get("mode") or []
        if r["access_type"] == "denied":
            if when.get("recognized") or when.get("during") or when.get("vehicle"):
                continue
            if modes and not {"motor_vehicle", "car"} & set(modes):
                continue
            if when.get("heading") == "backward": bwd = False
            elif when.get("heading") == "forward": fwd = False
            else: return False, False, False
        else:
            if "as_private" in (when.get("recognized") or []):
                return False, False, False
            if modes and not {"motor_vehicle", "car"} & set(modes) and len(rules) == 1:
                return False, False, False
    return True, fwd, bwd


def _cid(connector_id):
    """Overture connector id -> stable signed 64-bit key, so the same junction in two
    tiles maps to one node when the tiles are joined."""
    return int.from_bytes(hashlib.blake2b(connector_id.encode(), digest_size=8).digest(), "little", signed=True)


def build_edges(rows):
    """Split road segments at their connectors into directed-capable edges, keyed by
    GLOBAL connector id (no per-tile node numbering, no component pruning: those are
    done when a region is assembled, so tiles compose)."""
    u, v, cls, flag, length, name_idx, lines = [], [], [], [], [], [], []
    names = {"": 0}
    coord = {}
    for r in rows:
        if r["subtype"] != "road" or r["class"] not in CLASSES:
            continue
        ok, fwd, bwd = access(r["access_restrictions"])
        if not ok or not (fwd or bwd):
            continue
        pts = linestring(r["geometry"])
        cum = np.concatenate([[0], np.cumsum(seg_lengths(pts))])
        cons = sorted(((c["at"], c["connector_id"]) for c in r["connectors"] or []))
        link = any("is_link" in (f["values"] or []) for f in r["road_flags"] or [])
        nm = (r["names"] or {}).get("primary") or ""
        ni = names.setdefault(nm, len(names))
        for (a, ca), (b, cb) in zip(cons, cons[1:]):
            da, db = a * cum[-1], b * cum[-1]
            if db - da < 0.05 or ca == cb:
                continue
            ends = [[np.interp(d, cum, pts[:, k]) for k in (0, 1)] for d in (da, db)]
            inner = pts[(cum > da + 0.01) & (cum < db - 0.01)]
            line = np.vstack([ends[0], inner, ends[1]])
            ua, ub = _cid(ca), _cid(cb)
            coord[ua], coord[ub] = ends[0], ends[1]
            u.append(ua); v.append(ub); cls.append(CLASSES.index(r["class"]))
            flag.append((1 if fwd else 0) | (2 if bwd else 0) | (4 if link else 0))
            length.append(db - da); name_idx.append(ni)
            lines.append(np.round(line * 1e5).astype(np.int32))
    inv = {i: s for s, i in names.items()}
    pts_flat = np.vstack(lines) if lines else np.zeros((0, 2), np.int32)
    cids = np.array(list(coord), np.int64)
    return {
        "u": np.array(u, np.int64), "v": np.array(v, np.int64),
        "cls": np.array(cls, np.uint8), "flag": np.array(flag, np.uint8),
        "length": np.array(length, np.float32), "name": np.array(name_idx, np.int32),
        "names": np.array([inv[i] for i in range(len(names))]),
        "geo_off": np.cumsum([0] + [len(x) for x in lines]).astype(np.int32),
        "geo_pts": pts_flat,
        "cid": cids,
        "cid_xy": (np.array([coord[c] for c in cids]) * 1e5).round().astype(np.int32)
                  if len(cids) else np.zeros((0, 2), np.int32)}


def build_places(divisions, places):
    out, seen = [], set()

    def add(name, wkb, kind, rank):
        name = (name or "").strip()
        if not 3 <= len(name) <= 70 or not name.isascii():
            return
        x, y = struct.unpack_from("<dd" if wkb[0] == 1 else ">dd", wkb, 5)
        key = (name.lower(), round(x, 2), round(y, 2))
        if key not in seen:
            seen.add(key)
            out.append([name, kind, round(y, 5), round(x, 5), rank])

    for r in divisions:
        if r["subtype"] in ("locality", "neighborhood", "macrohood", "microhood"):
            add((r["names"] or {}).get("primary"), r["geometry"], "area", 0)
    for r in places:
        if r["basic_category"] in PLACE_KINDS and (r["confidence"] or 0) > 0.75:
            add((r["names"] or {}).get("primary"), r["geometry"],
                r["basic_category"].replace("_", " "), 1)
    return out
