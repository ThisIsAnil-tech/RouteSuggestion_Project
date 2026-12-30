"""Build the offline map pack (road graph + place index) from Overture Maps.

    pip install pyarrow
    python tools/build_map.py --release 2026-12-16.0 --bbox 77.48 12.82 77.80 13.10

Only needed to refresh the map or to move the study to another city; the
Bangalore pack is already committed in cogninav/data/. Data is read directly
from the public Overture S3 bucket (road data (c) OpenStreetMap contributors
and Overture Maps Foundation, ODbL).
"""
import argparse, io, json, math, re, struct, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com/"
OUT = Path(__file__).resolve().parent.parent / "cogninav" / "data"
CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "unclassified", "residential", "living_street"]
PLACE_KINDS = {"college_university", "hospital", "shopping_mall", "movie_theater",
               "high_school", "historic_site", "government_office", "train_station",
               "metro_station", "airport", "park", "stadium_arena", "bus_station"}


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
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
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


def fetch(release, theme, bbox, columns):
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
            keep = pc.and_(
                pc.and_(pc.greater_equal(b.field("xmin"), w), pc.less_equal(b.field("xmax"), e)),
                pc.and_(pc.greater_equal(b.field("ymin"), s), pc.less_equal(b.field("ymax"), n)))
            parts.append(t.filter(keep))
        return parts

    with ThreadPoolExecutor(16) as ex:
        parts = [p for ps in ex.map(one, list_keys(f"release/{release}/{theme}/")) for p in ps]
    return pa.concat_tables(parts).to_pylist()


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


def build_graph(rows):
    node_id, coords = {}, []
    U, V, CLS, FLAG, LEN, NAME, geo, off = [], [], [], [], [], [], [], [0]
    names = {"": 0}

    def node(cid, xy):
        if cid not in node_id:
            node_id[cid] = len(coords)
            coords.append(xy)
        return node_id[cid]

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
        name = (r["names"] or {}).get("primary") or ""
        ni = names.setdefault(name, len(names))
        for (a, ca), (b, cb) in zip(cons, cons[1:]):
            da, db = a * cum[-1], b * cum[-1]
            if db - da < 0.05 or ca == cb:
                continue
            ends = [[np.interp(d, cum, pts[:, k]) for k in (0, 1)] for d in (da, db)]
            inner = pts[(cum > da + 0.01) & (cum < db - 0.01)]
            line = np.vstack([ends[0], inner, ends[1]])
            U.append(node(ca, ends[0])); V.append(node(cb, ends[1]))
            CLS.append(CLASSES.index(r["class"]))
            FLAG.append((1 if fwd else 0) | (2 if bwd else 0) | (4 if link else 0))
            LEN.append(db - da); NAME.append(ni)
            geo.append(np.round(line * 1e5).astype(np.int32)); off.append(off[-1] + len(line))
    U, V, FLAG = np.array(U), np.array(V), np.array(FLAG, np.uint8)

    # Keep the largest strongly connected component: every pair stays routable.
    f, b = (FLAG & 1) > 0, (FLAG & 2) > 0
    s, t = np.r_[U[f], V[b]], np.r_[V[f], U[b]]
    n = len(coords)
    _, lab = connected_components(csr_matrix((np.ones(len(s)), (s, t)), (n, n)),
                                  directed=True, connection="strong")
    good = lab == np.bincount(lab).argmax()
    ke = np.flatnonzero(good[U] & good[V])
    remap = np.cumsum(good) - 1
    geo = [geo[i] for i in ke]
    used = sorted({NAME[i] for i in ke})
    nmap = {o: i for i, o in enumerate(used)}
    inv = {i: s for s, i in names.items()}
    flat = np.vstack(geo)
    delta = np.diff(flat, axis=0, prepend=np.zeros((1, 2), np.int32))
    return dict(
        node=np.round(np.array(coords)[good] * 1e5).astype(np.int32),
        u=remap[U[ke]].astype(np.int32), v=remap[V[ke]].astype(np.int32),
        cls=np.array(CLS, np.uint8)[ke], flag=FLAG[ke],
        length=np.array(LEN, np.float32)[ke],
        name=np.array([nmap[NAME[i]] for i in ke], np.int32),
        geo_off=np.cumsum([0] + [len(g) for g in geo]).astype(np.int32),
        geo_delta=delta.astype(np.int32),
        names=np.array([inv[i] for i in used]),
        classes=np.array(CLASSES)), len(ke)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="2026-12-16.0")
    ap.add_argument("--bbox", nargs=4, type=float, default=[77.48, 12.82, 77.80, 13.10],
                    metavar=("W", "S", "E", "N"))
    a = ap.parse_args()
    seg = fetch(a.release, "theme=transportation/type=segment", a.bbox,
                ["geometry", "bbox", "subtype", "class", "names", "connectors",
                 "access_restrictions", "road_flags"])
    graph, n = build_graph(seg)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "map.npz", **graph)
    div = fetch(a.release, "theme=divisions/type=division", a.bbox,
                ["geometry", "bbox", "subtype", "names"])
    poi = fetch(a.release, "theme=places/type=place", a.bbox,
                ["geometry", "bbox", "names", "basic_category", "confidence"])
    pl = build_places(div, poi)
    (OUT / "places.json").write_text(json.dumps(
        {"release": a.release, "bbox": a.bbox, "places": pl},
        separators=(",", ":"), ensure_ascii=False))
    print(f"{n} road pieces, {len(graph['node'])} junctions, {len(pl)} places")


if __name__ == "__main__":
    main()
