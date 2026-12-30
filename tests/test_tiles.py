"""Lazy-tile engine. The grid, node-merging and cache logic run offline with
synthetic tiles; the build-from-Overture test runs only when OVERTURE_TILES=1
(it needs network and takes ~30 s)."""
import os

import numpy as np
import pytest

from cogninav import overture as ov
from cogninav.tiles import (RegionProvider, TileCache, assemble, pack_tile,
                            tile_bbox, tile_of, tiles_covering, unpack_tile)


def make_tile(edges, coords):
    """edges: (ca, cb, cls, flag, length_m, [(lon,lat),...]); coords: {cid:(lon,lat)}."""
    u, v, cls, flag, length, name, lines = [], [], [], [], [], [], []
    for ca, cb, c, fl, ln, line in edges:
        u.append(ov._cid(ca)); v.append(ov._cid(cb)); cls.append(c); flag.append(fl)
        length.append(ln); name.append(0); lines.append((np.array(line) * 1e5).round().astype(np.int32))
    cids = np.array([ov._cid(c) for c in coords], np.int64)
    return {"u": np.array(u, np.int64), "v": np.array(v, np.int64),
            "cls": np.array(cls, np.uint8), "flag": np.array(flag, np.uint8),
            "length": np.array(length, np.float32), "name": np.array(name, np.int32),
            "names": np.array(["", "Main Rd"]),
            "geo_off": np.cumsum([0] + [len(x) for x in lines]).astype(np.int32),
            "geo_pts": np.vstack(lines).astype(np.int32),
            "cid": cids, "cid_xy": (np.array([coords[c] for c in coords]) * 1e5).round().astype(np.int32),
            "places": [["Somewhere", "area", coords[next(iter(coords))][1], coords[next(iter(coords))][0], 0]]}


def test_tile_grid():
    assert tile_of(78.45, 17.41) == (261, 58)
    assert tile_bbox(261, 58) == pytest.approx([78.3, 17.4, 78.6, 17.7])
    # a trip inside one tile needs just that tile (plus margin may pull neighbours)
    assert (261, 58) in tiles_covering([(17.45, 78.45), (17.46, 78.46)])
    # a trip spanning two tiles needs both
    keys = tiles_covering([(17.45, 78.35), (17.45, 78.65)])
    assert (261, 58) in keys and (262, 58) in keys


def test_assemble_merges_shared_connectors():
    # tile 1: A-X, tile 2: X-B. X is the shared seam connector.
    t1 = make_tile([("A", "X", 2, 3, 100.0, [(78.40, 17.40), (78.45, 17.40)])],
                   {"A": (78.40, 17.40), "X": (78.45, 17.40)})
    t2 = make_tile([("X", "B", 2, 3, 100.0, [(78.45, 17.40), (78.50, 17.40)])],
                   {"X": (78.45, 17.40), "B": (78.50, 17.40)})
    arr = assemble([t1, t2])
    assert len(arr["node"]) == 3 and len(arr["u"]) == 2         # X merged, not duplicated
    from cogninav.routing import RoadMap
    road = RoadMap.from_arrays(arr)
    assert road.n == 3
    a, b = road.nearest(17.40, 78.40), road.nearest(17.40, 78.50)
    path = road._path(a, b, road.times(9))                     # A -> B routes across the seam
    assert len(path) == 2


def test_pack_unpack_roundtrip():
    t = make_tile([("A", "B", 1, 3, 50.0, [(78.4, 17.4), (78.41, 17.41)])],
                  {"A": (78.4, 17.4), "B": (78.41, 17.41)})
    blob, places = pack_tile(t)
    back = unpack_tile(blob, places)
    assert np.array_equal(back["u"], t["u"]) and back["places"] == t["places"]


def test_cache_builds_once_and_persists(tmp_path):
    calls = []
    tile = make_tile([("A", "B", 1, 3, 50.0, [(78.4, 17.4), (78.41, 17.41)])],
                     {"A": (78.4, 17.4), "B": (78.41, 17.41)})

    def fake(ix, iy, release):
        calls.append((ix, iy))
        return tile

    c = TileCache(dirpath=tmp_path, builder=fake)
    c.get(1, 2); c.get(1, 2)
    assert calls == [(1, 2)]                                    # memoised, built once
    c2 = TileCache(dirpath=tmp_path, builder=fake)
    c2.get(1, 2)
    assert calls == [(1, 2)]                                    # second cache reads it off disk


@pytest.mark.skipif(os.environ.get("OVERTURE_TILES") != "1", reason="set OVERTURE_TILES=1 (network)")
def test_build_real_tile_and_route(tmp_path):
    rp = RegionProvider(TileCache(dirpath=tmp_path))
    A, B = (17.44, 78.46), (17.45, 78.47)                      # a short trip inside one tile
    road = rp.router_for([A, B])
    assert road.n > 10000
    routes = road.candidates(A, B, 9)
    assert len(routes) >= 2 and all(r["minutes"] > 0 for r in routes)
    assert rp.places_near(17.44, 78.46, "ban")                 # some Banjara/area match


@pytest.mark.skipif(os.environ.get("OVERTURE_TILES") != "1", reason="set OVERTURE_TILES=1 (network)")
def test_lazy_server_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from cogninav.server import create_app
    from tests.test_system import ANSWERS
    monkeypatch.setenv("LAZY_TILES", "1")
    A, B = [17.44, 78.46], [17.45, 78.47]                      # a Hyderabad trip (not in any shipped pack)
    with TestClient(create_app(tmp_path, "key")) as c:
        cfg = c.get("/api/config").json()
        assert cfg["lazy"] and cfg["bbox"][0] < 70             # map now spans India
        h = {"X-Token": c.post("/api/join", json=dict(mode="study", consent=True,
                               vehicle="car", style="fastest")).json()["token"]}
        r = c.post("/api/survey/routes", headers=h, json=dict(origin=A, dest=B))
        assert r.status_code == 200 and len(r.json()["routes"]) >= 2
        assert all(x["line"] for x in r.json()["routes"])
        ans = {**ANSWERS, "usual": 0, "late": 0, "next_day": 0, "changed": 0}
        assert c.post("/api/survey", headers=h, json=ans).status_code == 200
        pl = c.get("/api/places", headers=h, params={"q": "ban", "near": "17.44,78.46"}).json()
        assert pl and "lat" in pl[0]
        assert c.get("/api/places", headers=h, params={"q": "ban"}).json() == []   # no point, no guess
        h2 = {"X-Token": c.post("/api/join", json=dict(mode="explore", vehicle="car",
                                style="fastest")).json()["token"]}
        p = c.post("/api/plan", headers=h2, json=dict(origin=A, dest=B, hour=9)).json()
        assert len(p["routes"]) >= 2 and p["routes"][0]["explanation"]["text"]
