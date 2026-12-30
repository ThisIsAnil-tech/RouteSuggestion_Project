"""Offline road graph and candidate-route generation. No external map API."""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import config as cfg

DATA = Path(__file__).parent / "data"
ATTRS = ["speed", "direct", "highway", "arterial", "simple", "flow"]


class NoRoute(ValueError):
    pass


def peak_level(hour, weekend=False):
    return cfg.PEAK[int(hour) % 24] * (0.5 if weekend else 1.0)


class RoadMap:
    def __init__(self, path=DATA / "map.npz"):
        self._build(np.load(path))

    @classmethod
    def from_arrays(cls, arrays):
        """Build a router from an in-memory pack (same keys as map.npz), so a region
        assembled from several lazy tiles reuses all of the routing logic below."""
        self = cls.__new__(cls)
        self._build(arrays)
        return self

    def _build(self, z):
        self.node = z["node"] / 1e5                       # lon, lat
        self.names = z["names"]
        classes = [str(c) for c in z["classes"]]
        u, v, cls, flag = z["u"], z["v"], z["cls"], z["flag"]
        self.geo_off = z["geo_off"]
        self.geo = np.cumsum(z["geo_delta"], axis=0) / 1e5
        fwd, bwd = np.flatnonzero(flag & 1), np.flatnonzero(flag & 2)
        s, t = np.r_[u[fwd], v[bwd]], np.r_[v[fwd], u[bwd]]
        piece, rev = np.r_[fwd, bwd], np.r_[np.zeros(len(fwd), bool), np.ones(len(bwd), bool)]
        length = z["length"][piece].astype(float)
        # one edge per ordered node pair: keep the shortest parallel road
        order = np.lexsort((length, t, s))
        s, t = s[order], t[order]
        first = np.r_[True, (np.diff(s) != 0) | (np.diff(t) != 0)]
        keep = order[first]
        self.src, self.dst = s[first], t[first]
        self.piece, self.rev, self.length = piece[keep], rev[keep], length[keep]
        self.name = z["name"][self.piece]
        self.piece_cls = cls
        c = cls[self.piece]
        self.n = len(self.node)
        self.indptr = np.searchsorted(self.src, np.arange(self.n + 1))
        base = np.array([cfg.ROAD[k][0] for k in classes])[c] / 3.6
        link = (flag[self.piece] & 4) > 0
        self.free = self.length / np.where(link, base * 0.7, base)
        self.peak_mult = np.array([cfg.ROAD[k][1] for k in classes])[c]
        self.is_hw = np.isin(c, [i for i, k in enumerate(classes) if k in cfg.HIGHWAY])
        self.is_art = np.isin(c, [i for i, k in enumerate(classes) if k in cfg.ARTERIAL])
        a, b = np.minimum(u, v), np.maximum(u, v)
        degree = np.bincount(np.r_[a, b], minlength=self.n)
        self.junction = degree[self.dst] >= 3
        main = self.is_hw | self.is_art
        self.junction_delay = np.where(self.junction & main, cfg.JUNCTION_DELAY_S, 0.0)
        self.scale = np.array([np.cos(np.radians(self.node[:, 1].mean())) * 111320, 110540])
        self.tree = cKDTree(self.node * self.scale)
        self.bbox = [*self.node.min(0).tolist(), *self.node.max(0).tolist()]

    def nearest(self, lat, lon, max_m=1500):
        d, i = self.tree.query(np.array([lon, lat]) * self.scale)
        if d > max_m:
            raise NoRoute("That point is outside the mapped area.")
        return int(i)

    def times(self, hour, weekend=False, weather="clear"):
        slow = 1 + peak_level(hour, weekend) * self.peak_mult
        return (self.free * slow + self.junction_delay) * cfg.WEATHER_SLOWDOWN[weather]

    def _path(self, a, b, cost):
        g = csr_matrix((cost, self.dst, self.indptr), shape=(self.n, self.n))
        limit = np.inf
        _, pred = dijkstra(g, indices=a, return_predecessors=True, limit=limit)
        if pred[b] < 0:
            raise NoRoute("No drivable route between those points.")
        nodes = [b]
        while nodes[-1] != a:
            nodes.append(int(pred[nodes[-1]]))
        nodes = np.array(nodes[::-1])
        out = np.empty(len(nodes) - 1, int)
        for i, (p, q) in enumerate(zip(nodes, nodes[1:])):
            lo, hi = self.indptr[p], self.indptr[p + 1]
            out[i] = lo + np.searchsorted(self.dst[lo:hi], q)
        return out

    def geometry(self, edges):
        """[lat, lon] polyline."""
        parts = []
        for e in edges:
            p = self.piece[e]
            g = self.geo[self.geo_off[p]:self.geo_off[p + 1]]
            g = g[::-1] if self.rev[e] else g
            parts.append(g if not parts else g[1:])
        return np.round(np.vstack(parts)[:, ::-1], 5)

    def describe(self, edges, time):
        L = self.length[edges]
        km = L.sum() / 1000
        pts = self.node[np.r_[self.src[edges[0]], self.dst[edges]]] * self.scale
        d = np.diff(pts, axis=0)
        head = np.arctan2(d[:, 1], d[:, 0])
        bend = np.abs((np.diff(head) + np.pi) % (2 * np.pi) - np.pi)
        turns = int(((bend > np.radians(50)) & self.junction[edges[:-1]]).sum())
        by_name = {}
        for n, l in zip(self.name[edges], L):
            by_name[n] = by_name.get(n, 0) + l
        main = [str(self.names[n]) for n in sorted(by_name, key=by_name.get, reverse=True)
                if n and str(self.names[n])][:2]
        t = float(time[edges].sum())
        free = float((self.free + self.junction_delay)[edges].sum())
        return {"minutes": t / 60, "km": float(km), "turns": turns,
                "highway": float(L[self.is_hw[edges]].sum() / L.sum()),
                "arterial": float(L[self.is_art[edges]].sum() / L.sum()),
                "delay_min": max(0.0, (t - free) / 60), "via": main}

    def candidates(self, origin, dest, hour=12, weekend=False, weather="clear", n=cfg.N_CANDIDATES):
        """Up to n distinct routes between two (lat, lon) points, fastest first."""
        a, b = self.nearest(*origin), self.nearest(*dest)
        if a == b or np.hypot(*((self.node[a] - self.node[b]) * self.scale)) < 300:
            raise NoRoute("Start and destination are too close together.")
        t = self.times(hour, weekend, weather)
        profiles = [t,
                    t * np.where(self.is_hw, 0.55, 1.0),
                    t * np.where(self.is_art, 0.6, np.where(self.is_hw, 1.4, 1.0)),
                    t + 9.0 * self.junction,
                    self.length / 8.0]
        kept = []

        def consider(edges):
            tt = t[edges].sum()
            if kept and tt > cfg.MAX_DETOUR * t[kept[0]].sum():
                return
            for k in kept:
                same = self.length[np.intersect1d(edges, k)].sum()
                if same > cfg.MAX_OVERLAP * min(self.length[edges].sum(), self.length[k].sum()):
                    return
            kept.append(edges)

        for cost in profiles:
            if len(kept) < n:
                consider(self._path(a, b, cost))
        penal = t.copy()
        for _ in range(4):                     # still short: push away from used roads
            if len(kept) >= n:
                break
            penal[np.concatenate(kept)] *= 1.5
            consider(self._path(a, b, penal))
        if len(kept) < 2:
            raise NoRoute("Only one sensible route exists here. Try points further apart.")
        out = [dict(self.describe(e, t), edges=e) for e in kept]
        return sorted(out, key=lambda r: r["minutes"])

    def main_roads(self):
        """Simplified main-road lines, drawn when map tiles cannot be loaded."""
        out = []
        for p in np.flatnonzero(self.piece_cls <= 3):
            g = self.geo[self.geo_off[p]:self.geo_off[p + 1]]
            g = g[[0, -1]] if len(g) < 4 else np.vstack([g[:-1:3], g[-1:]])
            out.append([int(self.piece_cls[p]), np.round(g[:, ::-1], 5).ravel().tolist()])
        return out


def attributes(routes):
    """Route attributes in 0..1 (higher = more of it), relative to the choice set."""
    m = {k: np.array([r[k] for r in routes], float)
         for k in ("minutes", "km", "turns", "highway", "arterial", "delay_min")}
    rel = lambda x: np.clip(1 - (x / max(x.min(), 1e-6) - 1) / 0.6, 0, 1)
    return np.column_stack([
        rel(m["minutes"]), rel(m["km"]), m["highway"], m["arterial"],
        1 / (1 + m["turns"] / np.maximum(m["km"], 0.5)),
        1 - np.clip(m["delay_min"] / np.maximum(m["minutes"], 1e-6), 0, 1)])


def route_type(r):
    """Coarse 'character' of a route, used for the historical acceptance rate."""
    if r["highway"] >= 0.4: return "highway"
    if r["arterial"] >= 0.45: return "arterial"
    return "local"


class Places:
    def __init__(self, path=DATA / "places.json"):
        self.items = json.loads(Path(path).read_text(encoding="utf-8"))["places"]

    def search(self, q, limit=8):
        q = q.lower().strip()
        if len(q) < 2:
            return []
        hits = []
        for name, kind, lat, lon, rank in self.items:
            low = name.lower()
            at = low.find(q)
            if at < 0:
                continue
            word = at == 0 or not low[at - 1].isalnum()
            hits.append((0 if low == q else 1 if at == 0 else 2 if word else 3,
                         rank, len(name), name, kind, lat, lon))
        hits.sort()
        return [dict(name=h[3], kind=h[4], lat=h[5], lon=h[6]) for h in hits[:limit]]
