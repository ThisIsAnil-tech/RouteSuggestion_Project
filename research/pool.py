"""Real candidate-route sets from the Bangalore road map, for the experiments."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cogninav.routing import NoRoute, RoadMap

_map = None


def _work(args):
    global _map
    seed, count = args
    _map = _map or RoadMap()
    rng, out = np.random.default_rng(seed), []
    centre = np.array([12.96, 77.63])
    while len(out) < count:
        o = centre + rng.normal(0, [0.045, 0.05])
        ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(0.03, 0.14)
        d = o + dist * np.array([np.sin(ang), np.cos(ang)])
        hour, weekend = int(rng.choice(24, p=HOURS)), bool(rng.random() < 2 / 7)
        try:
            routes = _map.candidates(o, d, hour, weekend)
        except NoRoute:
            continue
        if len(routes) < 3:
            continue
        for r in routes:
            del r["edges"], r["via"]
        out.append({"hour": hour, "weekend": weekend, "routes": routes})
    return out


HOURS = np.array([1, 1, 1, 1, 1, 2, 4, 7, 9, 9, 6, 5, 5, 5, 5, 5, 6, 8, 9, 8, 6, 4, 3, 2], float)
HOURS /= HOURS.sum()


def build(path, n, seed, workers=4):
    chunks = [(seed * 1000 + i, n // (workers * 4)) for i in range(workers * 4)]
    with ProcessPoolExecutor(workers) as ex:
        sets = [s for part in ex.map(_work, chunks) for s in part]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sets, separators=(",", ":")))
    return sets


def load(path, n, seed):
    return json.loads(path.read_text()) if path.exists() else build(path, n, seed)
