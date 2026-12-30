"""Multi-Layer Contextual Fusion (200) with exact Shapley attributions (402).

Each context layer l is a small network that maps ONLY its own context to a
taste vector v_l over the six route attributes. Its suitability for route r is
    f_l(r) = sigmoid(v_l . (x_r - 0.5))
and the fused suitability is S(r) = sum_l w_l f_l(r). The networks (base model)
are frozen after offline training; only w and the preference offset theta, both
kept in the Local User Model, change for a user.
"""
import json
from math import factorial
from pathlib import Path

import numpy as np

from . import config as cfg
from .routing import ATTRS

LAYERS = ["static", "temporal", "environment", "cognitive"]
VEHICLES = ["car", "two_wheeler", "large"]
STYLES = ["fastest", "highway", "main_roads", "calm", "shortest"]
URGENCY = ["relaxed", "normal", "urgent"]
WEATHER = ["clear", "rain", "fog"]
DIMS = [len(VEHICLES) + len(STYLES), len(URGENCY) + 2, len(WEATHER) + 1, 1]
K = len(ATTRS)
PATH = Path(__file__).parent / "data" / "base_model.json"


def one_hot(value, options):
    return [float(value == o) for o in options]


def encode(ctx):
    """Context dict -> one input vector per layer (201-204)."""
    from .routing import peak_level
    night = float(ctx["hour"] >= 20 or ctx["hour"] < 6)
    return [np.array(one_hot(ctx["vehicle"], VEHICLES) + one_hot(ctx["style"], STYLES)),
            np.array(one_hot(ctx["urgency"], URGENCY)
                     + [peak_level(ctx["hour"], ctx["weekend"]), float(ctx["weekend"])]),
            np.array(one_hot(ctx["weather"], WEATHER) + [night]),
            np.array([1.0])]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class BaseModel:
    """Frozen ensemble. members[b][l] = (W1, b1, W2, b2)"""

    def __init__(self, members, w_logits):
        self.members = members
        self.w_logits = np.array(w_logits, float)

    @classmethod
    def load(cls, path=PATH):
        d = json.loads(Path(path).read_text())
        return cls([[tuple(np.array(a) for a in layer) for layer in m] for m in d["members"]],
                   d["w_logits"])

    def save(self, path=PATH, **meta):
        rnd = lambda a: np.round(a, 5).tolist()
        Path(path).write_text(json.dumps(
            {**meta, "w_logits": rnd(self.w_logits),
             "members": [[[rnd(a) for a in layer] for layer in m] for m in self.members]},
            separators=(",", ":")))

    def tastes(self, enc):
        """(ensemble, layer, attribute)"""
        return np.array([[np.tanh(x @ W1 + b1) @ W2 + b2
                          for x, (W1, b1, W2, b2) in zip(enc, m)] for m in self.members])


def effective_weights(w_logits, stressed):
    """Dynamic Weighting Logic (205). Calm: the cognitive layer is neutral and the
    other three are renormalised. Stressed: bounded boost of w4."""
    z = np.array(w_logits, float)
    if not stressed:
        z[3] = -np.inf
        return softmax(z)
    z[3] += cfg.STRESS_BOOST
    w = softmax(z)
    if w[3] > cfg.STRESS_W4_MAX:
        w[:3] *= (1 - cfg.STRESS_W4_MAX) / w[:3].sum()
        w[3] = cfg.STRESS_W4_MAX
    return w


def _shapley_table():
    masks = np.array([[(m >> k) & 1 for k in range(K)] for m in range(2 ** K)], float)
    coef = np.zeros((K, 2 ** K))
    for m in range(2 ** K):
        s = int(masks[m].sum())
        for k in range(K):
            if masks[m, k]:
                coef[k, m] = factorial(s - 1) * factorial(K - s) / factorial(K)
            else:
                coef[k, m] = -factorial(s) * factorial(K - s - 1) / factorial(K)
    return masks, coef


MASKS, COEF = _shapley_table()


def fuse(base, x, ctx, w_logits, theta, stressed, attribution=True):
    """Score a choice set. x: (routes, attributes)."""
    v = base.tastes(encode(ctx))                               # (B, L, K)
    v[:, 0] += theta
    w = effective_weights(w_logits, stressed)
    z = x - 0.5
    f_all = sigmoid(np.einsum("blk,rk->brl", v, z))            # (B, R, L)
    s_all = f_all @ w                                          # (B, R)
    out = {"S": s_all.mean(0), "f": f_all.mean(0), "w": w, "v": v,
           "M": np.exp(-s_all.std(0) / cfg.CERTAINTY_SCALE)}
    if attribution:
        # Exact Shapley values against the average route in this choice set:
        # contrib[r].sum() == S(r) - S(average route)
        ref = z.mean(0)
        mixed = MASKS[None] * z[:, None] + (1 - MASKS[None]) * ref   # (R, 2^K, K)
        g = sigmoid(np.einsum("blk,rmk->brml", v, mixed)).mean(0) * w
        out["contrib"] = np.einsum("km,rml->rlk", COEF, g)           # (R, L, K)
    return out
