"""Train the frozen base model on SYNTHETIC drivers over real Bangalore routes.

    python -m research.train_base
No real driver data exists yet; replace this once enough study data is collected.
"""
from pathlib import Path

import numpy as np

from cogninav import config as cfg
from cogninav.model import DIMS, K, BaseModel, encode, sigmoid, softmax
from cogninav.routing import attributes
from .drivers import Driver
from .pool import load

CACHE = Path(__file__).parent / "cache"
SEED, HIDDEN, MEMBERS = 11, 8, 5


def dataset(pool, rng, drivers=3000, trips=6):
    E, X, Y, G = [[] for _ in DIMS], [], [], []
    for _ in range(drivers):
        d = Driver(rng)
        for _ in range(trips):
            s = pool[rng.integers(len(pool))]
            ctx = {**d.context(), "hour": s["hour"], "weekend": s["weekend"]}
            stressed = bool(rng.random() < 0.2)
            Y.append(d.choose(s["routes"], ctx, stressed))
            X.append(attributes(s["routes"]) - 0.5)
            for l, e in enumerate(encode(ctx)):
                E[l].append(e)
            G.append(stressed)
    return [np.array(e) for e in E], np.array(X), np.array(Y), np.array(G)


def train_member(E, X, Y, G, rng, epochs=30, lr=0.01, l2=1e-4):
    P = []
    for d in DIMS:
        P += [rng.normal(0, .5, (d, HIDDEN)), np.zeros(HIDDEN), rng.normal(0, .1, (HIDDEN, K)), np.zeros(K)]
    P.append(np.zeros(4))
    m, v, step = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P], 0
    boost = np.array([0, 0, 0, cfg.STRESS_BOOST])
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(Y)), len(Y) // 256):
            x, y, g = X[idx], Y[idx], G[idx]
            H = [np.tanh(E[l][idx] @ P[4 * l] + P[4 * l + 1]) for l in range(4)]
            V = np.stack([h @ P[4 * l + 2] + P[4 * l + 3] for l, h in enumerate(H)], 1)
            f = sigmoid(np.einsum("nlk,nrk->nrl", V, x))
            z = P[-1] + boost * g[:, None]
            z = np.where(~g[:, None] & (np.arange(4) == 3), -1e9, z)
            w = softmax(z)
            S = np.einsum("nrl,nl->nr", f, w)
            dS = softmax(cfg.CHOICE_SHARPNESS * S)
            dS[np.arange(len(y)), y] -= 1
            dS *= cfg.CHOICE_SHARPNESS / len(y)
            grads = []
            dV = np.einsum("nr,nl,nrl,nrk->nlk", dS, w, f * (1 - f), x)
            for l in range(4):
                back = (dV[:, l] @ P[4 * l + 2].T) * (1 - H[l] ** 2)
                grads += [E[l][idx].T @ back, back.sum(0), H[l].T @ dV[:, l], dV[:, l].sum(0)]
            df = np.einsum("nr,nrl->nl", dS, f)
            grads.append((w * (df - (df * w).sum(1, keepdims=True))).sum(0))
            step += 1
            for i, gr in enumerate(grads):
                gr = gr + l2 * P[i]
                m[i] = .9 * m[i] + .1 * gr
                v[i] = .999 * v[i] + .001 * gr ** 2
                P[i] = P[i] - lr * (m[i] / (1 - .9 ** step)) / (np.sqrt(v[i] / (1 - .999 ** step)) + 1e-8)
    return [tuple(P[4 * l:4 * l + 4]) for l in range(4)], P[-1]


def main():
    pool = load(CACHE / "train_pool.json", 800, SEED)
    rng = np.random.default_rng(SEED)
    E, X, Y, G = dataset(pool, rng)
    members, logits = [], []
    for b in range(MEMBERS):
        idx = rng.integers(len(Y), size=len(Y))
        mem, w = train_member([e[idx] for e in E], X[idx], Y[idx], G[idx], rng)
        members.append(mem); logits.append(w - w.mean())
    BaseModel(members, np.mean(logits, 0)).save(
        trained_on="synthetic drivers, real Bangalore routes", seed=SEED, choices=len(Y))
    print("weights", softmax(np.mean(logits, 0)).round(3))


if __name__ == "__main__":
    main()
