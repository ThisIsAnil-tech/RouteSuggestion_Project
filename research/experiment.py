"""Simulation study: does each part of the system help, and by how much?

    python -m research.experiment            # test run -> results/simulation/
    python -m research.experiment --dev      # tuning seeds only, writes nothing

Drivers are SIMULATED; candidate routes are real Bangalore road alternatives.
Every policy sees the same trips and the same driver choices (paired design),
and choices do not depend on what a policy displayed (no position effect).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cogninav import config as cfg
from cogninav.model import STYLES, BaseModel, softmax
from cogninav.routing import attributes
from cogninav.user_model import learn, new_user, rank
from .drivers import Driver
from .pool import load

HERE = Path(__file__).parent
OUT = HERE.parent / "results" / "simulation"
TRIPS, DRIFT_AT = 100, 50
#                      cognitive learn  gate   detector
POLICIES = {
    "Full system":          (True,  True,  True,  True),
    "No learning":          (True,  False, True,  True),
    "No cognitive layer":   (False, True,  False, True),
    "No stress gate":       (True,  True,  False, True),
    "No drift detector":    (True,  True,  True,  False),
}
BASELINES = ["Fastest route", "Online logit"]
ALL = BASELINES + list(POLICIES)
P_STRESS_START, P_STRESS_STAY = 0.10, 0.5      # -> about 17% of trips are stressed
P_DETECT, P_FALSE_ALARM, P_PARTIAL = 0.85, 0.03, 0.08


def run_driver(job):
    seed, group, pool, shift = job
    rng = np.random.default_rng(seed)
    d = Driver(rng, context_strength=shift)
    base = BaseModel.load()
    users = {p: new_user(base) for p in POLICIES}
    beta, stressed = np.zeros(6), False
    old, new = d.style, str(rng.choice([s for s in STYLES if s != d.style]))
    rows = []
    for t in range(TRIPS):
        if group == "abrupt" and t == DRIFT_AT:
            d.set_style(new)
        if group == "gradual" and DRIFT_AT <= t < DRIFT_AT + 20:
            from .drivers import TASTE
            if t == DRIFT_AT:
                start, noise = d.taste.copy(), rng.normal(0, .35, 6)
            a = (t - DRIFT_AT + 1) / 20
            d.taste = (1 - a) * start + a * (np.array(TASTE[new]) + noise)
        stressed = bool(rng.random() < (P_STRESS_STAY if stressed else P_STRESS_START))
        seen = bool(rng.random() < (P_DETECT if stressed else P_FALSE_ALARM))
        s = pool[rng.integers(len(pool))]
        routes = s["routes"]
        ctx = {**d.context(), "hour": s["hour"], "weekend": s["weekend"]}
        ideal = int(np.argmax(d.utilities(routes, ctx, stressed)))
        pick = d.choose(routes, ctx, stressed)
        partial = rng.random() < P_PARTIAL
        x = attributes(routes) - 0.5
        row = {}

        def score(order, p=None):
            return [int(order[0] == pick), 1 / (1 + list(order).index(pick)),
                    float(p[order[0]]) if p is not None else np.nan]

        row["Fastest route"] = score(np.argsort([r["minutes"] for r in routes], kind="stable"))
        p = softmax(x @ beta)
        row["Online logit"] = score(np.argsort(-p, kind="stable"), p)
        beta += 0.5 * ((np.eye(len(p))[pick] - p) @ x)
        for name, (cog, learns, gate, detector) in POLICIES.items():
            r = rank(base, users[name], routes, ctx, seen and cog, attribution=False)
            row[name] = score(r["order"], r["p"])
            if learns:
                outcome = (0.5 if partial else 1.0) if pick == r["order"][0] else 0.0
                users[name], _ = learn(users[name], r, outcome, pick, seen, t * 7200.0,
                                       gate=gate, detector=detector)
        rows.append([row[n] for n in ALL] + [[int(stressed), int(seen), int(ideal == pick)]])
    return group, np.array(rows, float), {n: (u["updates"], u["rollbacks"], u["suppressed"]) for n, u in users.items()}


def simulate(pool, seed, per_group, shift=1.0, workers=4):
    jobs = [(seed * 100000 + g * 10000 + i, grp, pool, shift)
            for g, grp in enumerate(["stable", "abrupt", "gradual"]) for i in range(per_group)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(run_driver, jobs, chunksize=8))
    return np.array([r[0] for r in res]), np.stack([r[1] for r in res]), [r[2] for r in res]


def summarise(groups, data, extra):
    """Driver is the unit of analysis: bootstrap CI over drivers, paired Wilcoxon."""
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    hit, mrr, prob = data[..., 0][:, :, :-1], data[..., 1][:, :, :-1], data[..., 2][:, :, :-1]
    st = data[:, :, -1, 0] > 0
    t, drift = np.arange(TRIPS), groups != "stable"
    views = {
        "all_trips": np.ones_like(st),
        "stressed_trips": st,
        "calm_trips": ~st,
        "before_drift": np.tile((t >= 25) & (t < DRIFT_AT), (len(st), 1)),
        "just_after_drift": np.tile((t >= DRIFT_AT) & (t < DRIFT_AT + 10), (len(st), 1)) & drift[:, None],
        "settled_after_drift": np.tile(t >= 75, (len(st), 1)) & drift[:, None],
    }
    per = {}
    for v, mask in views.items():
        keep = mask.sum(1) > 0
        per[v] = (hit * mask[..., None]).sum(1)[keep] / mask.sum(1)[keep, None]
    out = {"n_drivers": len(groups), "trips_per_driver": TRIPS,
           "noise_ceiling": float(data[:, :, -1, 2].mean()), "policies": {}}
    full = ALL.index("Full system")
    raw = []
    for i, n in enumerate(ALL):
        e = {"mrr": float(mrr[:, :, i].mean())}
        for v, a in per.items():
            boot = a[rng.integers(len(a), size=(2000, len(a))), i].mean(1)
            e[v] = {"mean": float(a[:, i].mean()), "ci": np.percentile(boot, [2.5, 97.5]).tolist()}
        if not np.isnan(prob[0, 0, i]):
            p, y = prob[:, :, i].ravel(), hit[:, :, i].ravel()
            b = np.minimum((p * 10).astype(int), 9)
            e["brier"] = float(((p - y) ** 2).mean())
            e["ece"] = float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean()
                                 for k in range(10) if (b == k).any()))
        if i != full:
            diff = per["all_trips"][:, full] - per["all_trips"][:, i]
            e["full_minus_this"] = float(diff.mean())
            e["effect_dz"] = float(diff.mean() / diff.std(ddof=1)) if diff.std() else 0.0
            pv = float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0
            raw.append((pv, n))
        if n in POLICIES:
            u = np.array([x[n] for x in extra], float)
            e["updates"], e["rollbacks"], e["suppressed"] = u.mean(0).tolist()
        out["policies"][n] = e
    worst = 0.0                                             # Holm correction
    for rank_, (pv, n) in enumerate(sorted(raw)):
        worst = max(worst, min(1.0, pv * (len(raw) - rank_)))
        out["policies"][n]["p_holm"] = worst
    return out


def latency(pool, n=400):
    base = BaseModel.load(); u = new_user(base); t = []
    ctx = dict(vehicle="car", style="fastest", urgency="normal", weather="clear", hour=9, weekend=False)
    for i in range(n):
        a = time.perf_counter(); r = rank(base, u, pool[i % len(pool)]["routes"], ctx, False)
        b = time.perf_counter(); learn(u, r, 0.0, r["order"][-1], False, 0.0)
        t.append((b - a, time.perf_counter() - b))
    t = np.array(t) * 1000
    return {"score_and_explain_ms_median": float(np.median(t[:, 0])),
            "score_and_explain_ms_p95": float(np.percentile(t[:, 0], 95)),
            "learning_step_ms_median": float(np.median(t[:, 1])),
            "user_model_bytes": len(json.dumps(u)),
            "base_model_bytes": (HERE.parent / "cogninav/data/base_model.json").stat().st_size}


def show(s):
    print(f"ceiling {s['noise_ceiling']:.3f}")
    for n, e in s["policies"].items():
        print(f"{n:20s}", *(f"{e[v]['mean']:.3f}" for v in ("all_trips", "stressed_trips", "calm_trips",
              "before_drift", "just_after_drift", "settled_after_drift")),
              f"mrr {e['mrr']:.3f} ece {e.get('ece', float('nan')):.3f} d {e.get('full_minus_this', 0):+.4f}"
              f" p {e.get('p_holm', 1):.2g} upd {e.get('updates', 0):.1f} rb {e.get('rollbacks', 0):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="tuning seeds, separate from the test seeds")
    ap.add_argument("--drivers", type=int, default=100, help="simulated drivers per group (3 groups)")
    a = ap.parse_args()
    if a.dev:
        show(summarise(*simulate(load(HERE / "cache/train_pool.json", 800, 11), 5, a.drivers)))
        return
    pool = load(HERE / "cache/test_pool.json", 800, 99)
    OUT.mkdir(parents=True, exist_ok=True)
    main_run = simulate(pool, 77, a.drivers)
    result = {"note": "SIMULATED drivers on real Bangalore road alternatives. Not human data.",
              "main": summarise(*main_run),
              "shifted_population": summarise(*simulate(pool, 78, a.drivers, shift=0.4)),
              "latency": latency(pool)}
    (OUT / "summary.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(OUT / "raw.npz", groups=main_run[0], data=main_run[1].astype(np.float32),
                        policies=np.array(ALL))
    show(result["main"]); show(result["shifted_population"]); print(result["latency"])
    from .report import simulation_report
    simulation_report(OUT)


if __name__ == "__main__":
    main()
