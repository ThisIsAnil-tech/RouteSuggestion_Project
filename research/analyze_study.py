"""Paper tables and figures from the friends study.

    python -m research.analyze_study                    # reads data/study.db
    python -m research.analyze_study --db copy/study.db

The participant is the unit of analysis: each person's trips are averaged
first, then conditions are compared within person (two-sided Wilcoxon signed-rank,
Holm-corrected). The scripted-stress task is left out of the comparisons.
The real-trip survey is analysed separately, by research/survey_stats.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from cogninav.results import LIKERT, flat_trips, sus_score
from cogninav.store import Store

ROOT = Path(__file__).resolve().parent.parent
MIN_TRIPS = 4                 # at least one full block of the four conditions


def paired(rows, key, split):
    """Per-person means of `key` for split(row) True and False."""
    people = {}
    for r in rows:
        if r[key] is not None:
            people.setdefault(r["participant"], ([], []))[int(split(r))].append(r[key])
    return np.array([[np.mean(a), np.mean(b)] for a, b in people.values() if a and b]).reshape(-1, 2)


def boot(v, seed=0):
    v = np.asarray(v, float)
    b = v[np.random.default_rng(seed).integers(len(v), size=(5000, len(v)))].mean(1)
    return [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def compare(name, pairs):
    if len(pairs) < 2:
        return {"name": name, "n": len(pairs)}
    d = pairs[:, 1] - pairs[:, 0]
    nz = d[d != 0]
    rb = None
    if len(nz):
        ranks = np.argsort(np.argsort(abs(nz))) + 1.0
        for a in np.unique(abs(nz)):
            ranks[abs(nz) == a] = ranks[abs(nz) == a].mean()
        rb = float((ranks * np.sign(nz)).sum() / ranks.sum())
    return {"name": name, "n": len(pairs), "without": float(pairs[:, 0].mean()),
            "with": float(pairs[:, 1].mean()), "difference_ci": boot(d),
            "rank_biserial": rb, "p": float(wilcoxon(d).pvalue) if len(nz) else 1.0}


def holm(tests):
    """Add Holm-corrected p-values, in place."""
    worst, valid = 0, sorted((t for t in tests if "p" in t), key=lambda t: t["p"])
    for i, t in enumerate(valid):
        worst = max(worst, min(1, t["p"] * (len(valid) - i))); t["p_holm"] = worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "study.db")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "study")
    a = ap.parse_args()
    if not a.db.exists():
        raise SystemExit(f"No study data at {a.db}")
    store = Store(a.db)
    users = store.users()
    from .survey_stats import report as survey_report
    survey_report(users, store.surveys(), a.out)       # does not need finished trips
    rows = flat_trips(users, store.trips())
    n_all = len({r["participant"] for r in rows})
    per = {}
    for r in rows:
        per[r["participant"]] = per.get(r["participant"], 0) + 1
    rows = [r for r in rows if per[r["participant"]] >= MIN_TRIPS and not r["scripted_stress"]]
    people = sorted({r["participant"] for r in rows})
    if len(people) < 2:
        raise SystemExit(f"Need at least 2 people with {MIN_TRIPS}+ finished trips; found {len(people)}.")
    adaptive, explained = lambda r: r["ranking"] == "adaptive", lambda r: r["explained"] == 1
    tests = [compare("Took top route: adaptive vs fastest-first", paired(rows, "accepted_top", adaptive)),
             compare("Took top route: explained vs not", paired(rows, "accepted_top", explained))]
    for k in LIKERT:
        tests.append(compare(f"{k.capitalize()}: explained vs not", paired(rows, k, explained)))
        tests.append(compare(f"{k.capitalize()}: adaptive vs fastest-first", paired(rows, k, adaptive)))
    holm(tests)

    agree = {}
    for label, k in (("Fastest route", "hit_fastest"), ("No learning", "hit_no_learning"), ("Adaptive (full)", "hit_adaptive")):
        agree[label] = boot([np.mean([r[k] for r in rows if r["participant"] == q]) for q in people])
    sus = [sus_score(u["sus"]) for u in users if u["mode"] == "study" and u["sus"]]
    res = {"started": n_all, "analysed": len(people), "trips": len(rows), "tests": tests, "agreement": agree,
           "sus": {"n": len(sus), "mean": float(np.mean(sus)), "sd": float(np.std(sus, ddof=1)) if len(sus) > 1 else None} if sus else None,
           "caveats": ["Agreement favours whichever method was displayed first (position effect); prefer the randomised comparison.",
                       "The tasks are simulated drives, not real driving."]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    from .report import dot_ci, p_text
    dot_ci([(k, *v, "full" in k) for k, v in agree.items()], "Agreement with participants' choices", a.out, "fig_agreement")
    body = [f"{t['name']} & {t['n']} & {t['without']:.2f} & {t['with']:.2f} & "
            f"{t['difference_ci'][0]:+.2f} [{t['difference_ci'][1]:+.2f}, {t['difference_ci'][2]:+.2f}] & {p_text(t['p_holm'])} \\\\"
            for t in tests if "p" in t]
    (a.out / "tables.tex").write_text("\n".join([
        r"\begin{table*}[t]\centering", rf"\caption{{Within-person comparisons ({len(people)} participants). Wilcoxon signed-rank, Holm-corrected.}}",
        r"\begin{tabular}{lccccc}\hline", r"Comparison (B vs.\ A) & $n$ & Mean A & Mean B & Difference [95\% CI] & $p$ \\ \hline",
        *body, r"\hline\end{tabular}\end{table*}"]) + "\n")
    print(f"{len(people)} of {n_all} participants analysed, {len(rows)} trips")
    for t in tests:
        print(f"  {t['name']}: " + (f"{t['without']:.2f} -> {t['with']:.2f}, p={t['p_holm']:.3f}" if "p" in t else "not enough data"))
    if len(people) < 20:
        print(f"  Only {len(people)} participants: treat this as a pilot. Non-significant does not mean no effect.")
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
