"""Paper table and figure from the real-trip survey. Run through research.analyze_study.

Each person answers once, so the person is the unit of analysis. "Switched" means
any choice other than their usual route. The next-day question is the baseline: it
shows how often people name another route when nothing has changed.
"""
import json

import numpy as np
from scipy.stats import binomtest, mannwhitneyu

from cogninav.survey import OTHER, REASONS, flat

from .analyze_study import boot, compare, holm
from .report import dot_ci, p_text

CAVEATS = ["Answers are what people say they would do, not what they did.",
           "Travel times are modelled, and identical for every vehicle.",
           "The questions were always asked in the same order (late, next day, lasting change)."]


def share(hits):
    """Proportion with a 95% Wilson interval."""
    hits = [int(h) for h in hits]
    if not hits:
        return {"n": 0}
    ci = binomtest(sum(hits), len(hits)).proportion_ci(method="wilson")
    return {"n": len(hits), "share": sum(hits) / len(hits), "ci": [float(ci.low), float(ci.high)]}


def mcnemar(name, a, b):
    """Exact McNemar test for yes/no answers from the same people."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) < 2:
        return {"name": name, "n": len(a)}
    up, down = int((b > a).sum()), int((b < a).sum())
    return {"name": name, "n": len(a), "without": float(a.mean()), "with": float(b.mean()),
            "difference_ci": boot(b - a), "discordant": [up, down],
            "p": float(binomtest(up, up + down).pvalue) if up + down else 1.0}


def stress_gap(rows):
    name = "Stress (1-5): switched when late vs stayed"
    stay, move = ([r["late_stress"] for r in rows if r["switched_when_late"] == k] for k in (0, 1))
    if min(len(stay), len(move)) < 2:
        return {"name": name, "n": len(rows)}
    rng, a, b = np.random.default_rng(0), np.array(stay), np.array(move)
    d = b[rng.integers(len(b), size=(5000, len(b)))].mean(1) - a[rng.integers(len(a), size=(5000, len(a)))].mean(1)
    return {"name": name, "n": len(rows), "groups": [len(a), len(b)], "without": float(a.mean()),
            "with": float(b.mean()), "difference_ci": [float(b.mean() - a.mean()), *map(float, np.percentile(d, [2.5, 97.5]))],
            "p": float(mannwhitneyu(b, a).pvalue)}


def analyse(rows):
    col = lambda k, r=rows: [x[k] for x in r]
    moved = [r for r in rows if r["switched_when_late"]]
    other_day = [1 - v for v in col("usual_next_day")]
    timed = [r for r in rows if OTHER not in (r["usual_route"], r["late_route"])]   # times known for both
    minutes = np.array([[r[f"r{r[k]}_minutes"] for k in ("usual_route", "late_route")] for r in timed]).reshape(-1, 2)
    tests = [mcnemar("Switched: late vs normal next day", other_day, col("switched_when_late")),
             mcnemar("Switched: lasting change vs normal next day", other_day, col("switched_for_good")),
             compare("Minutes: route when late vs usual route", minutes), stress_gap(rows)]
    holm(tests)
    return {"people": len(rows), "usual_route_not_listed": sum(r["usual_route"] == OTHER for r in rows),
            "shares": {"Switched when late": share(col("switched_when_late")),
                       "Back to usual next day, of those": share(col("usual_next_day", moved)),
                       "Switched after a lasting change": share(col("switched_for_good")),
                       "  with family": share([r["switched_for_good"] for r in rows if r["change"] == "family"]),
                       "  in a new vehicle": share([r["switched_for_good"] for r in rows if r["change"] != "family"])},
            "reasons": {k: share(col(f"why_{k}")) for k in REASONS}, "tests": tests, "caveats": CAVEATS}


def report(users, surveys, out):
    rows = flat(users, surveys)
    if not rows:
        print("Survey: no completed answers yet")
        return
    res = analyse(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "survey.json").write_text(json.dumps(res, indent=1))
    dot_ci([(k.strip().capitalize() if k[0] == " " else k, v["share"], *v["ci"], k[0] != " ")
            for k, v in res["shares"].items() if v["n"]], "Share of people (95% CI)", out, "fig_survey")
    body = [f"{t['name']} & {t['n']} & {t['without']:.2f} & {t['with']:.2f} & "
            f"{t['difference_ci'][0]:+.2f} [{t['difference_ci'][1]:+.2f}, {t['difference_ci'][2]:+.2f}] & {p_text(t['p_holm'])} \\\\"
            for t in res["tests"] if "p" in t]
    (out / "survey_table.tex").write_text("\n".join([
        r"\begin{table*}[t]\centering",
        rf"\caption{{Real-trip survey ({len(rows)} people, stated choices). In each row the first condition is B and the second is A. "
        r"Exact McNemar tests for switching, Wilcoxon signed-rank for minutes, Mann-Whitney for stress; Holm-corrected.}",
        r"\begin{tabular}{lccccc}\hline", r"Comparison (B vs.\ A) & $n$ & Mean A & Mean B & Difference [95\% CI] & $p$ \\ \hline",
        *body, r"\hline\end{tabular}\end{table*}"]) + "\n")
    print(f"Survey: {len(rows)} people")
    for k, v in res["shares"].items():
        print(f"  {k}: " + (f"{v['share']:.0%} [{v['ci'][0]:.0%}, {v['ci'][1]:.0%}], n={v['n']}" if v["n"] else "nobody"))
    for t in res["tests"]:
        print(f"  {t['name']}: " + (f"{t['without']:.2f} -> {t['with']:.2f}, p={t['p_holm']:.3f}" if "p" in t else "not enough data"))
    if len(rows) < 20:
        print(f"  Only {len(rows)} people: treat this as a pilot. Non-significant does not mean no effect.")
    print(f"  Saved to {out}")
