"""Figures (PDF + PNG) and LaTeX tables sized for an IEEE two-column paper."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "pdf.fonttype": 42})


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def p_text(p):
    return "--" if p is None else "$<$0.001" if p < .001 else f"{p:.3f}"


def dot_ci(rows, xlabel, out, name, reference=None):
    """rows: [(label, mean, lo, hi, highlighted)]"""
    fig, ax = plt.subplots(figsize=(3.5, .27 * len(rows) + .7))
    for y, (label, m, lo, hi, hot) in enumerate(rows[::-1]):
        c = BLUE if hot else GREY
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(m, y, "o", color=c, ms=6, mec="white", mew=1)
        ax.annotate(f"{m:.1%}", (hi, y), xytext=(5, 0), textcoords="offset points", va="center", color=INK)
    if reference:
        ax.axvline(reference[1], color=MUTED, lw=1, ls=(0, (5, 3)))
        ax.annotate(f"{reference[0]} {reference[1]:.1%}", (reference[1], len(rows) - .45),
                    ha="right", va="bottom", color=MUTED, fontsize=7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_ylim(-.6, len(rows) - .4); ax.tick_params(length=0)
    ax.margins(x=.14); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.grid(axis="x", color=GRID, lw=.5); ax.set_axisbelow(True); ax.set_xlabel(xlabel)
    _save(fig, out, name)


def simulation_report(out):
    res = json.loads((out / "summary.json").read_text())
    s = res["main"]
    z = np.load(out / "raw.npz")
    names = [str(n) for n in z["policies"]]
    dot_ci([(n, e["all_trips"]["mean"], *e["all_trips"]["ci"], n == "Full system")
            for n, e in s["policies"].items()],
           "Top-1 agreement with simulated driver", out, "fig_accuracy",
           ("perfect-knowledge limit", s["noise_ceiling"]))

    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    d = z["data"][z["groups"] != "stable"][..., 0].mean(0)
    k = 9
    for n, c, off in (("Full system", BLUE, 4), ("No learning", ORANGE, -4), ("Fastest route", AQUA, 0)):
        y = np.convolve(d[:, names.index(n)], np.ones(k) / k, "valid")
        x = np.arange(len(y)) + k // 2 + 1
        ax.plot(x, y, color=c, lw=1.8)
        ax.annotate(n, (x[-1], y[-1]), xytext=(5, off), textcoords="offset points", va="center", color=INK, fontsize=7)
    ax.axvline(50, color=MUTED, lw=1, ls=(0, (5, 3)))
    ax.annotate("preferences change", (50, ax.get_ylim()[1]), xytext=(3, -2), textcoords="offset points",
                va="top", color=MUTED, fontsize=7)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.grid(axis="y", color=GRID, lw=.5); ax.set_xlabel("Trip number"); ax.tick_params(length=0)
    ax.set_ylabel(f"Top-1 agreement ({k}-trip mean)")
    _save(fig, out, "fig_drift")

    def table(s, label, caption):
        cols = ["all_trips", "calm_trips", "stressed_trips", "settled_after_drift"]
        best = {c: max(e[c]["mean"] for e in s["policies"].values()) for c in cols}
        lines = []
        for n, e in s["policies"].items():
            cell = [(r"\textbf{%.1f}" if e[c]["mean"] == best[c] else "%.1f") % (100 * e[c]["mean"]) for c in cols]
            upd = f"{e['updates']:.0f}" if "updates" in e else "--"
            lines.append(" & ".join([n, *cell, f"{e['mrr']:.3f}", upd, p_text(e.get("p_holm"))]) + r" \\")
        return "\n".join([r"\begin{table*}[t]\centering", rf"\caption{{{caption}}}\label{{{label}}}",
                          r"\begin{tabular}{lccccccc}\hline",
                          r"Method & All & Calm & Stressed & After drift & MRR & Updates & $p$ vs.\ full \\ \hline",
                          *lines, r"\hline\end{tabular}\end{table*}"])

    n = s["n_drivers"]
    (out / "tables.tex").write_text(
        "% SIMULATED drivers. Say so wherever these numbers appear.\n"
        + table(s, "tab:sim", f"Top-1 agreement (\\%) with {n} simulated drivers, 100 trips each, on real "
                "Bangalore route alternatives. Holm-corrected paired Wilcoxon tests.") + "\n\n"
        + table(res["shifted_population"], "tab:shift",
                "Same experiment with drivers whose response to context is 60\\% weaker than in training.") + "\n")
