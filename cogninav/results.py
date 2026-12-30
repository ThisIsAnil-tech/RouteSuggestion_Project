"""Study metrics shared by the researcher page and the offline analysis."""
import numpy as np

LIKERT = ["trust", "understood", "fit"]
POLICIES = ["fastest", "no_learning", "adaptive"]


def flat_trips(users, trips):
    """One row per finished study trip; participants only as random codes."""
    by_id = {u["id"]: u for u in users if u["mode"] == "study"}
    count, rows = {}, []
    for t in trips:
        u = by_id.get(t["user"])
        if not u or t["status"] != "finished":
            continue
        n = count[u["id"]] = count.get(u["id"], 0) + 1
        shown, pick, s = t["shown"], t["chosen"], t.get("survey") or {}
        rows.append({
            "participant": u["code"], "trip_no": n, "task": t["task"] or "",
            "scripted_stress": int(t["scripted"]), "drive_mode": t["drive_mode"],
            "ranking": t["ranking"], "explained": int(t["explained"]),
            "vehicle": t["ctx"]["vehicle"], "stated_style": t["ctx"]["style"],
            "urgency": t["ctx"]["urgency"], "weather": t["ctx"]["weather"], "hour": t["ctx"]["hour"],
            "n_routes": len(shown), "chosen_position": shown.index(pick) + 1,
            "accepted_top": int(shown[0] == pick), "drive_outcome": t["drive_outcome"],
            "followed_share": t["followed_share"], "reroutes": t["reroutes"],
            "stressed": int(t["stressed"]), "learning_action": t["action"],
            "decision_s": t.get("decision_s"),
            **{f"hit_{p}": int(t["orders"][p][0] == pick) for p in POLICIES},
            "predicted_p": t["ranked"]["p"][t["orders"]["adaptive"][0]],
            "chosen_minutes": t["routes"][pick]["minutes"],
            "fastest_minutes": min(r["minutes"] for r in t["routes"]),
            **{k: s.get(k) for k in LIKERT}})
    return rows


def sus_score(answers):
    """Standard System Usability Scale scoring, 0-100."""
    return 2.5 * sum((a - 1) if i % 2 == 0 else (5 - a) for i, a in enumerate(answers))


def _mean(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def summary(users, trips):
    rows = flat_trips(users, trips)
    study = [u for u in users if u["mode"] == "study"]
    cells = []
    for ranking in ("fastest", "adaptive"):
        for ex in (0, 1):
            r = [x for x in rows if x["ranking"] == ranking and x["explained"] == ex]
            cells.append({"ranking": ranking, "explained": ex, "trips": len(r),
                          "participants": len({x["participant"] for x in r}),
                          "accepted_top": _mean([x["accepted_top"] for x in r]),
                          "full_adherence": _mean([float(x["drive_outcome"] == 1) for x in r]),
                          **{k: _mean([x[k] for x in r]) for k in LIKERT}})
    actions = {}
    for x in rows:
        actions[x["learning_action"]] = actions.get(x["learning_action"], 0) + 1
    sus = [sus_score(u["sus"]) for u in study if u["sus"]]
    return {"participants": len(study), "active": len({x["participant"] for x in rows}),
            "trips": len(rows), "stressed_trips": sum(x["stressed"] for x in rows),
            "cells": cells, "actions": actions, "sus_n": len(sus), "sus_mean": _mean(sus),
            "agreement": {p: _mean([x[f"hit_{p}"] for x in rows]) for p in POLICIES},
            "explorers": sum(u["mode"] == "explore" for u in users)}
