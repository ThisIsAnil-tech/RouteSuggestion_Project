"""Real-trip survey: one real trip, then three what-if questions on the same routes.

Q6 (late)   -> temporary change
Q7 (next)   -> return to normal
Q8 (change) -> lasting change
"""
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel as Schema, Field, model_validator

from . import config as cfg

VEHICLES = ["two_wheeler", "car", "auto", "cab", "large", "other"]
FREQUENCY = ["most_days", "few_a_week", "weekly", "less"]
REASONS = ["faster", "shorter", "less_traffic", "better_road", "safer", "fewer_signals",
           "no_toll", "familiar", "other"]
FEATURES = ["km", "turns", "highway", "arterial"]
OTHER = "other"                           # "my route is not here"

Route = Annotated[int, Field(ge=0, lt=cfg.SURVEY_ROUTES)] | Literal["other"]


class Answers(Schema):
    vehicle: Literal[tuple(VEHICLES)]
    usual: Route
    frequency: Literal[tuple(FREQUENCY)]
    time: Literal[tuple(cfg.SURVEY_TIMES)]
    reasons: list[Literal[tuple(REASONS)]] = Field(min_length=1, max_length=3)
    late: Route
    stress: int = Field(ge=1, le=5)
    next_day: Route
    change: Literal[("family", *VEHICLES)]    # with family, or the new vehicle
    changed: Route

    @model_validator(mode="after")
    def sensible(self):
        if len(set(self.reasons)) != len(self.reasons):
            raise ValueError("Repeated reason.")
        if self.change == self.vehicle != "other":
            raise ValueError("The new vehicle must be a different one.")
        return self


def flat(users, surveys):
    """One row per completed survey. Routes are numbered as shown on screen, from 1."""
    code = {u["id"]: u["code"] for u in users}
    rows = []
    for s in surveys:
        a, routes = s["answers"], s["routes"]
        if not a:
            continue
        show = lambda r: OTHER if r == OTHER else r + 1
        minutes = [r["minutes"][a["time"]] for r in routes]
        row = {"participant": code[s["user"]], "vehicle": a["vehicle"], "n_routes": len(routes),
               "usual_route": show(a["usual"]), "frequency": a["frequency"], "time": a["time"],
               **{f"why_{r}": int(r in a["reasons"]) for r in REASONS},
               "late_route": show(a["late"]), "late_stress": a["stress"],
               "next_day_route": show(a["next_day"]),
               "change": a["change"], "changed_route": show(a["changed"]),
               "switched_when_late": int(a["late"] != a["usual"]),
               "usual_next_day": int(a["next_day"] == a["usual"]),
               "switched_for_good": int(a["changed"] != a["usual"]),
               "fastest_route": int(np.argmin(minutes)) + 1}
        for i in range(cfg.SURVEY_ROUTES):
            r = routes[i] if i < len(routes) else None
            row[f"r{i + 1}_minutes"] = round(minutes[i], 2) if r else None
            row.update({f"r{i + 1}_{k}": round(r[k], 3) if r else None for k in FEATURES})
        rows.append(row)
    return rows


def summary(users, surveys):
    rows = flat(users, surveys)
    mean = lambda v: round(float(np.mean(v)), 4) if v else None
    switched = [r for r in rows if r["switched_when_late"]]
    return {"n": len(rows), "not_listed": sum(r["usual_route"] == OTHER for r in rows),
            "switched_when_late": mean([r["switched_when_late"] for r in rows]),
            "late_stress": mean([r["late_stress"] for r in rows]),
            "switched_n": len(switched),
            "returned_after_switch": mean([r["usual_next_day"] for r in switched]),
            "switched_for_good": mean([r["switched_for_good"] for r in rows]),
            "reasons": {k: mean([r[f"why_{k}"] for r in rows]) for k in REASONS}}
