"""Inferred Cognitive Context (204): rule-based stress state from trip events.

This is a behavioural proxy (rerouting, leaving the route, harsh speed changes).
It has not been validated against a physiological or self-reported measure.
"""
from . import config as cfg

EVENTS = {"reroute", "off_route", "harsh_speed"}


def assess(events, now):
    """events: [(kind, unix_time)]. No telemetry -> neutral state."""
    n = {k: 0 for k in EVENTS}
    for kind, t in events:
        if kind in n and 0 <= now - t <= cfg.STRESS_WINDOW_S:
            n[kind] += 1
    level = max(n["reroute"] / cfg.STRESS_REROUTES, n["off_route"] / cfg.STRESS_DEVIATIONS,
                n["harsh_speed"] / cfg.STRESS_HARSH_EVENTS)
    return {"stressed": level >= 1, "level": round(min(level, 1.0), 2), "counts": n}
