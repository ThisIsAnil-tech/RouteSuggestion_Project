"""Local User Model (307), confidence scoring (206) and drift learning (300)."""
import copy

import numpy as np

from . import config as cfg
from .model import K, fuse, softmax
from .routing import attributes, route_type

TYPES = ["highway", "arterial", "local"]
SHARP = cfg.CHOICE_SHARPNESS / cfg.ALPHA     # same sharpness once S is scaled by alpha


def new_user(base):
    return {"version": 1, "w_logits": base.w_logits.tolist(), "theta": [0.0] * K,
            "accepted": {t: 0 for t in TYPES}, "offered": {t: 0 for t in TYPES},
            "last_accepted": None, "trips": 0, "ewma": 0.0, "ewma_var": 0.0,
            "observations": 0, "drifting": False, "updates": 0, "suppressed": 0,
            "update_times": [], "recent": [], "checkpoint": None, "rollbacks": 0}


def acceptance(user, rtype):
    """Laplace-smoothed historical acceptance rate A."""
    return (user["accepted"][rtype] + 1) / (user["offered"][rtype] + 2)


def rank(base, user, routes, ctx, stressed, attribution=True):
    """C = alpha*S + beta*A + gamma*M for each route, plus the ranked order."""
    x = attributes(routes)
    out = fuse(base, x, ctx, user["w_logits"], np.array(user["theta"]), stressed, attribution)
    types = [route_type(r) for r in routes]
    A = np.array([acceptance(user, t) for t in types])
    C = cfg.ALPHA * out["S"] + cfg.BETA * A + cfg.GAMMA * out["M"]
    order = [int(i) for i in np.argsort(-C, kind="stable")]
    last = user["last_accepted"]
    if (len(order) > 1 and C[order[0]] - C[order[1]] < cfg.TIE_TOLERANCE
            and types[order[1]] == last != types[order[0]]):
        order[0], order[1] = order[1], order[0]
    out.update(x=x, A=A, C=C, types=types, order=order, p=softmax(SHARP * C))
    return out


def drift_z(user):
    """Standardised EWMA of (observed - predicted adherence). Negative = the user
    follows the model's choice less often than the model expects."""
    if user["observations"] < cfg.DRIFT_MIN_TRIPS:
        return 0.0
    rho = cfg.EWMA_RHO
    var = max(user["ewma_var"], 1e-3) * rho / (2 - rho)
    return float(user["ewma"] / np.sqrt(var))


def _recalibrate(user, ranked, top, outcome, followed):
    """One bounded gradient step on w and theta (306)."""
    p, w = ranked["p"], ranked["w"]
    if followed is not None:                  # we know which route the user preferred
        g = -p.copy()
        g[followed] += 1
    else:                                     # only know how far the top route was followed
        coef = outcome - (1 - outcome) * p[top] / max(1 - p[top], 1e-3)
        g = -p.copy()
        g[top] += 1
        g *= coef
    g *= cfg.CHOICE_SHARPNESS                 # d loglik / d S
    f, z = ranked["f"], ranked["x"] - 0.5
    active = w > 0
    dw = np.where(active, w * (g @ (f - (f @ w)[:, None])), 0.0)
    dtheta = w[0] * ((g * f[:, 0] * (1 - f[:, 0])) @ z)
    logits = np.array(user["w_logits"]) + cfg.LR_WEIGHTS * np.clip(dw, -2, 2)
    user["w_logits"] = np.clip(logits, -3, 3).tolist()
    theta = np.array(user["theta"]) + cfg.LR_PREFS * np.clip(dtheta, -2, 2)
    user["theta"] = np.clip(theta, -cfg.PREF_LIMIT, cfg.PREF_LIMIT).tolist()


def learn(user, ranked, outcome, followed, stressed, now, gate=True, detector=True):
    """Close the loop after a trip.

    outcome:  1.0 full adherence, 0.5 partial deviation, 0.0 abandonment - of the
              route the MODEL ranked first
    followed: index of the route the user preferred, or None if unknown
    Returns (new_user, what_happened). `gate`/`detector` exist for ablations.
    """
    user = copy.deepcopy(user)
    user["trips"] += 1
    if gate and stressed:                     # Claim 2: stress never changes long-term taste
        user["suppressed"] += 1
        return user, "suppressed_stress"
    top = ranked["order"][0]
    pred = float(ranked["p"][top])
    rho = cfg.EWMA_RHO
    user["observations"] += 1
    if user["observations"] == 1:
        user["ewma_var"] = pred * (1 - pred)
    user["ewma"] = (1 - rho) * user["ewma"] + rho * (outcome - pred)
    user["ewma_var"] = (1 - rho) * user["ewma_var"] + rho * pred * (1 - pred)

    types = ranked["types"]
    user["offered"][types[top]] += 1
    if outcome >= 0.5:
        user["accepted"][types[top]] += outcome
    if followed is not None:
        user["last_accepted"] = types[followed]
        if followed != top:
            user["offered"][types[followed]] += 1
            user["accepted"][types[followed]] += 1
    user["recent"] = (user["recent"] + [outcome])[-50:]

    ck = user["checkpoint"]
    if ck:
        ck["age"] += 1
        if ck["age"] >= cfg.ROLLBACK_AFTER:
            user["checkpoint"] = None
            if np.mean(user["recent"][-cfg.ROLLBACK_AFTER:]) < ck["rate"] - cfg.ROLLBACK_DROP:
                user["w_logits"], user["theta"] = ck["w_logits"], ck["theta"]
                user["rollbacks"] += 1
                user["drifting"] = False
                return user, "rolled_back"

    z = drift_z(user)
    if user["observations"] < cfg.DRIFT_MIN_TRIPS and detector:
        return user, "warming_up"
    if user["drifting"] and z > cfg.DRIFT_Z_RELEASE:
        user["drifting"] = False
    elif not user["drifting"] and z < -cfg.DRIFT_Z:
        user["drifting"] = True
    if detector and not user["drifting"]:
        return user, "validated"

    user["update_times"] = [t for t in user["update_times"] if now - t < 3600]
    if len(user["update_times"]) >= cfg.MAX_UPDATES_PER_HOUR:
        return user, "rate_limited"
    if detector and not user["checkpoint"] and len(user["recent"]) >= cfg.ROLLBACK_AFTER:
        user["checkpoint"] = {"w_logits": user["w_logits"], "theta": user["theta"], "age": 0,
                              "rate": float(np.mean(user["recent"][-cfg.ROLLBACK_AFTER:]))}
    _recalibrate(user, ranked, top, outcome, followed)
    user["updates"] += 1
    user["update_times"].append(now)
    return user, "recalibrated"
