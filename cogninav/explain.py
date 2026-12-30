"""Explainable Routing Justification (400): Shapley values -> plain sentences."""
import numpy as np

from .model import LAYERS
from .routing import ATTRS

LABELS = {"speed": "Travel time", "direct": "Distance", "highway": "Highway use",
          "arterial": "Main-road use", "simple": "Few turns", "flow": "Smooth traffic"}
STYLE = {"fastest": "quick routes", "highway": "highways", "main_roads": "main roads",
         "calm": "calm, simple routes", "shortest": "short routes"}


def _fact(attr, r, routes):
    others = [o for o in routes if o is not r]
    avg = lambda k: float(np.mean([o[k] for o in others]))
    if attr == "speed":
        d = avg("minutes") - r["minutes"]
        return f"it is about {d:.0f} min quicker than the other routes on average" if d >= 1 else None
    if attr == "direct":
        d = avg("km") - r["km"]
        return f"it is {d:.1f} km shorter than the other routes on average" if d >= 0.3 else None
    if attr == "highway":
        if r["highway"] > avg("highway"):
            return f"{r['highway']:.0%} of it is highway"
        return f"it uses less highway ({r['highway']:.0%})"
    if attr == "arterial":
        if r["arterial"] > avg("arterial"):
            return f"{r['arterial']:.0%} of it follows main city roads"
        return f"it relies less on main city roads ({r['arterial']:.0%})"
    if attr == "simple":
        return f"it has fewer turns ({r['turns']}) than the other routes on average" if r["turns"] < avg("turns") else None
    d = avg("delay_min") - r["delay_min"]
    return f"it is expected to lose {d:.0f} min less to traffic than the other routes on average" if d >= 1 else None


def _reason(layer, ctx, learned):
    if layer == "static":
        if learned:
            return "your recent route choices"
        return f"your preference for {STYLE[ctx['style']]}"
    if layer == "temporal":
        if ctx["urgency"] == "urgent": return "you are in a hurry"
        if ctx["urgency"] == "relaxed": return "you are not in a hurry"
        return "the time of day"
    if layer == "environment":
        if ctx["weather"] != "clear": return f"the {ctx['weather']}"
        return "driving at night" if ctx["hour"] >= 20 or ctx["hour"] < 6 else "clear conditions"
    return "signs of driving stress"


def explain(i, routes, ranked, ctx, stressed, theta):
    """Short sentence plus an auditable breakdown for route i."""
    c = ranked["contrib"][i]                                   # (layer, attribute)
    by_attr = c.sum(0)
    learned = float(np.abs(theta).max()) > 0.5
    facts, layers = [], []
    for k in np.argsort(-by_attr):
        if by_attr[k] <= 1e-4 or len(facts) == 2:
            break
        text = _fact(ATTRS[k], routes[i], routes)
        if text:
            facts.append(text)
            layers.append(LAYERS[int(np.argmax(c[:, k]))])
    is_top = ranked["order"][0] == i
    lead = "Recommended because" if is_top else "Worth considering:"
    if facts:
        tail = " than the other routes on average"
        if len(facts) == 2 and all(f.endswith(tail) for f in facts):
            facts = [facts[0][:-len(tail)], facts[1].removeprefix("it is ") if facts[0].startswith("it is") else facts[1]]
        text = f"{lead} {' and '.join(facts)}."
        why = _reason(layers[0], ctx, learned)
        text += f" This matters most because of {why}." if not why.startswith("you are") \
            else f" This matters most because {why}."
    elif is_top:
        text = "Recommended as the best overall balance; the alternatives score lower overall."
    else:
        text = "An alternative that fits your current situation less well."
    if stressed and is_top:
        text += (" We noticed signs of driving stress, so simpler driving counts for more now."
                 " Your usual preferences stay unchanged.")
    return {"text": text,
            "factors": [{"name": LABELS[a], "value": round(float(v), 4)}
                        for a, v in sorted(zip(ATTRS, by_attr), key=lambda t: -abs(t[1]))],
            "layers": [{"name": n, "weight": round(float(w), 3), "value": round(float(v), 4)}
                       for n, w, v in zip(LAYERS, ranked["w"], c.sum(1))],
            "score": {"S": round(float(ranked["S"][i]), 4), "A": round(float(ranked["A"][i]), 4),
                      "M": round(float(ranked["M"][i]), 4), "C": round(float(ranked["C"][i]), 4)}}


def explain_fastest(i, routes):
    if i == 0:
        d = routes[1]["minutes"] - routes[0]["minutes"]
        return {"text": f"Recommended because it has the shortest estimated travel time"
                        f" ({d:.0f} min quicker than the next route)." if d >= 1 else
                        "Recommended because it has the shortest estimated travel time."}
    d = routes[i]["minutes"] - routes[0]["minutes"]
    return {"text": f"An alternative that is about {max(d, 0):.0f} min slower than the fastest route."}
