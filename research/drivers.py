"""Simulated drivers. EVERYTHING this module produces is synthetic.

The utility below deliberately does not share the recommender's functional form:
it works on raw minutes/turns with log, square-root and threshold effects, has
individual random tastes, habit, misreported styles and Gumbel choice noise.
"""
import numpy as np

from cogninav.model import STYLES, URGENCY, VEHICLES, WEATHER
from cogninav.routing import route_type

#           time  dist  hwy  main  turns delay
TASTE = {"fastest":    [3.0, 0.3, 0.3, 0.2, 0.2, 0.5],
         "highway":    [1.4, 0.0, 2.6, 0.2, 0.5, 0.2],
         "main_roads": [1.2, 0.2, -1.0, 2.4, 0.4, 0.2],
         "calm":       [0.8, 0.1, -0.8, 0.3, 1.8, 1.2],
         "shortest":   [0.9, 2.6, -0.3, 0.2, 0.2, 0.2]}


class Driver:
    def __init__(self, rng, true_style=None, honest=0.8, context_strength=1.0):
        self.rng = rng
        self.vehicle = str(rng.choice(VEHICLES, p=[.5, .4, .1]))
        self.set_style(true_style or str(rng.choice(STYLES)))
        self.stated = self.style if rng.random() < honest else str(rng.choice(STYLES))
        self.habit, self.last = rng.uniform(0, 0.5), None
        self.ctx_k = context_strength * rng.uniform(0.6, 1.4)

    def set_style(self, style):
        self.style = style
        self.taste = np.array(TASTE[style]) + self.rng.normal(0, 0.35, 6)

    def context(self):
        r = self.rng
        return {"vehicle": self.vehicle, "style": self.stated,
                "urgency": str(r.choice(URGENCY, p=[.25, .5, .25])),
                "weather": str(r.choice(WEATHER, p=[.72, .22, .06]))}

    def utilities(self, routes, ctx, stressed):
        t = np.array([r["minutes"] for r in routes])
        km = np.array([r["km"] for r in routes])
        turns = np.array([r["turns"] for r in routes], float)
        hw = np.array([r["highway"] for r in routes])
        art = np.array([r["arterial"] for r in routes])
        delay = np.array([r["delay_min"] for r in routes])
        b, k = self.taste.copy(), self.ctx_k
        night = ctx["hour"] >= 20 or ctx["hour"] < 6
        if ctx["urgency"] == "urgent": b[0] += 2.0 * k
        if ctx["urgency"] == "relaxed": b[0] -= 0.4 * k; b[4] += 0.4 * k
        if ctx["weather"] != "clear":
            b[3] += (1.6 if self.vehicle == "two_wheeler" else 0.8) * k
            b[4] += 0.5 * k
        if night: b[2] += 0.5 * k; b[3] += 0.8 * k
        if self.vehicle == "two_wheeler": b[2] -= 0.6 * k
        if self.vehicle == "large": b[4] += 0.7 * k
        if stressed: b[4] += 3.0 * k; b[2] -= 1.5 * k; b[0] -= 0.5 * k
        extra = t - t.min()
        u = (-b[0] * np.log1p(extra / 4) - 0.35 * np.maximum(extra - 15, 0) / 5
             - b[1] * (km - km.min()) / 3 + b[2] * np.sqrt(hw) + b[3] * art
             - b[4] * np.log1p(turns) - b[5] * (delay - delay.min()) / 6)
        if self.last:
            u = u + self.habit * np.array([route_type(r) == self.last for r in routes])
        return u

    def choose(self, routes, ctx, stressed):
        u = self.utilities(routes, ctx, stressed) * 1.6
        pick = int(np.argmax(u + self.rng.gumbel(size=len(routes))))
        self.last = route_type(routes[pick])
        return pick
