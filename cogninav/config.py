"""Every tunable constant in one place (report these in the paper)."""

# --- Travel-time model (engineering assumptions, NOT measured traffic) --------
# class: free-flow km/h, extra travel time at full peak (1.0 = twice as slow)
ROAD = {
    "motorway": (75, 0.4), "trunk": (48, 1.2), "primary": (36, 1.2),
    "secondary": (32, 1.0), "tertiary": (26, 0.7), "unclassified": (20, 0.3),
    "residential": (17, 0.2), "living_street": (12, 0.1),
}
JUNCTION_DELAY_S = 3.0                    # at every junction of 3+ roads on a main road
WEATHER_SLOWDOWN = {"clear": 1.0, "rain": 1.2, "fog": 1.15}
# Weekday congestion intensity by hour, 0..1; weekends are scaled by 0.5
PEAK = [0, 0, 0, 0, 0, .05, .15, .45, .85, 1, .8, .55,
        .5, .5, .5, .55, .7, .95, 1, .95, .7, .4, .2, .05]
HIGHWAY, ARTERIAL = {"motorway", "trunk"}, {"primary", "secondary"}

# --- Candidate routes (207) ---------------------------------------------------
N_CANDIDATES = 3
MAX_OVERLAP = 0.75                        # routes sharing more length are duplicates
MAX_DETOUR = 1.7                          # drop routes slower than this x fastest

# --- Real-trip survey ---------------------------------------------------------
SURVEY_ROUTES = 4                         # up to this many routes are offered
SURVEY_TIMES = {"early": 6, "morning": 9, "day": 14, "evening": 18, "night": 22}  # hour modelled

# --- Fusion and confidence (205, 206) -----------------------------------------
ALPHA, BETA, GAMMA = 0.70, 0.15, 0.15     # C = a*S + b*A + g*M
CERTAINTY_SCALE = 0.03                    # M = exp(-ensemble std / scale)
CHOICE_SHARPNESS = 14.0                   # P(route) = softmax(sharpness * S)
STRESS_BOOST = 1.5                        # added to the w4 logit while stressed ...
STRESS_W4_MAX = 0.55                      # ... but w4 may never exceed this
TIE_TOLERANCE = 0.003

# --- Inferred cognitive context (204) -----------------------------------------
STRESS_WINDOW_S = 300
STRESS_REROUTES = 3
STRESS_DEVIATIONS = 3
STRESS_HARSH_EVENTS = 5

# --- Behaviour drift learning (300) -------------------------------------------
EWMA_RHO = 0.15
DRIFT_Z = 1.0                             # start recalibrating below -DRIFT_Z
DRIFT_Z_RELEASE = 0.0                     # stop once back above this
DRIFT_MIN_TRIPS = 5
LR_WEIGHTS, LR_PREFS = 0.10, 0.60
PREF_LIMIT = 6.0
MAX_UPDATES_PER_HOUR = 30
ROLLBACK_AFTER, ROLLBACK_DROP = 10, 0.25  # undo if acceptance falls this much
