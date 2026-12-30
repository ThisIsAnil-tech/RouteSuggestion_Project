# CogniNav

A working research prototype of self-adaptive, explainable, context-aware route recommendation, on real Bengaluru roads. Python backend, plain JavaScript frontend, no external map API and no build step.

## Run it

Needs Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

```bash
python -m cogninav
```

Open http://localhost:8000. The researcher page is http://localhost:8000/admin; its key is printed when the server starts.

## Share it with friends

Keep the server running on your computer and open a second terminal. Cloudflare quick tunnels give a temporary public https link without an account (install `cloudflared` first):

```bash
cloudflared tunnel --url http://localhost:8000
```

Send friends the `https://….trycloudflare.com` link. It works only while both terminals are open, and the link changes each time. Returning friends lose their place if the link changes, so ask them to finish in one sitting.

By default all data goes to `data/study.db` on your computer. **Back that file up.** Free cloud hosts often wipe local files on restart, which would delete your study.

### Cover anywhere in India (lazy map tiles)

By default the app routes on the committed Bengaluru pack. Set `LAZY_TILES=1` and it instead builds the map for each trip's area on demand from public Overture data, caching it, so it works **anywhere the data covers** without shipping a nationwide graph.

```bash
export LAZY_TILES=1
python -m cogninav
```

- **First trip in a new area takes ~30-60 s** while its ~33 km tiles build; after that they are served from the cache instantly.
- Tiles are cached in **MongoDB** when `MONGODB_URL` is set, otherwise in `data/tiles/`. Each tile is about 5 MB.
- Needs `pyarrow` installed and outbound access to `overturemaps-us-west-2.s3.amazonaws.com`.
- The map spans India; routing uses only the tiles a trip needs, so memory stays small (a few tiles at a time). The offline road-drawing fallback is off in this mode.
- The 12 guided study trips are still the fixed Bengaluru scenarios; only the real-trip survey (and "Just try it") use the person's own area.

### Store in MongoDB instead

Set `MONGODB_URL` (and optionally `MONGODB_DB`, default `cogninav`) and the server writes everything to MongoDB rather than SQLite. The researcher board and the analysis scripts work the same either way. Keep the URL out of git; pass it as an environment variable:

```bash
export MONGODB_URL='mongodb+srv://...'
python -m cogninav
```

## Deploy it online

The survey and study data live in MongoDB (set `MONGODB_URL`), so any host works even if its disk is wiped on restart. The app needs no build step.

Set two environment variables on the host:

| Variable | Value |
|---|---|
| `MONGODB_URL` | your Atlas connection string (keep it secret) |
| `ADMIN_KEY` | a researcher-page password you choose, so it stays the same across restarts |

Start command, for any host that provides a `$PORT`:

```bash
python -m cogninav --host 0.0.0.0 --port $PORT
```

**Render** (free, gives an HTTPS link): New → Blueprint, pick this repo; `render.yaml` fills in the build and start commands and prompts for `ADMIN_KEY` and `MONGODB_URL`. **Railway / Heroku-style hosts** use the `Procfile` instead. Either way, open your `https://…` link for the app and `…/admin` for the results.

In **MongoDB Atlas → Network Access**, add `0.0.0.0/0` (allow from anywhere): cloud hosts use changing IPs, so a single-IP allowlist will time out.

No HTTPS link, just your own computer? Keep `python -m cogninav` running and expose it with a Cloudflare quick tunnel (above). HTTPS is needed for the device and location features to work in the browser.

## What friends do

- **Join the study:** 8 questions about one trip they really make (described below), then 12 guided trips, a 3-question rating after each, then the 10-question System Usability Scale.
- **Just try it:** any trip, always adaptive, with explanations. Not counted in the results.

In the study, each trip is randomly given one of four conditions, balanced in blocks of four per person: fastest-first or adaptive ranking, with or without an explanation. Participants are not told which. Do not tell them either.

### The real-trip survey

| Question | What it measures |
|---|---|
| 1-3. From, to, vehicle, usual route (3 or 4 shown, or "My route is not here") | The baseline choice |
| 4-5. How often, what time, and up to 3 reasons | Habit and stated reasons |
| 6. "You are 15 minutes late. Which route now?" plus stress, 1 to 5 | Temporary change |
| 7. "Next day, a normal day. Which route?" | Whether they return to normal |
| 8. "From now on, you travel with family or in a different vehicle. Which route?" | Lasting change |

Routes are in random order, which stays the same for all questions, with nothing recommended or pre-selected. Travel times appear only from question 6, once the time of day is known. Question 8 also asks which change the person has in mind, because "family" and "new vehicle" may lead to different routes. The survey comes before the guided trips, so those trips cannot influence its answers. People with no such trip in Bengaluru can skip it, and it is not offered once a guided trip is finished. Results are on the researcher page and in `survey.csv`; the participant code links them to `trips.csv`. They do not train the model.

`research.analyze_study` writes `survey.json`, `survey_table.tex` and `fig_survey`. It tests four things, Holm-corrected:

- Do more people leave their usual route when late than on the normal next day (exact McNemar)?
- Do more people leave it after a lasting change than on the normal next day (exact McNemar)?
- Is the route picked when late quicker than the usual one (Wilcoxon signed-rank)? People whose usual or late route was not listed are left out, because its time is unknown.
- Do people who switch when late report more stress than those who stay (Mann-Whitney)?

Shares, including how many returned to their usual route, get 95% Wilson intervals. "Family" and "new vehicle" are only described, not compared.

## Get results for the paper

```bash
pip install -r requirements-research.txt
```

| Command | What it gives | Data |
|---|---|---|
| `python -m research.analyze_study` | `results/study/`: tests, LaTeX tables, figures, for the guided trips and the survey | Your friends' real trips |
| `python -m research.experiment` | `results/simulation/`: ablation, drift curve, latency | **Simulated** drivers, real routes |
| `python -m research.train_base` | Retrains the base model | Simulated drivers |
| `python -m pytest tests` | Checks the system | |

## How it maps to the specification

| Part | Where | How |
|---|---|---|
| Candidate routes (207) | `cogninav/routing.py` | Up to 3 distinct routes from 5 cost profiles on a 217,532-junction road graph |
| Contextual fusion (200-205) | `cogninav/model.py` | Four small networks (you, timing, conditions, stress); `S = Σ w·f`; 5-member ensemble |
| Confidence (206) | `cogninav/user_model.py` | `C = 0.70·S + 0.15·A + 0.15·M`; A is Laplace-smoothed acceptance, M is ensemble agreement |
| Inferred stress (204) | `cogninav/stress.py` | 3 reroutes or 3 deviations, or 5 harsh speed changes, in 5 minutes |
| Drift learning (300) | `cogninav/user_model.py` | Standardised EWMA of (observed − predicted) adherence, then one gradient step; skipped under stress (claim 2), rate-limited, with rollback |
| Explanations (400) | `cogninav/explain.py` | Exact Shapley values turned into template sentences |

All constants are in `cogninav/config.py`.

## Simulation results so far

300 simulated drivers × 100 trips. "Agreement" means the method's first choice was the route the driver took. A method that knew each driver's exact preferences would reach 77.1%, because the drivers' choices include randomness.

| Method | Agreement | After preferences change | Model updates |
|---|---|---|---|
| Fastest route | 60.2% | 59.6% | – |
| Online logit (learning baseline) | 64.5% | 65.5% | – |
| No learning | 66.4% | 59.2% | 0 |
| No cognitive layer | 68.2% | 65.0% | 37 |
| **Full system** | **68.8%** | **65.5%** | **31** |
| No stress gate | 69.0% | 66.2% | 38 |
| No drift detector | 69.5% | 67.4% | 84 |

What this supports, and what it does not:

- Learning and context beat the fastest route, and beat the same system without learning.
- **The stress gate and the drift detector did not improve accuracy.** Both cost a little (0.3 and 0.7 points). The detector's benefit is about 63% fewer updates. The gate guarantees that stressed trips never change long-term preferences, but that guarantee did not raise agreement here.
- The cognitive layer helped on stressed trips (74.0% vs 69.4%). With drivers whose response to context is 60% weaker than in training, it made results slightly worse overall (66.1% vs 66.6%).
- The base model was trained on drivers from the same simulator family, which favours it. These numbers cannot show how real people behave.

## Limits to state in the paper

- **Not on-device yet.** The engines run on the Python server. They need no cloud service and are small (17 KB base model, under 1 KB per user), but do not claim that friends' data stayed on their own devices.
- Travel times are modelled from road class and hour. There is no live traffic, and turn restrictions are not included.
- Stress is a behavioural rule. It has not been checked against heart rate, a questionnaire or any other measure. Task T7 asks people to press Recalculate, so it only shows that detection works; the analysis excludes it.
- The survey asks what people think they would do, not what they did. Its routes and times are the same for every vehicle: roads closed to bikes or autos are not excluded. Occasionally only 2 distinct routes exist.
- Study trips are simulated drives. GPS driving exists in "Just try it" but has not been road-tested.
- The local user model is not encrypted, and the federated, voice and CAN-bus embodiments are not built.

## Data and privacy

Stored under a random code: vehicle, stated preference, route features, choices, ratings, and a coarse device model (e.g. "Pixel 7", "iPhone") read from the browser. Not stored: names, IP addresses, the raw User-Agent string, coordinates, place names of free trips. The device model is disclosed on the join screen. Guided trips store only the task number. The survey stores the answers and the length, times, turns and road types of the routes shown, not road names. GPS fixes stay in the browser, except the current position sent when asking for a new route, which is used once and not saved. Participants can download their data in the app.

If a friend's map background loads, their browser fetches it from OpenStreetMap, which sees their IP address and the area viewed. Without it, the app draws its own road map.

## Credits

Roads and areas © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors and [Overture Maps Foundation](https://docs.overturemaps.org/attribution/) (release 2026-12-16.0). `cogninav/data/map.npz` is a derived database under the [ODbL](https://opendatacommons.org/licenses/odbl/). Map display by [Leaflet](https://leafletjs.com) (BSD-2). Rebuild for another city with `tools/build_map.py`.
