"""HTTP API and static web app."""
import csv
import io
import json
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel as Schema, Field

from . import config as cfg, survey as real_trip
from .device import device_counts, parse_device
from .explain import explain, explain_fastest
from .model import STYLES, URGENCY, VEHICLES, WEATHER, BaseModel
from .results import flat_trips, summary
from .routing import NoRoute, Places, RoadMap
from .store import Store
from .stress import assess
from .user_model import drift_z, learn, new_user, rank

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = json.loads((Path(__file__).parent / "scenarios.json").read_text(encoding="utf-8"))
CELLS = [("fastest", False), ("fastest", True), ("adaptive", False), ("adaptive", True)]

Lat = Annotated[float, Field(ge=-90, le=90)]
Lon = Annotated[float, Field(ge=-180, le=180)]
Score5 = Annotated[int, Field(ge=1, le=5)]
Vehicle, Style = Literal[tuple(VEHICLES)], Literal[tuple(STYLES)]


class Join(Schema):
    mode: Literal["study", "explore"]
    consent: bool = False
    vehicle: Vehicle
    style: Style


class Plan(Schema):
    origin: tuple[Lat, Lon]
    dest: tuple[Lat, Lon]
    hour: int = Field(ge=0, le=23)
    weekend: bool = False
    urgency: Literal[tuple(URGENCY)] = "normal"
    weather: Literal[tuple(WEATHER)] = "clear"
    task: str | None = None


class Ends(Schema):
    origin: tuple[Lat, Lon]
    dest: tuple[Lat, Lon]


class Start(Schema):
    route: int = Field(ge=0, le=9)
    drive_mode: Literal["virtual", "live"] = "virtual"


class Event(Schema):
    kind: Literal["reroute", "off_route", "harsh_speed"]


class Reroute(Schema):
    position: tuple[Lat, Lon]
    dest: tuple[Lat, Lon]
    kind: Literal["reroute", "off_route"] = "reroute"


class Finish(Schema):
    completed: bool
    followed_share: float = Field(ge=0, le=1)


class Survey(Schema):
    trust: Score5
    understood: Score5
    fit: Score5


class Sus(Schema):
    answers: list[Score5] = Field(min_length=10, max_length=10)


class Prefs(Schema):
    vehicle: Vehicle
    style: Style


def create_app(data_dir=None, admin_key=None, mongo_url=None):
    data_dir = Path(data_dir or os.environ.get("COGNINAV_DATA", ROOT / "data"))
    mongo_url = mongo_url or os.environ.get("MONGODB_URL")
    if mongo_url:
        from .mongo_store import MongoStore
        store = MongoStore(mongo_url, os.environ.get("MONGODB_DB", "cogninav"))
    else:
        store = Store(data_dir / "study.db")
    admin_key = admin_key or os.environ.get("ADMIN_KEY")
    if not admin_key:
        kf = data_dir / "admin_key.txt"
        if not kf.exists():
            kf.write_text(secrets.token_urlsafe(12))
            kf.chmod(0o600)
        admin_key = kf.read_text().strip()
    base = BaseModel.load()
    lazy = os.environ.get("LAZY_TILES") == "1"
    region = roads = places = roads_json = None
    if lazy:
        from .tiles import RegionProvider, TileCache
        mdb = store.db if mongo_url else None
        cache = TileCache(mongo_db=mdb, dirpath=None if mdb is not None else data_dir / "tiles")
        region = RegionProvider(cache)
        map_bbox = [68.0, 6.0, 98.0, 37.0]                 # India; routing is per-trip tiles
    else:
        roads, places = RoadMap(), Places()
        roads_json = json.dumps(roads.main_roads(), separators=(",", ":"))
        map_bbox = roads.bbox
    routing_slots = threading.BoundedSemaphore(4)
    learn_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_):
        print(f"\n  Researcher page: /admin   key: {admin_key}\n", flush=True)
        yield

    app = FastAPI(title="CogniNav", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.store, app.state.admin_key = store, admin_key
    app.add_middleware(GZipMiddleware, minimum_size=2000)

    @app.exception_handler(NoRoute)
    async def no_route(_, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    def me(x_token: Annotated[str | None, Header()] = None):
        u = store.user(x_token)
        if not u:
            raise HTTPException(401, "Please join first.")
        return u

    def admin(x_admin_key: Annotated[str | None, Header()] = None):
        if not secrets.compare_digest((x_admin_key or "").encode(), admin_key.encode()):
            raise HTTPException(401, "Wrong researcher key.")

    Me = Annotated[dict, Depends(me)]

    def stress_now(u):
        now = time.time()
        return assess(store.events(u["id"], now - cfg.STRESS_WINDOW_S), now)

    def own_trip(u, tid, *status):
        t = store.trip(u["id"], tid)
        if not t:
            raise HTTPException(404, "Trip not found.")
        if status and t["status"] not in status:
            raise HTTPException(409, "This trip is not in the right state for that.")
        return t

    def route_for(points):
        return region.router_for(points) if lazy else roads

    def candidates(rm, *a, **k):
        with routing_slots:
            return rm.candidates(*a, **k)

    def profile(u):
        m = u["model"]
        finished = [t for t in store.trips(u["id"]) if t["status"] == "finished"]
        done = {t["task"] for t in finished if t["task"]}
        ew = np.exp(np.array(m["w_logits"][:3])); ew /= ew.sum()
        return {"code": u["code"], "mode": u["mode"], "info": u["info"], "stress": stress_now(u),
                "weights": ew.round(4).tolist(), "theta": np.round(m["theta"], 3).tolist(),
                "drift": {"z": round(drift_z(m), 2), "active": m["drifting"],
                          "trips_seen": m["observations"], "updates": m["updates"],
                          "suppressed": m["suppressed"], "rollbacks": m["rollbacks"]},
                "trips": len(finished), "tasks_done": sorted(done), "sus_done": bool(u["sus"]),
                # first step of the study: never asked once the guided trips have begun
                "survey_due": u["mode"] == "study" and not done
                and not any(s["answers"] for s in store.surveys(u["id"])),
                "history": [{"action": t["action"], "outcome": t["drive_outcome"]} for t in finished[-12:]]}

    @app.get("/api/config")
    def get_config():
        return {"bbox": map_bbox, "lazy": lazy, "scenarios": SCENARIOS}

    @app.get("/api/places")
    def get_places(q: str = "", near: str | None = None):
        if lazy:
            if not near:
                return []
            lat, lon = (float(x) for x in near.split(",")[:2])
            return region.places_near(lat, lon, q[:80])
        return places.search(q[:80])

    @app.get("/api/roads")
    def get_roads():
        return Response(roads_json or "[]", media_type="application/json",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.post("/api/join")
    def join(j: Join, user_agent: Annotated[str | None, Header()] = None):
        if j.mode == "study" and not j.consent:
            raise HTTPException(400, "Consent is needed to take part in the study.")
        token, code = store.add_user(j.mode, {"vehicle": j.vehicle, "style": j.style},
                                     new_user(base), parse_device(user_agent))
        return {"token": token, "code": code}

    @app.get("/api/me")
    def get_me(u: Me):
        return profile(u)

    @app.put("/api/me")
    def put_me(p: Prefs, u: Me):
        store.set_user(u["id"], info=p.model_dump())
        return profile(store.user_by_id(u["id"]))

    @app.get("/api/me/export")
    def export_me(u: Me):
        return {**{k: v for k, v in u.items() if k != "id"}, "trips": store.trips(u["id"]),
                "survey": store.surveys(u["id"])}

    @app.delete("/api/me")
    def delete_me(u: Me):
        store.delete_user(u["id"])
        return {"deleted": True}

    def surveying(u: Me):
        if u["mode"] != "study":
            raise HTTPException(403, "The survey is part of the study.")
        return u

    Respondent = Annotated[dict, Depends(surveying)]

    @app.post("/api/survey/routes")
    def survey_routes(p: Ends, u: Respondent):
        """Routes for the person's real trip, in random order. Neither the two points nor
        any road names are stored."""
        rm = route_for([p.origin, p.dest])
        routes = candidates(rm, p.origin, p.dest, cfg.SURVEY_TIMES["morning"], n=cfg.SURVEY_ROUTES)
        routes = [routes[i] for i in np.random.default_rng().permutation(len(routes))]
        times = {k: rm.times(h) for k, h in cfg.SURVEY_TIMES.items()}
        saved = [{**{k: r[k] for k in real_trip.FEATURES},
                  "minutes": {k: float(t[r["edges"]].sum()) / 60 for k, t in times.items()}} for r in routes]
        geoms = [rm.geometry(r["edges"]).tolist() for r in routes]
        if not store.open_survey(u["id"], saved):
            raise HTTPException(409, "You have already answered the survey.")
        return {"routes": [{**s, "id": i, "via": r["via"], "line": geoms[i]}
                           for i, (s, r) in enumerate(zip(saved, routes))]}

    @app.post("/api/survey")
    def survey_answers(a: real_trip.Answers, u: Respondent):
        s = store.surveys(u["id"])
        if not s:
            raise HTTPException(409, "Choose your trip first.")
        if any(r != real_trip.OTHER and r >= len(s[0]["routes"]) for r in (a.usual, a.late, a.next_day, a.changed)):
            raise HTTPException(400, "Unknown route.")
        if not store.finish_survey(u["id"], a.model_dump()):
            raise HTTPException(409, "You have already answered the survey.")
        return {"ok": True}

    @app.post("/api/plan")
    def plan(p: Plan, u: Me):
        task = next((s for s in SCENARIOS if s["id"] == p.task), None)
        if p.task and not task:
            raise HTTPException(400, "Unknown task.")
        ctx = {**u["info"], "urgency": p.urgency, "weather": p.weather, "hour": p.hour,
               "weekend": p.weekend}
        rm = route_for([p.origin, p.dest])
        routes = candidates(rm, p.origin, p.dest, p.hour, p.weekend, p.weather)
        edges = [r.pop("edges") for r in routes]
        st = stress_now(u)
        stressed = st["stressed"]
        with learn_lock:
            u = store.user_by_id(u["id"])                    # fresh model and block state
            ranked = rank(base, u["model"], routes, ctx, stressed)
            fixed = rank(base, new_user(base), routes, ctx, stressed, attribution=False)
            orders = {"fastest": list(range(len(routes))), "no_learning": fixed["order"],
                      "adaptive": ranked["order"]}
            if u["mode"] == "study":       # permuted blocks of 4: balanced, unpredictable
                blocks = u["blocks"]
                if not blocks:
                    blocks = [int(i) for i in np.random.default_rng().permutation(4)]
                ranking, explained = CELLS[blocks[0]]
            else:
                blocks, ranking, explained = [], "adaptive", True
            shown = orders[ranking]
            trip = {"ctx": ctx, "task": p.task, "scripted": bool(task and task.get("scripted")),
                    "ranking": ranking, "explained": explained, "shown": shown, "orders": orders,
                    "stressed": stressed, "routes": routes, "reroutes": 0,
                    "ranked": {"x": ranked["x"].tolist(), "f": ranked["f"].tolist(),
                               "w": ranked["w"].tolist(), "p": ranked["p"].tolist(),
                               "C": ranked["C"].tolist(), "types": ranked["types"],
                               "order": ranked["order"]}}
            tid = store.add_trip(u["id"], trip)
            if u["mode"] == "study":
                store.set_user(u["id"], blocks=blocks[1:])
        cards = []
        for i in shown:
            card = {**{k: routes[i][k] for k in ("minutes", "km", "turns", "highway", "arterial", "delay_min", "via")},
                    "id": i, "line": rm.geometry(edges[i]).tolist()}
            if explained:
                if ranking == "adaptive":
                    card["explanation"] = explain(i, routes, ranked, ctx, stressed, np.array(u["model"]["theta"]))
                else:
                    card["explanation"] = explain_fastest(i, routes)
            cards.append(card)
        return {"trip": tid, "routes": cards, "stress": st if explained else None}

    @app.post("/api/trips/{tid}/start")
    def start(tid: int, s: Start, u: Me):
        t = own_trip(u, tid, "planned")
        if s.route not in t["shown"]:
            raise HTTPException(400, "Unknown route.")
        t.update(status="driving", chosen=s.route, drive_mode=s.drive_mode,
                 decision_s=round(time.time() - t["created"], 1))
        store.set_trip(t)
        return {"ok": True}

    def record(u, t, kind):
        store.add_event(u["id"], t["id"], kind)
        st = stress_now(u)
        t["stressed"] = t["stressed"] or st["stressed"]
        t["reroutes"] += kind != "harsh_speed"
        store.set_trip(t)
        return st

    @app.post("/api/trips/{tid}/event")
    def event(tid: int, e: Event, u: Me):
        return record(u, own_trip(u, tid, "driving"), e.kind)

    @app.post("/api/trips/{tid}/reroute")
    def reroute(tid: int, r: Reroute, u: Me):
        """New options from the current position, which is used once and not stored."""
        t = own_trip(u, tid, "driving")
        st = record(u, t, r.kind)
        ctx = t["ctx"]
        try:
            rm = route_for([r.position, r.dest])
            routes = candidates(rm, r.position, r.dest, ctx["hour"], ctx["weekend"], ctx["weather"])
        except NoRoute:
            return {"stress": st, "routes": []}
        ranked = rank(base, u["model"], routes, ctx, st["stressed"], attribution=False)
        order = ranked["order"] if t["ranking"] == "adaptive" else range(len(routes))
        return {"stress": st, "routes": [{"line": rm.geometry(routes[i]["edges"]).tolist(),
                                          "minutes": routes[i]["minutes"]} for i in order]}

    @app.post("/api/trips/{tid}/finish")
    def finish(tid: int, f: Finish, u: Me):
        with learn_lock:
            t = own_trip(u, tid, "driving")
            model = store.user_by_id(u["id"])["model"]
            if not f.completed or f.followed_share < 0.3:
                drive = 0.0
            else:
                drive = 1.0 if f.followed_share >= 0.9 else 0.5
            ranked = {**t["ranked"], **{k: np.array(t["ranked"][k]) for k in ("x", "f", "w", "p")}}
            top, pick = ranked["order"][0], t["chosen"]
            if pick == top:
                outcome, followed = drive, (top if drive == 1 else None)
            else:
                outcome, followed = 0.0, (pick if drive >= 0.5 else None)
            model, action = learn(model, ranked, outcome, followed, t["stressed"], time.time())
            store.set_user(u["id"], model=model)
            t.update(status="finished", drive_outcome=drive, action=action,
                     followed_share=round(f.followed_share, 3))
            store.set_trip(t)
        u["model"] = model
        return {"outcome": drive, "action": action, "profile": profile(u)}

    @app.post("/api/trips/{tid}/survey")
    def survey(tid: int, s: Survey, u: Me):
        t = own_trip(u, tid, "finished")
        t["survey"] = s.model_dump()
        store.set_trip(t)
        return {"ok": True}

    @app.post("/api/sus")
    def sus(s: Sus, u: Me):
        store.set_user(u["id"], sus=s.answers)
        return {"ok": True}

    @app.get("/api/admin/summary", dependencies=[Depends(admin)])
    def admin_summary():
        users = store.users()
        return {**summary(users, store.trips()), "survey": real_trip.summary(users, store.surveys()),
                "devices": device_counts(users)}

    @app.get("/api/admin/{name}.csv", dependencies=[Depends(admin)])
    def admin_csv(name: Literal["trips", "participants", "survey"]):
        users = store.users()
        if name == "trips":
            rows = flat_trips(users, store.trips())
        elif name == "survey":
            rows = real_trip.flat(users, store.surveys())
        else:
            rows = [{"participant": u["code"], **u["info"], "updates": u["model"]["updates"],
                     "suppressed": u["model"]["suppressed"], "rollbacks": u["model"]["rollbacks"],
                     **{f"sus{i + 1}": (u["sus"] or [None] * 10)[i] for i in range(10)}}
                    for u in users if u["mode"] == "study"]
        buf = io.StringIO()
        if rows:
            w = csv.DictWriter(buf, rows[0].keys()); w.writeheader(); w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f"attachment; filename={name}.csv"})

    @app.get("/admin")
    def admin_page():
        return FileResponse(ROOT / "web" / "admin.html")

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app
