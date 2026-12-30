import numpy as np
import pytest
from fastapi.testclient import TestClient

from cogninav import config as cfg
from cogninav.model import BaseModel, fuse
from cogninav.results import sus_score
from cogninav.routing import RoadMap, attributes
from cogninav.server import create_app
from cogninav.stress import assess
from cogninav.user_model import learn, new_user, rank

CTX = dict(vehicle="car", style="highway", urgency="normal", weather="clear", hour=18, weekend=False)
A, B = (12.93358, 77.69216), (12.9763, 77.5929)


@pytest.fixture(scope="session")
def roads(): return RoadMap()


@pytest.fixture(scope="session")
def routes(roads): return roads.candidates(A, B, 18)


@pytest.fixture(scope="session")
def base(): return BaseModel.load()


def test_routes_are_connected_and_distinct(roads, routes):
    assert len(routes) == 3
    for r in routes:
        e = r["edges"]
        assert (roads.dst[e[:-1]] == roads.src[e[1:]]).all()
        assert abs(roads.length[e].sum() / 1000 - r["km"]) < 1e-6
    assert routes[0]["minutes"] <= routes[1]["minutes"]


@pytest.mark.parametrize("stressed", [False, True])
def test_shapley_values_add_up(base, routes, stressed):
    x, u = attributes(routes), new_user(base)
    out = fuse(base, x, CTX, u["w_logits"], np.array(u["theta"]), stressed)
    mean = fuse(base, np.repeat(x.mean(0)[None], 2, 0), CTX, u["w_logits"], np.array(u["theta"]), stressed)
    np.testing.assert_allclose(out["contrib"].sum((1, 2)), out["S"] - mean["S"][0], atol=1e-9)


def test_weights_normalised_and_stress_boost_bounded(base, routes):
    u = new_user(base)
    calm, tense = rank(base, u, routes, CTX, False)["w"], rank(base, u, routes, CTX, True)["w"]
    assert calm[3] == 0 and calm.sum() == pytest.approx(1)
    assert 0 < tense[3] <= cfg.STRESS_W4_MAX + 1e-9 and tense.sum() == pytest.approx(1)


def test_stress_rule_and_window():
    assert not assess([], 1000)["stressed"]
    assert not assess([("reroute", 990)] * 2, 1000)["stressed"]
    assert assess([("reroute", 990)] * 3, 1000)["stressed"]
    assert not assess([("reroute", 100)] * 3, 1000)["stressed"]


def test_repeated_rejection_recalibrates_but_stress_does_not(base, routes):
    calm = tense = new_user(base)
    for i in range(12):
        r = rank(base, calm, routes, CTX, False)
        calm, _ = learn(calm, r, float(r["order"][0] == 2), 2, False, i)
        r = rank(base, tense, routes, CTX, True)
        tense, action = learn(tense, r, 0.0, 2, True, i)
        assert action == "suppressed_stress"
    start = new_user(base)
    assert calm["updates"] > 0
    before = rank(base, start, routes, CTX, False)["p"][2]
    assert rank(base, calm, routes, CTX, False)["p"][2] > before
    for k in ("w_logits", "theta", "accepted", "offered", "last_accepted"):
        assert tense[k] == start[k]


def test_updates_are_rate_limited(base, routes):
    u = new_user(base)
    for i in range(80):
        r = rank(base, u, routes, CTX, False)
        u, _ = learn(u, r, 0.0, r["order"][-1], False, i, detector=False)
    assert u["updates"] == cfg.MAX_UPDATES_PER_HOUR


def test_sus():
    assert sus_score([5, 1] * 5) == 100 and sus_score([3] * 10) == 50


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(tmp_path, "key")) as c:
        c.dir = tmp_path
        yield c


def join(c, mode="study"):
    r = c.post("/api/join", json=dict(mode=mode, consent=True, vehicle="car", style="fastest"))
    return {"X-Token": r.json()["token"]}


def do_trip(c, h, pick=0, reroutes=0, **finish):
    p = c.post("/api/plan", headers=h, json=dict(origin=A, dest=B, hour=9)).json()
    t = p["trip"]
    assert c.post(f"/api/trips/{t}/start", headers=h, json=dict(route=p["routes"][pick]["id"])).status_code == 200
    for _ in range(reroutes):
        s = c.post(f"/api/trips/{t}/reroute", headers=h, json=dict(position=[12.95, 77.65], dest=B)).json()
    f = c.post(f"/api/trips/{t}/finish", headers=h, json={"completed": True, "followed_share": 1, **finish}).json()
    assert c.post(f"/api/trips/{t}/survey", headers=h, json=dict(trust=4, understood=5, fit=3)).status_code == 200
    return p, f


def test_full_study_flow(client):
    c, h = client, join(client)
    explained = [bool(do_trip(c, h)[0]["routes"][0].get("explanation")) for _ in range(4)]
    assert sum(explained) == 2                                  # one full balanced block
    s = c.get("/api/admin/summary", headers={"X-Admin-Key": "key"}).json()
    assert [x["trips"] for x in s["cells"]] == [1, 1, 1, 1]
    csv = c.get("/api/admin/trips.csv", headers={"X-Admin-Key": "key"}).text
    assert len(csv.strip().splitlines()) == 5
    dump = str(c.get("/api/me/export", headers=h).json())
    assert "77.69216" not in dump and "77.5929" not in dump     # no coordinates are kept
    assert c.delete("/api/me", headers=h).status_code == 200
    assert c.get("/api/me", headers=h).status_code == 401
    assert c.get("/api/admin/summary", headers={"X-Admin-Key": "key"}).json()["trips"] == 0


def test_stressed_trip_is_not_learned_and_affects_next_plan(client):
    c, h = client, join(client, "explore")
    _, f = do_trip(c, h, reroutes=3, followed_share=0.4)
    assert f["action"] == "suppressed_stress" and f["profile"]["stress"]["stressed"]
    p, _ = do_trip(c, h)
    assert "driving stress" in p["routes"][0]["explanation"]["text"]


ANSWERS = dict(vehicle="car", usual=1, frequency="most_days", time="evening", reasons=["faster", "familiar"],
               late=0, stress=4, next_day=1, change="family", changed="other")


def start_survey(c):
    h = join(c)
    return h, c.post("/api/survey/routes", headers=h, json=dict(origin=A, dest=B))


def test_survey_flow(client):
    c, admin = client, {"X-Admin-Key": "key"}
    h, r = start_survey(c)
    routes = r.json()["routes"]
    assert len(routes) == 4 and [x["id"] for x in routes] == [0, 1, 2, 3]
    assert all(x["minutes"]["evening"] > x["minutes"]["night"] for x in routes)
    assert c.post("/api/survey", headers=h, json=ANSWERS).status_code == 200
    assert not c.get("/api/me", headers=h).json()["survey_due"]
    # one survey per person, and a finished one cannot be replaced
    assert c.post("/api/survey", headers=h, json=ANSWERS).status_code == 409
    assert c.post("/api/survey/routes", headers=h, json=dict(origin=A, dest=B)).status_code == 409
    dump = str(c.get("/api/me/export", headers=h).json())
    assert "77.69" not in dump and not any(v in dump for x in routes for v in x["via"])

    h2, _ = start_survey(c)                                     # never switches
    c.post("/api/survey", headers=h2, json={**ANSWERS, "usual": "other", "late": "other",
                                            "next_day": "other", "stress": 2})
    start_survey(c)                                             # never finishes: not counted
    s = c.get("/api/admin/summary", headers=admin).json()
    assert s["participants"] == 3 and s["trips"] == 0           # same people as the guided trips
    v = s["survey"]
    assert (v["n"], v["not_listed"], v["switched_when_late"], v["late_stress"]) == (2, 1, .5, 3)
    assert (v["switched_n"], v["returned_after_switch"], v["switched_for_good"]) == (1, 1, .5)
    lines = c.get("/api/admin/survey.csv", headers=admin).text.strip().splitlines()
    row = dict(zip(lines[0].split(","), lines[1].split(",")))
    assert len(lines) == 3 and (row["usual_route"], row["late_route"], row["changed_route"]) == ("2", "1", "other")
    assert c.delete("/api/me", headers=h).status_code == 200
    assert c.get("/api/admin/summary", headers=admin).json()["survey"]["n"] == 1


def test_survey_rejects_bad_input(client):
    c = client
    assert c.post("/api/survey/routes", headers=join(c, "explore"), json=dict(origin=A, dest=B)).status_code == 403
    h, _ = start_survey(c)
    for bad in (dict(reasons=[]), dict(reasons=["faster", "shorter", "safer", "familiar"]),
                dict(reasons=["faster", "faster"]), dict(late=4), dict(stress=6), dict(change="car")):
        assert c.post("/api/survey", headers=h, json={**ANSWERS, **bad}).status_code == 422, bad


def test_survey_comes_first_and_can_be_skipped(client):
    c, h = client, join(client)
    due = lambda: c.get("/api/me", headers=h).json()["survey_due"]
    assert due()
    s = c.get("/api/config").json()["scenarios"][0]
    p = c.post("/api/plan", headers=h, json=dict(origin=s["from"][1:], dest=s["to"][1:], hour=9, task=s["id"])).json()
    c.post(f"/api/trips/{p['trip']}/start", headers=h, json=dict(route=0))
    assert due()
    c.post(f"/api/trips/{p['trip']}/finish", headers=h, json=dict(completed=True, followed_share=1))
    assert not due()                                            # not asked once trips have begun


def survey_rows(n_late, n_same):
    """n_late people switch only when late (to a route 10 min quicker); n_same never switch."""
    route = lambda m: dict(km=9, turns=5, highway=.1, arterial=.5, minutes={k: m for k in cfg.SURVEY_TIMES})
    users, surveys = [], []
    for i in range(n_late + n_same):
        late = i < n_late
        users.append(dict(id=i, code=f"P{i}"))
        surveys.append(dict(user=i, routes=[route(30), route(40), route(45)],
                            answers={**ANSWERS, "late": 0 if late else 1, "stress": 5 if late else 2, "changed": 1}))
    return users, surveys


def test_survey_analysis(tmp_path):
    from cogninav.survey import flat
    from research.survey_stats import analyse, report
    users, surveys = survey_rows(10, 5)
    r = analyse(flat(users, surveys))
    late, lasting, minutes, stress = r["tests"]
    assert late["p"] == pytest.approx(2 / 2 ** 10) and late["discordant"] == [10, 0]
    assert late["p_holm"] >= late["p"] and lasting["p"] == 1
    assert (minutes["without"], minutes["with"]) == (40, pytest.approx(100 / 3)) and minutes["p"] < .05
    assert stress["difference_ci"][0] == 3 and stress["p"] < .05
    assert r["shares"]["Back to usual next day, of those"]["n"] == 10
    report(users, surveys, tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {"survey.json", "survey_table.tex", "fig_survey.pdf", "fig_survey.png"}
    # unlisted routes have no known time; one answer must not crash; none writes nothing
    surveys[0]["answers"]["usual"] = "other"
    assert analyse(flat(users, surveys))["tests"][2]["n"] == 14
    report(*survey_rows(1, 0), tmp_path / "one")
    report([], [], tmp_path / "none")
    assert not (tmp_path / "none").exists()


UA_PIXEL = "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Mobile Safari/537.36"
UA_IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 16_5 like Mac OS X) AppleWebKit/605.1.15 Version/16.5 Mobile/15E Safari/604.1"
UA_WIN = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"


def test_device_parsing():
    from cogninav.device import device_counts, parse_device
    assert parse_device(UA_PIXEL) == {"model": "Pixel 7", "type": "phone"}
    assert parse_device(UA_IPHONE) == {"model": "iPhone", "type": "phone"}
    assert parse_device(UA_WIN) == {"model": "Windows PC", "type": "desktop"}
    assert parse_device("Mozilla/5.0 (Linux; Android 10; K) Mobile") == {"model": "Android device", "type": "phone"}
    assert parse_device("")["type"] == "other" and parse_device(None)["model"] == "Other"
    c = device_counts([{"device": parse_device(UA_PIXEL)}, {"device": parse_device(UA_PIXEL)},
                       {"device": parse_device(UA_IPHONE)}, {"device": None}, {}])
    assert c["n"] == 3 and c["models"] == [("Pixel 7", 2), ("iPhone", 1)]
    assert dict(c["types"]) == {"phone": 3}


def test_device_is_captured_and_disclosed(client):
    c = client
    h = {"X-Token": c.post("/api/join", json=dict(mode="explore", vehicle="car", style="fastest"),
                           headers={"User-Agent": UA_PIXEL}).json()["token"]}
    assert c.get("/api/me/export", headers=h).json()["device"] == {"model": "Pixel 7", "type": "phone"}
    s = c.get("/api/admin/summary", headers={"X-Admin-Key": "key"}).json()
    assert s["devices"]["models"] == [["Pixel 7", 1]]
    c.delete("/api/me", headers=h)
    assert c.get("/api/admin/summary", headers={"X-Admin-Key": "key"}).json()["devices"]["n"] == 0


def test_access_rules(client):
    c, h1, h2 = client, join(client), join(client)
    p = c.post("/api/plan", headers=h1, json=dict(origin=A, dest=B, hour=9)).json()
    assert c.post(f"/api/trips/{p['trip']}/start", headers=h2, json=dict(route=0)).status_code == 404
    assert c.post(f"/api/trips/{p['trip']}/finish", headers=h1,
                  json=dict(completed=True, followed_share=1)).status_code == 409
    assert c.get("/api/admin/summary").status_code == 401
    assert c.post("/api/join", json=dict(mode="study", vehicle="car", style="fastest")).status_code == 400
    r = c.post("/api/plan", headers=h1, json=dict(origin=[28.6, 77.2], dest=B, hour=9))
    assert r.status_code == 422 and "outside" in r.json()["detail"]


def test_every_task_has_routes(client):
    h = join(client, "explore")
    for s in client.get("/api/config").json()["scenarios"]:
        r = client.post("/api/plan", headers=h, json=dict(origin=s["from"][1:], dest=s["to"][1:], hour=s["hour"],
                        weekend=s["weekend"], urgency=s["urgency"], weather=s["weather"], task=s["id"]))
        assert r.status_code == 200 and len(r.json()["routes"]) == 3, s["id"]
        print(s["id"], r.json()["routes"][0]["explanation"]["text"])


def test_explanations_state_true_facts():
    from cogninav.explain import _fact
    r = [dict(minutes=m, km=k, turns=t, highway=.2, arterial=.2, delay_min=d)
         for m, k, t, d in ((35, 16.4, 15, 9), (35, 16.7, 13, 9), (39, 16, 24, 14))]
    assert _fact("simple", r[0], r) == "it has fewer turns (15) than the other routes on average"
    assert _fact("simple", r[2], r) is None and _fact("speed", r[2], r) is None
    assert _fact("speed", r[0], r).startswith("it is about 2 min quicker")
