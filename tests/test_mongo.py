"""Runs only when MONGODB_TEST_URL points at a MongoDB. The SQLite store is covered
by the API tests; this checks the Mongo backend answers the same contract."""
import os
import uuid

import pytest

from cogninav.model import BaseModel
from cogninav.server import create_app
from cogninav.user_model import new_user

URL = os.environ.get("MONGODB_TEST_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set MONGODB_TEST_URL to run")


@pytest.fixture()
def store():
    from cogninav.mongo_store import MongoStore
    name = "cogninav_test_" + uuid.uuid4().hex[:8]
    s = MongoStore(URL, name)
    yield s
    s.client.drop_database(name)
    s.client.close()


def test_mongo_store_contract(store):
    base = BaseModel.load()
    t1, c1 = store.add_user("study", {"vehicle": "car", "style": "fastest"}, new_user(base),
                            {"model": "Pixel 7", "type": "phone"})
    t2, _ = store.add_user("explore", {"vehicle": "car", "style": "calm"}, new_user(base))
    u = store.user(t1)
    assert u["id"] == 1 and u["code"] == c1 and u["device"]["model"] == "Pixel 7"
    assert store.user("nope") is None and len(store.users()) == 2

    store.set_user(u["id"], blocks=[1, 2, 3])
    assert store.user_by_id(u["id"])["blocks"] == [1, 2, 3]

    tid = store.add_trip(u["id"], {"ctx": {"hour": 9}, "shown": [0, 1]})
    assert tid == 1
    tr = store.trip(u["id"], tid)
    tr.update(status="finished", chosen=0)
    store.set_trip(tr)
    assert store.trip(u["id"], tid)["status"] == "finished" and store.trip(u["id"], tid)["chosen"] == 0
    assert store.trip(store.user(t2)["id"], tid) is None            # not this user's trip
    assert len(store.trips(u["id"])) == 1 and len(store.trips()) == 1

    store.add_event(u["id"], tid, "reroute")
    assert [k for k, _ in store.events(u["id"], 0)] == ["reroute"] and store.events(u["id"], 1e18) == []

    assert store.open_survey(u["id"], [{"km": 3}]) is True
    assert store.open_survey(u["id"], [{"km": 4}]) is True          # not answered yet: may restart
    assert store.finish_survey(u["id"], {"usual": 1}) is True
    assert store.open_survey(u["id"], [{"km": 5}]) is False         # answered: never replaced
    assert store.finish_survey(u["id"], {"usual": 2}) is False
    assert store.surveys(u["id"])[0]["answers"] == {"usual": 1}

    store.delete_user(u["id"])
    assert store.user_by_id(u["id"]) is None and store.trips(u["id"]) == []
    assert store.events(u["id"], 0) == [] and store.surveys(u["id"]) == []


def test_app_runs_on_mongo(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from tests.test_system import ANSWERS, start_survey
    name = "cogninav_test_" + uuid.uuid4().hex[:8]
    monkeypatch.setenv("MONGODB_DB", name)
    with TestClient(create_app(tmp_path, "key", mongo_url=URL)) as c:
        try:
            h, r = start_survey(c)
            assert r.status_code == 200 and len(r.json()["routes"]) == 4
            assert c.post("/api/survey", headers=h, json=ANSWERS).status_code == 200
            s = c.get("/api/admin/summary", headers={"X-Admin-Key": "key"}).json()
            assert s["survey"]["n"] == 1 and s["devices"]["n"] == 1
            assert c.delete("/api/me", headers=h).status_code == 200
        finally:
            c.app.state.store.client.drop_database(name)
