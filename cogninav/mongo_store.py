"""MongoDB storage, a drop-in alternative to store.Store. Selected when MONGODB_URL
is set. The same data as the SQLite backend: no coordinates, no place names, no IP.
A coarse device model is kept, which the join screen discloses."""
import hashlib
import secrets
import time

from pymongo import ASCENDING, MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError


def _hash(token):
    return hashlib.sha256((token or "").encode()).hexdigest()


class MongoStore:
    def __init__(self, url, dbname="cogninav"):
        self.client = MongoClient(url, serverSelectionTimeoutMS=8000, tz_aware=False)
        self.db = self.client[dbname]
        self.db.users.create_index([("token", ASCENDING)], unique=True)
        self.db.users.create_index([("code", ASCENDING)], unique=True)
        self.db.trips.create_index([("user", ASCENDING)])
        self.db.events.create_index([("user", ASCENDING), ("t", ASCENDING)])

    def _next(self, name):
        d = self.db.counters.find_one_and_update(
            {"_id": name}, {"$inc": {"seq": 1}}, upsert=True, return_document=ReturnDocument.AFTER)
        return d["seq"]

    # --- users ---------------------------------------------------------------
    @staticmethod
    def _user(d):
        return dict(id=d["_id"], code=d["code"], mode=d["mode"], created=d["created"],
                    info=d["info"], model=d["model"], blocks=d.get("blocks", []),
                    sus=d.get("sus"), device=d.get("device"))

    def add_user(self, mode, info, model, device=None):
        while True:
            token = secrets.token_urlsafe(24)
            code = "P" + "".join(secrets.choice("23456789ABCDEFGHJKMNPQRSTVWXYZ") for _ in range(5))
            try:
                self.db.users.insert_one({"_id": self._next("users"), "token": _hash(token),
                    "code": code, "mode": mode, "created": time.time(), "info": info,
                    "model": model, "blocks": [], "sus": None, "device": device})
                return token, code
            except DuplicateKeyError:
                continue

    def user(self, token):
        d = self.db.users.find_one({"token": _hash(token)})
        return self._user(d) if d else None

    def user_by_id(self, uid):
        d = self.db.users.find_one({"_id": uid})
        return self._user(d) if d else None

    def users(self):
        return [self._user(d) for d in self.db.users.find().sort("_id")]

    def set_user(self, uid, **kw):
        for k in kw:
            assert k in ("info", "model", "blocks", "sus")
        self.db.users.update_one({"_id": uid}, {"$set": kw})

    def delete_user(self, uid):
        self.db.users.delete_one({"_id": uid})
        self.db.trips.delete_many({"user": uid})
        self.db.events.delete_many({"user": uid})
        self.db.surveys.delete_one({"_id": uid})

    # --- trips ---------------------------------------------------------------
    @staticmethod
    def _trip(d):
        return dict(id=d["_id"], user=d["user"], created=d["created"], status=d["status"], **d["data"])

    def add_trip(self, uid, data):
        tid = self._next("trips")
        self.db.trips.insert_one({"_id": tid, "user": uid, "created": time.time(),
                                  "status": "planned", "data": data})
        return tid

    def trip(self, uid, tid):
        d = self.db.trips.find_one({"_id": tid, "user": uid})
        return self._trip(d) if d else None

    def trips(self, uid=None):
        q = {"user": uid} if uid else {}
        return [self._trip(d) for d in self.db.trips.find(q).sort("_id")]

    def set_trip(self, trip):
        data = {k: v for k, v in trip.items() if k not in ("id", "user", "created", "status")}
        self.db.trips.update_one({"_id": trip["id"]}, {"$set": {"status": trip["status"], "data": data}})

    # --- events --------------------------------------------------------------
    def add_event(self, uid, tid, kind):
        self.db.events.insert_one({"user": uid, "trip": tid, "kind": kind, "t": time.time()})

    def events(self, uid, since):
        return [(d["kind"], d["t"]) for d in
                self.db.events.find({"user": uid, "t": {"$gte": since}})]

    # --- surveys (one per user) ---------------------------------------------
    def surveys(self, uid=None):
        q = {"_id": uid} if uid else {}
        return [dict(user=d["_id"], created=d["created"], routes=d["routes"], answers=d.get("answers"))
                for d in self.db.surveys.find(q).sort("_id")]

    def open_survey(self, uid, routes):
        """Start or restart a survey. A completed one is never replaced."""
        existing = self.db.surveys.find_one({"_id": uid})
        if not existing:
            self.db.surveys.insert_one({"_id": uid, "created": time.time(), "routes": routes, "answers": None})
            return True
        if existing.get("answers") is None:
            self.db.surveys.update_one({"_id": uid}, {"$set": {"created": time.time(), "routes": routes}})
            return True
        return False

    def finish_survey(self, uid, answers):
        r = self.db.surveys.update_one({"_id": uid, "answers": None}, {"$set": {"answers": answers}})
        return r.modified_count > 0
