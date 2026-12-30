"""SQLite storage. Coordinates, place names and IP addresses are never stored."""
import hashlib
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, token TEXT UNIQUE, code TEXT UNIQUE,
  mode TEXT, created REAL, info TEXT, model TEXT, blocks TEXT DEFAULT '[]', sus TEXT, device TEXT);
CREATE TABLE IF NOT EXISTS trips(id INTEGER PRIMARY KEY, user INTEGER REFERENCES users(id) ON DELETE CASCADE,
  created REAL, status TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS events(user INTEGER REFERENCES users(id) ON DELETE CASCADE,
  trip INTEGER, kind TEXT, t REAL);
CREATE TABLE IF NOT EXISTS surveys(user INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  created REAL, routes TEXT, answers TEXT);
CREATE INDEX IF NOT EXISTS ev ON events(user, t);
CREATE INDEX IF NOT EXISTS tr ON trips(user);
"""


def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.executescript("PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL; PRAGMA secure_delete=ON;" + SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(users)")}
        if "device" not in cols:
            self.db.execute("ALTER TABLE users ADD COLUMN device TEXT")

    def run(self, sql, *args):
        with self.lock, self.db:
            return self.db.execute(sql, args)

    def rows(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def add_user(self, mode, info, model, device=None):
        token = secrets.token_urlsafe(24)
        while True:
            code = "P" + "".join(secrets.choice("23456789ABCDEFGHJKMNPQRSTVWXYZ") for _ in range(5))
            try:
                self.run("INSERT INTO users(token,code,mode,created,info,model,device) VALUES(?,?,?,?,?,?,?)",
                         _hash(token), code, mode, time.time(), json.dumps(info), json.dumps(model),
                         json.dumps(device) if device else None)
                return token, code
            except sqlite3.IntegrityError:
                continue

    def user(self, token):
        r = self.rows("SELECT * FROM users WHERE token=?", _hash(token or ""))
        return self._user(r[0]) if r else None

    def user_by_id(self, uid):
        return self._user(self.rows("SELECT * FROM users WHERE id=?", uid)[0])

    @staticmethod
    def _user(r):
        return dict(id=r["id"], code=r["code"], mode=r["mode"], created=r["created"],
                    info=json.loads(r["info"]), model=json.loads(r["model"]),
                    blocks=json.loads(r["blocks"]), sus=json.loads(r["sus"]) if r["sus"] else None,
                    device=json.loads(r["device"]) if r["device"] else None)

    def users(self):
        return [self._user(r) for r in self.rows("SELECT * FROM users ORDER BY id")]

    def set_user(self, uid, **kw):
        for k, v in kw.items():
            assert k in ("info", "model", "blocks", "sus")
            self.run(f"UPDATE users SET {k}=? WHERE id=?", json.dumps(v), uid)

    def add_trip(self, uid, data):
        return self.run("INSERT INTO trips(user,created,status,data) VALUES(?,?,?,?)",
                        uid, time.time(), "planned", json.dumps(data)).lastrowid

    @staticmethod
    def _trip(r):
        return dict(id=r["id"], user=r["user"], created=r["created"], status=r["status"],
                    **json.loads(r["data"]))

    def trip(self, uid, tid):
        r = self.rows("SELECT * FROM trips WHERE id=? AND user=?", tid, uid)
        return self._trip(r[0]) if r else None

    def trips(self, uid=None):
        q = "SELECT * FROM trips" + (" WHERE user=?" if uid else "") + " ORDER BY id"
        return [self._trip(r) for r in self.rows(q, *([uid] if uid else []))]

    def set_trip(self, trip):
        d = {k: v for k, v in trip.items() if k not in ("id", "user", "created", "status")}
        self.run("UPDATE trips SET status=?, data=? WHERE id=?", trip["status"], json.dumps(d), trip["id"])

    def surveys(self, uid=None):
        q = "SELECT * FROM surveys" + (" WHERE user=?" if uid else "") + " ORDER BY user"
        return [dict(user=r["user"], created=r["created"], routes=json.loads(r["routes"]),
                     answers=json.loads(r["answers"]) if r["answers"] else None)
                for r in self.rows(q, *([uid] if uid else []))]

    def open_survey(self, uid, routes):
        """Start or restart a survey. A completed one is never replaced."""
        return self.run("INSERT INTO surveys VALUES(?,?,?,NULL) ON CONFLICT(user) DO UPDATE SET "
                        "created=excluded.created, routes=excluded.routes WHERE answers IS NULL",
                        uid, time.time(), json.dumps(routes)).rowcount > 0

    def finish_survey(self, uid, answers):
        return self.run("UPDATE surveys SET answers=? WHERE user=? AND answers IS NULL",
                        json.dumps(answers), uid).rowcount > 0

    def add_event(self, uid, tid, kind):
        self.run("INSERT INTO events VALUES(?,?,?,?)", uid, tid, kind, time.time())

    def events(self, uid, since):
        return [(r["kind"], r["t"]) for r in
                self.rows("SELECT kind,t FROM events WHERE user=? AND t>=?", uid, since)]

    def delete_user(self, uid):
        self.run("DELETE FROM users WHERE id=?", uid)
        with self.lock:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
