"""Charged attempts form a journal. Only the row named by the committed roll counts exposure."""

import json
from pathlib import Path
import sqlite3
import time
import zlib

from cahokia.iii.config import canonical, fingerprint

ZERO = "0" * 64


class Journal:
    """One owner appends real optimizer applications, preserving work abandoned before a save."""

    def __init__(self, folder: Path, job: int):
        path = folder / "work.sqlite3"
        if path.resolve() != path:
            raise ValueError("redirected journal")
        self.job = job
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS work(
            id INTEGER PRIMARY KEY, job INTEGER NOT NULL, position INTEGER NOT NULL,
            parent INTEGER NOT NULL, identity TEXT NOT NULL, utc REAL NOT NULL, detail BLOB NOT NULL,
            UNIQUE(job,position));
        CREATE INDEX IF NOT EXISTS work_position ON work(position);
        CREATE TABLE IF NOT EXISTS saves(
            id INTEGER PRIMARY KEY,job INTEGER NOT NULL,utc REAL NOT NULL,
            position INTEGER NOT NULL,generation TEXT NOT NULL,seconds REAL NOT NULL,reason TEXT NOT NULL);
        """)
        self.last = (0, ZERO)
        self.position = 0
        self.abandoned = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def row(self, ident):
        result = self.db.execute(
            "SELECT id,job,position,parent,identity,detail FROM work WHERE id=?", (ident,)
        ).fetchone()
        if result is None:
            raise ValueError("checkpoint points outside journal")
        key, job, n, parent, h, raw = result
        record = json.loads(zlib.decompress(raw))
        if (
            record["update"] != n
            or record["job"] != job
            or record["parent"] != parent
            or fingerprint(record) != h
        ):
            raise ValueError("bad application journal row")
        return h, record

    def seek(self, state):
        key, h = state["journal"]
        n = state["update"]
        if not n:
            if (key, h) != (0, ZERO):
                raise ValueError("unexpected opening journal")
        else:
            identity, r = self.row(key)
            if identity != h or r["update"] != n:
                raise ValueError("invalid committed cursor")
        self.last = (key, h)
        self.position = n
        self.abandoned = {}
        for k, update in self.db.execute(
            "SELECT id,position FROM work WHERE position>? ORDER BY id", (n,)
        ):
            _, r = self.row(k)
            old = self.abandoned.get(update)
            if old and old[1]["work"] != r["work"]:
                raise ValueError("work order changed")
            self.abandoned[update] = (k, r)
        if self.abandoned and sorted(self.abandoned) != list(range(n + 1, max(self.abandoned) + 1)):
            raise ValueError("discontinuous abandoned tail")
        return len(self.abandoned)

    def check(self, n, identity):
        if n != self.position + 1:
            raise ValueError("nonconsecutive application")
        if n in self.abandoned and self.abandoned[n][1]["work"] != identity:
            raise ValueError("changed work after rollback")

    def append(self, report):
        n = report["update"]
        self.check(n, report["work"])
        data = dict(report, job=self.job, parent=self.last[0], previous=self.last[1])
        prior = self.abandoned.pop(n, None)
        if prior:
            k, r = prior
            data.update(
                reexecuted=k,
                loss_difference=report["loss"] - r["loss"],
                gradient_difference=report["preclip"] - r["preclip"],
            )
        h = fingerprint(data)
        with self.db:
            key = self.db.execute(
                "INSERT INTO work(job,position,parent,identity,utc,detail) VALUES(?,?,?,?,?,?)",
                (self.job, n, self.last[0], h, time.time(), zlib.compress(canonical(data), 1)),
            ).lastrowid
        self.last = (key, h)
        self.position = n
        return data

    def save(self, identity, seconds, reason):
        with self.db:
            self.db.execute(
                "INSERT INTO saves(job,utc,position,generation,seconds,reason) VALUES(?,?,?,?,?,?)",
                (self.job, time.time(), self.position, identity, seconds, reason),
            )

    def history(self, stop=0):
        key, h = self.last
        position = self.position
        while position > stop:
            digest, r = self.row(key)
            if digest != h or r["update"] != position:
                raise ValueError("committed journal discontinuity")
            yield r
            key, h = r["parent"], r["previous"]
            position -= 1
        if not stop and (key, h) != (0, ZERO):
            raise ValueError("origin discontinuity")
