"""One IV budget, one owner, an append-only attempt history and portable resource sampling."""

from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time
from threading import Event, Thread

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import exclusive, locked
from cahokia.iii.config import canonical, fingerprint
from cahokia.runtime.resources import ResourceGuard

RECEIVED = 1797996043
DEADLINE = RECEIVED + 14 * 86400
BUDGET = 604800
GIB = 1 << 30
LIMIT = 49 * GIB
AUTHORITY = dict(
    operator="Luke",
    campaign="assembly-fresh-v1",
    received=RECEIVED,
    deadline=DEADLINE,
    seconds=BUDGET,
    allocation=LIMIT,
    metal=True,
    trajectories=1,
    donor=False,
)
ROOT = Path(__file__).resolve().parents[3]


def home():
    p = artifact_home() / "iv"
    if p.resolve() != p:
        raise ValueError("redirected project")
    return p


def file_hash(path, tick=None):
    h = sha256()
    with path.open("rb") as f:
        while b := f.read(4 << 20):
            h.update(b)
            if tick:
                tick()
    return h.hexdigest()


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put(path, record):
    """Publish a small record via a same-directory atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.resolve() != path or path.is_symlink():
        raise ValueError("redirected record")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}")
    with tmp.open("xb") as f:
        f.write(canonical(record) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync(path.parent)


def read(path):
    if path.resolve() != path:
        raise ValueError("redirected record")
    return json.loads(path.read_bytes())


def space(growth=0):
    """Charge actual allocation once per inode, including private historical evidence."""
    used = 0
    seen = set()
    root = artifact_home()

    def fail(exc):
        raise exc

    for parent, _, files in os.walk(root, onerror=fail):
        for name in files:
            try:
                meta = os.lstat(os.path.join(parent, name))
            except FileNotFoundError:
                # Short-lived SQLite journals and status replacements can race a read.
                if Path(parent) != home():
                    raise
                continue
            key = (meta.st_dev, meta.st_ino)
            if key not in seen:
                used += meta.st_blocks * 512
                seen.add(key)
    free = shutil.disk_usage(root).free
    if growth < 0 or used + growth + 2 * GIB > LIMIT or free - growth < 17 * GIB:
        raise RuntimeError(f"storage reserve: {used}, {growth}, {free}")
    return dict(allocated=used, physical_free=free, projected=used + growth + 2 * GIB)


def rows():
    path = home() / "ledger.sqlite3"
    if not path.is_file():
        return []
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        return [dict(x) for x in con.execute("select * from attempts order by id")]


def report():
    records = rows()
    used = sum(r["seconds"] for r in records)
    path = home() / "status.json"
    return dict(
        authority=AUTHORITY,
        used=used,
        remaining=BUDGET - used,
        wall_remaining=DEADLINE - time.time(),
        entries=len(records),
        active=locked(home() / "owner.lock"),
        global_lock=locked(artifact_home() / "compute.lock"),
        last=records[-1] if records else None,
        progress=read(path) if path.exists() else None,
    )


class Session:
    def __init__(self, db, phase, reserve, seconds):
        self.db = db
        self.phase = phase
        self.reserve = reserve
        self.start = time.monotonic()
        self.utc = time.time()
        used = db.execute("select coalesce(sum(seconds),0) from attempts").fetchone()[0]
        self.allowance = min(BUDGET - used - reserve, DEADLINE - self.utc - reserve, seconds)
        if (
            not math.isfinite(self.allowance)
            or self.allowance < 30
            or reserve < 0
            or self.utc < RECEIVED
        ):
            raise TimeoutError("no IV window")

        def repo(*a):
            return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()

        self.rev = repo("rev-parse", "HEAD")
        self.dirty = bool(repo("status", "--porcelain", "--untracked-files=all"))
        self.id = db.execute(
            "INSERT INTO attempts(phase,start,heartbeat,seconds,owner,revision,dirty,authority) VALUES(?,?,?,?,?,?,?,?)",
            (
                phase,
                self.utc,
                self.utc,
                0,
                os.getpid(),
                self.rev,
                int(self.dirty),
                fingerprint(AUTHORITY),
            ),
        ).lastrowid
        db.commit()
        self.done = Event()
        self.error = None
        self.resources = ResourceGuard(artifact_home())
        self.last_space = 0
        self.last_meta = {}
        self.peak = 0
        self.pause = None
        self.worker = Thread(target=self.beat, name="iv-ledger", daemon=True)

    @property
    def elapsed(self):
        return time.monotonic() - self.start

    @property
    def left(self):
        return min(self.allowance - self.elapsed, DEADLINE - time.time() - self.reserve)

    def beat(self):
        try:
            with closing(sqlite3.connect(home() / "ledger.sqlite3")) as con:
                while not self.done.wait(10):
                    con.execute(
                        "update attempts set heartbeat=?,seconds=? where id=? and end is null",
                        (time.time(), self.elapsed, self.id),
                    )
                    con.commit()
        except BaseException as exc:
            self.error = exc

    def tick(self, memory=0, *, growth=0, margin=20, training=False):
        if self.error is not None:
            raise RuntimeError("ledger heartbeat") from self.error
        self.peak = max(self.peak, memory)
        if memory > 11 * GIB or self.left < margin:
            raise RuntimeError("memory or time reserve")
        record, stop = self.resources.sample(memory)
        if record:
            with (home() / "readings.jsonl").open("ab") as f:
                f.write(
                    canonical(dict(at=time.time(), job=self.id, memory=memory, **record)) + b"\n"
                )
            if not record["on_ac"] and record["battery_percent"] <= 27:
                self.pause = "low battery"
            if training and self.resources.strikes >= 2:
                self.pause = "resource warning"
        if stop:
            raise RuntimeError(stop)
        if growth or time.monotonic() - self.last_space >= 60:
            self.last_meta = space(growth)
            self.last_space = time.monotonic()
        return self.pause

    def show(self, **values):
        put(
            home() / "status.json",
            dict(
                job=self.id,
                phase=self.phase,
                utc=time.time(),
                pid=os.getpid(),
                revision=self.rev,
                elapsed=self.elapsed,
                left=self.left,
                peak=self.peak,
                resources=vars(self.resources.last),
                storage=self.last_meta,
                **values,
            ),
        )


def initialize(db):
    receipt = home() / "authority.json"
    db.execute("""CREATE TABLE IF NOT EXISTS attempts(
       id integer primary key, phase text not null, start real not null, heartbeat real not null,
       end real, seconds real not null check(seconds>=0), outcome text, owner integer not null,
       revision text not null, dirty integer not null, authority text not null, peak integer)""")
    previous = rows()
    now = time.time()
    if now < RECEIVED or now >= DEADLINE:
        raise TimeoutError("outside IV authorization")
    if not previous:
        if receipt.exists() or (home() / "head.json").exists():
            raise RuntimeError("missing IV accounting")
        put(receipt, AUTHORITY)
        db.execute(
            "INSERT INTO attempts VALUES(1,'setup',?,?,?,?, 'completed',?,?,0,?,0)",
            (
                RECEIVED,
                now,
                now,
                now - RECEIVED,
                os.getpid(),
                "a7e3fe685cb825eefb692714d2601516a363540f",
                fingerprint(AUTHORITY),
            ),
        )
    else:
        if read(receipt) != AUTHORITY or any(
            r["id"] != i
            or r["authority"] != fingerprint(AUTHORITY)
            or r["start"] < RECEIVED
            or (i < len(previous) and r["end"] is None)
            or not math.isfinite(r["seconds"])
            for i, r in enumerate(previous, 1)
        ):
            raise RuntimeError("IV authority or ledger mismatch")
        last = previous[-1]
        if last["end"] is None:
            # Both locks prove this owner exited. Charge a full unobserved heartbeat,
            # bounded by the recovery time. A closed laptop cannot spend active compute.
            duration = max(last["seconds"], min(last["seconds"] + 10, now - last["start"]))
            db.execute(
                "update attempts set end=?, seconds=?, outcome='abandoned' where id=?",
                (now, duration, last["id"]),
            )
    db.commit()


@contextmanager
def session(phase, *, reserve=0, seconds=BUDGET):
    os.umask(0o077)
    with exclusive(artifact_home() / "compute.lock"), exclusive(home() / "owner.lock"):
        path = home() / "ledger.sqlite3"
        if path.resolve() != path:
            raise ValueError("redirected ledger")
        with closing(sqlite3.connect(path)) as db:
            initialize(db)
            s = Session(db, phase, reserve, seconds)
            s.worker.start()
            outcome = "failed"
            try:
                s.tick()
                s.show(state="starting")
                yield s
                s.tick(margin=0)
                outcome = "paused" if s.pause else "completed"
            finally:
                s.done.set()
                s.worker.join()
                now = time.time()
                db.execute(
                    "update attempts set end=?,seconds=?,heartbeat=?,outcome=?,peak=? where id=?",
                    (now, s.elapsed, now, outcome, s.peak, s.id),
                )
                db.commit()


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
