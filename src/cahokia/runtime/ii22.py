"""Explicit II.2 release identities and one finite, operator-authorized schedule."""

import hashlib
import json
import math
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from cahokia.campaign import artifact_home, previous_phase_seconds
from cahokia.data.events import rng_for
from cahokia.runtime.ii_transition import sha

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE.parents[1]
HISTORY = "1e87709113870265840b2a9ba121df112db75f33"
PARENT = "378c86c1e254b71ed9c41b82e2eed5a44f2d1b3102d6cb2d3264e1b349d94e08"
DIGEST = "ef51087259ba34267821676fc604427b18d64bcf3c77611445d9e5c170b8e038"
PREFIX = "7ad32e733947bd98fa3abbd46b4d42557eee8adac0729afc6b556bac9934451d"
BASE = 76804
TEXT = 298795008
EVENT = 61424
SECONDS = 1200
BROAD = 102739.99272670897
WINDOW = "ii22"
VERSION = "ii22-serialization-v2"
DELTA = 16
CHANGES = ("training/ii.py", "runtime/supervisor.py", "model/ii.py", "model/delta.py")


COMPATIBLE = "7a353889dbfca95966cebc910aa328884bf4dd81d8de21ca6e5961dcb2aae845"


def directory():
    return artifact_home()/"runs/ii-reviews/serialization"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def fingerprint(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def revision():
    if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT):
        raise ValueError("requires clean II.2 checkout")
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()


@contextmanager
def historical_sources():
    """Expose exact pre-II.2 bytes to historical authenticators without changing the checkout."""
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        for folder in SOURCE.iterdir():
            if folder.is_dir() and folder.name != "__pycache__":
                (base/folder.name).mkdir()
                for path in folder.glob("*.py"):
                    key = str(path.relative_to(SOURCE))
                    if key in CHANGES:
                        (base/key).write_bytes(subprocess.check_output(
                            ["git","show",f"{HISTORY}:src/cahokia/{key}"],cwd=ROOT))
                    else:
                        (base/key).symlink_to(path)
        for path in SOURCE.glob("*.py"):
            (base/path.name).symlink_to(path)
        yield base


def parent_state():
    path = artifact_home()/"milestones/cahokia-ii/ii-2h"
    if sha(path/"complete.json") != PARENT:
        raise ValueError("wrong II.2 parent manifest")
    manifest = json.loads((path/"complete.json").read_bytes())
    if sha(path/"state.json") != manifest["files"]["state.json"]:
        raise ValueError("changed parent metadata")
    state = json.loads((path/"state.json").read_bytes())
    if (state["update"],state["state_digest"],state["next_source_cursor"],state["next_event_cursor"]) != (
            BASE,DIGEST,TEXT,EVENT):
        raise ValueError("changed parent state")
    return state


def stream(update):
    """Next step from the last applied global update. Preserve independent text depth order."""
    offset = update-BASE
    if type(offset) is not int or not 0 <= offset < 800:
        raise ValueError("outside II.2 window")
    cycle,slot = divmod(offset,5)
    if slot == 4:
        return True,EVENT//16+cycle,(1,2,2,3)[cycle%4]
    cursor = TEXT//4096+cycle*4+slot
    depths = [1,2,2,3]
    rng_for("depth",False,cursor//4).shuffle(depths)
    return False,cursor,depths[cursor%4]


def validate(state):
    offset = state["update"]-BASE
    if not 0 < offset <= 800 or state["mastery_updates"] != 17 or not state["mastered"]:
        raise ValueError("unexpected II.2 update")
    n, slot = divmod(offset,5)
    if (state["serialization_cycle"],state["serialization_slot"]) != (n,slot):
        raise ValueError("invalid II.2 cycle")
    if (state["next_source_cursor"] != TEXT+4096*(offset-n)
            or state["next_event_cursor"] != EVENT+16*n
            or state["targets_seen"] != state["next_source_cursor"]+state["event_targets_seen"]
            or state["event_fields_seen"] < 226901 or state["event_targets_seen"] < 193649):
        raise ValueError("invalid II.2 cursor")


def sources():
    paths = set(parent_state()["sources"]) | {"runtime/ii22.py","eval/ii_serialization.py",
             "eval/ii_readout_panel.py","eval/ii_support.py","eval/ii_places_audit.py","eval/ii_supplement.py",
             "eval/ii_transfer.py","cli.py"}
    return {k:sha(SOURCE/k) for k in sorted(paths)}


def check_sources(path,state,root):
    from cahokia.runtime.ii_transition import check_sources as legacy
    if root.resolve() != SOURCE:
        raise ValueError("wrong checkout")
    if fingerprint({k:sha(SOURCE/k) for k in CHANGES}) != COMPATIBLE:
        raise ValueError("unqualified II.2 source changes")
    if state.get("events") != VERSION:
        with historical_sources() as tree:
            legacy(path,state,tree)
        return
    validate(state)
    parent = parent_state()
    if (state["sources"] != sources() or state["curriculum_parent"]!=PARENT or state["event_origin"]!=EVENT
            or state["representation"]!=parent["representation"] or state["delta_size"]!=DELTA
            or state["candidate_sha256"]!=PREFIX or state["objective_id"]!="ii22-verified-serialization-v2"
            or state["dataset_prefix_sha256"]!=parent["dataset_prefix_sha256"]
            or state["tokenizer_sha256"]!=parent["tokenizer_sha256"] or state["source_dirty"]
            or state["refinement_window"]!=WINDOW or state["phase"]!="ii-broad"
            or state["decision"]!=sha(directory()/"decision.json")
            or state["approval"]!=sha(directory()/"operator.json")):
        raise ValueError("unrecognized II.2 revision")

def checked_review(number, mode):
    file = directory()/f"{int(number)}-{mode}.json"
    data = json.loads(file.read_bytes())
    with closing(sqlite3.connect(f"file:{artifact_home()}/campaign.sqlite3?mode=ro", uri=True)) as db:
        row = db.execute("select start_utc,finish_utc,outcome,phase from compute where id=?", (number,)).fetchone()
    if (not row or not row[1] or row[0]!=data["ledger_start_utc"] or row[2:]!=("completed","ii22-diagnostic")
            or data["ledger_row_id"]!=number or data["mode"]!=mode or data["manifest"]!=PARENT
            or data["state"]!=DIGEST or data["update"]!=BASE or data["size"]!=DELTA or not data["verified"]):
        raise ValueError("unverified review")
    return file, data


def decision(repair, baseline):
    """Only the completed repair and repaired-parent receipts can authorize this one screen."""
    f, q = checked_review(repair, "repair")
    g, old = checked_review(baseline, "parent")
    r = q["result"]
    if (r["prefix"]["sha256"] != PREFIX or len(r["rows"]) != 24 or
            sum(x["size"]==DELTA for x in r["rows"]) != 12 or
            any(not x["passed"] for x in r["rows"] if x["size"]==DELTA)
            or set(r["depths"])!={"1","2","3"} or old["commit"]!=revision()
            or len(old["result"]["numbers"])!=232 or len(old["result"]["documents"])!=72):
        raise ValueError("qualification incomplete")
    for k in ("model/ii.py","model/delta.py","eval/ii22_checks.py","eval/ii_serialization.py",
              "optim/__init__.py","training/__init__.py"):
        content = subprocess.check_output(["git","show",q["commit"]+":src/cahokia/"+k],cwd=ROOT)
        if content != (SOURCE/k).read_bytes():
            raise ValueError("unqualified implementation")
    root = artifact_home()/"milestones/cahokia-ii/ii-2h"
    return dict(run="cahokia-ii",purpose="single-serialization-screen",parent=PARENT,state=DIGEST,
                digest=json.loads((root/"complete.json").read_bytes())["files"],origin=BROAD,
                delta=DELTA,recipe=VERSION,prefix=PREFIX,events=160,text=640,seconds=SECONDS,review_seconds=600,
                outcome="II.1 and gain rejected, delta repair qualified",commit=old["commit"],
                sources=fingerprint(sources()),rules=sha(ROOT/"docs/training-plan.md"),
                prior=sha(ROOT/"docs/figures/ii-readout-76804.json"),
                inputs=old["result"]["inputs"],panel=old["result"]["panel"],
                repair=repair,repair_sha=sha(f),baseline=baseline,baseline_sha=sha(g))


def elapsed():
    spent = previous_phase_seconds("managed-ii-broad")-BROAD
    if not math.isfinite(spent) or not 0 <= spent < SECONDS-60:
        raise ValueError("II.2 clock exhausted or invalid")
    return spent


def authorize(approval, root):
    """External digest supplied on each invocation. Neither the clock nor a file alone grants admission."""
    from datetime import UTC, datetime
    folder = directory()
    raw = (folder/"operator.json").read_bytes()
    permit = json.loads(raw)
    if (not approval or hashlib.sha256(raw).hexdigest()!=approval or canonical(permit)!=raw
            or permit["purpose"]!="single-serialization-screen" or permit["seconds"]!=SECONDS
            or permit["parent"]!=PARENT or not permit["operator_evidence"]
            or datetime.now(UTC) >= datetime.fromisoformat(permit["expires"])):
        raise ValueError("invalid or expired II.2 authorization")
    raw = (folder/"decision.json").read_bytes()
    record = json.loads(raw)
    if (permit["decision"]!=hashlib.sha256(raw).hexdigest()
            or canonical(decision(record["repair"],record["baseline"])) != raw):
        raise ValueError("inconsistent II.2 decision")
    name = (root/"latest").read_text().strip()
    import re
    if not re.fullmatch(r"u[0-9]{12}-[a-f0-9]{32}",name):
        raise ValueError("invalid pointer")
    path = root/name
    state = json.loads((path/"state.json").read_bytes())
    spent = elapsed()
    if state["update"]==BASE:
        if spent or sha(path/"complete.json")!=PARENT or state!=parent_state():
            raise ValueError("cannot repeat II.2 entry")
    elif state["update"]==BASE+5:
        check_sources(path,state,SOURCE)
        with closing(sqlite3.connect(f"file:{artifact_home()}/campaign.sqlite3?mode=ro",uri=True)) as db:
            history = db.execute("SELECT id, outcome FROM compute WHERE phase='managed-ii-broad' "
                                 "AND finish_utc IS NOT NULL AND id>227 ORDER BY id").fetchall()
        if (history!=[(state["ledger_row_id"],"completed")] or state["approval"]!=approval
                or state["decision"]!=permit["decision"] or state["source_commit"]!=record["commit"]
                or state["refinement_window"]!=WINDOW):
            raise ValueError("unverified restart")
    else:
        raise ValueError("II.2 has no further training window")
    return permit["decision"], SECONDS-spent-60


def continuation(identity, newest, session):
    original = parent_state()
    check_sources(artifact_home()/"milestones/cahokia-ii/ii-2h",original,SOURCE)
    if any(original[k]!=v for k,v in identity.items() if k not in ("sources","events")):
        raise ValueError("II.2 model, execution, tokenizer or corpus changed")
    current = sources()
    if any(current[k]!=v for k,v in original["sources"].items() if k not in CHANGES):
        raise ValueError("unrelated source change")
    updated = dict(identity, sources=current, events=VERSION, event_origin=EVENT, delta_size=DELTA,
                   curriculum_parent=PARENT, candidate_sha256=PREFIX, representation=original["representation"],
                   objective_id="ii22-verified-serialization-v2", approval=session["approval"],decision=session["decision"])
    if sha(newest/"complete.json")==PARENT:
        return updated,original
    return updated,dict(updated,update=BASE+5,source_commit=revision(),refinement_window=WINDOW)


class SpeedGuard:
    """Depth and stream matched synchronized latency. Ignore compilation on each cold path."""
    def __init__(self):
        last = json.loads((ROOT/"docs/figures/ii-windows-76804.json").read_bytes())["segments"][-1]
        self.cost = {k:v["update_seconds"]/v["updates"] for k,v in last["profile"]["by_depth"].items()}
        self.seen = set()
        self.before = self.after = 0.
        self.slow = False

    def observe(self,row):
        key = row["stream"]+str(row["depth"])
        if key in self.seen:
            self.before += self.cost[key]
            self.after += row["update_seconds"]
        self.seen.add(key)
        if (row["update"]-BASE)%100 or self.before==0:
            return False
        ratio = self.after/self.before
        row["matched_latency_ratio"] = ratio
        self.before = self.after = 0.
        stop = self.slow and ratio>1.10
        self.slow = ratio>1.10
        return stop
