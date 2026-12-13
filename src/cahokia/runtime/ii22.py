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
    n = offset//5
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
            or state["tokenizer_sha256"]!=parent["tokenizer_sha256"] or state["source_dirty"]):
        raise ValueError("unrecognized II.2 revision")
