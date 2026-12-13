"""Authenticate the one-time controlled refinement and strict post-migration restores."""

import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing

from cahokia.campaign import artifact_home
from cahokia.compute.decimal import VERSION as REPRESENTATION
from cahokia.data.ii_places import START, VERSION
from cahokia.runtime import ii_migration as migration
from cahokia.runtime import ii_transition as mixed

EXTRA = ("compute/decimal.py", "data/ii_places.py", "runtime/ii_migration.py", "runtime/ii_refinement.py",
         "runtime/ii_window.py", "runtime/supervisor.py", "training/checkpoint.py", "data/stream.py",
         "runtime/resources.py", "campaign.py")
IDENTITY = dict(events=VERSION, curriculum_parent=migration.MANIFEST, representation=REPRESENTATION,
                event_origin=START, objective_id=migration.OBJECTIVE)


def refine(previous, root):
    if (previous["events"] != mixed.VERSION or previous["curriculum_parent"] != mixed.MANIFEST
            or previous["sources"][mixed.POLICY] != mixed.ORIGINAL_POLICY
            or any(previous["sources"].get(k) != v for k, v in mixed.APPROVED.items())):
        raise ValueError("unexpected curriculum parent")
    sources = {k: mixed.sha(root/k) for k in (*previous["sources"], *EXTRA)}
    if (sources[mixed.TRAINER] != mixed.REFINED_TRAINER or
            any(sources[k] != v for k, v in previous["sources"].items() if k not in (mixed.TRAINER, mixed.POLICY))):
        raise ValueError("unexpected source change")
    return {**previous, **IDENTITY, "sources": sources}


def admission(identity, newest, root):
    """Reconstruct the expected historical identity from the actual plan, without trusting disk metadata."""
    update = int(newest.name[1:13])
    if update < migration.UPDATE:
        raise ValueError("refusing an earlier boundary")
    old, _ = mixed.continuation(identity, newest, root)
    new = refine(old, root)
    if update > migration.UPDATE:
        return new, new, False
    saved = json.loads((newest/"state.json").read_bytes())
    migration.authenticate(saved, mixed.sha(newest/"complete.json"))
    if any(saved.get(k) != v for k, v in old.items()):
        raise ValueError("changed parent recipe, corpus, tokenizer or source")
    return new, dict(old, state_digest=migration.DIGEST, update=migration.UPDATE,
                     next_event_cursor=START, next_source_cursor=278_163_456), True


def fingerprint(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def record_path(sources):
    return artifact_home()/"runs"/"ii-reviews"/("qualification-"+fingerprint(sources)+".json")


def check_qualification(identity, receipt):
    path = record_path(identity["sources"])
    record = json.loads(path.read_bytes())
    with closing(sqlite3.connect(f"{(artifact_home()/'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
        entry = ledger.execute("SELECT start_utc,finish_utc,outcome FROM compute WHERE id=? AND "
                               "phase='ii-refinement-qualification'", (record["ledger_row_id"],)).fetchone()
    if (not entry or entry[0] != record["ledger_start_utc"] or not entry[1] or entry[2] != "completed"
            or record["commit"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            or record["migration"] != receipt or record["source_sha256"] != fingerprint(identity["sources"])
            or sorted(record["depths"]) != ["1", "2", "3"]):
        raise ValueError("unqualified II.1 migration")
