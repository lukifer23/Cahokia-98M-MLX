"""Explicit, one-time day-one transition. No changes to checkpoint files or format."""

import hashlib
import json

from cahokia.data.events import SCHEMA
from cahokia.data.ii_mix import START, VERSION

UPDATE = 64_622
MANIFEST = "8de7dd122c288cdf2d996e501fbcf522462c59d3d71c09e6129236f84f5e5ea6"
DIGEST = "f88af33fb8811229a5ef5681df9288f71e947f2e328256ae87b94aa74aa87658"
OLD_TRAINER = "d59e96434955745a4dd2e7fe65aec77130c47b7ba1a71d5d114c34765c6ab4f9"
TRAINER = "training/ii.py"
DELTA = "model/delta.py"
LEGACY = {TRAINER: OLD_TRAINER, DELTA: "a15257096da249dabfe6a773f550b425f2995f8438d15539483b9feb02583093"}
POLICY = "runtime/ii_transition.py"
APPROVED = {
    DELTA: "6eee8008e9ae98c7a3efc1d08cc2c0d0316c54be4ce4dd796f0bfbbdc478e97d",
    TRAINER: "7a43bf876ae8b3b1e4fef7d514db140fcfdfb663d1e2096a049cc7f3cd8b7996",
    "data/ii_mix.py": "0666f634d6d23b85c7804901bb6cc4d9910a7aa0de0edb10c3cb4ca6f8fcbff0",
    "data/procedural.py": "968f40223c0fe203b706075b9e9451c8eb487033dd189e969a47b463470d0c31",
    "compute/integers.py": "931fad700e287f8f15fcdbd1eb8313d8b94440e9e1a18100e4b46125e5821d68",
}
HISTORICAL = {
    532: "3e257bdc09fe517cbda56316299c23eddd4def96e2d61678eab40094924c4a1b",
    64_461: "2f23c6d98c98f69aaee859bf9e0b2b361add080f4293023726601b0610be5925",
    UPDATE: MANIFEST,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def successor(identity, root):
    sources = identity["sources"]
    if (identity["events"] != SCHEMA or any(sources.get(k) != v for k, v in LEGACY.items())
            or (set(APPROVED) | {POLICY}) & sources.keys() != LEGACY.keys()
            or any(sha(root / k) != v for k, v in APPROVED.items())):
        raise ValueError("unapproved procedural transition")
    return dict(identity, events=VERSION, curriculum_parent=MANIFEST,
                sources={**sources, **APPROVED, POLICY: sha(root / POLICY)})


def continuation(identity, newest, root):
    """Return future identity and strict restore expectation for the managed worker."""
    update = int(newest.name[1:13])
    if update < UPDATE:
        return identity, identity  # No compatibility exception for earlier saves.
    if any(identity["sources"].get(k) != APPROVED[k] for k in LEGACY):
        raise ValueError("unrecognized trainer")
    old = dict(identity, sources={**identity["sources"], **LEGACY})
    new = successor(old, root)
    if update > UPDATE:
        return new, new
    # The existing loader also verifies every file, config, schema and tensor.
    if sha(newest / "complete.json") != MANIFEST:
        raise ValueError("unrecognized curriculum boundary")
    # Do not combine a curriculum intervention and a corpus append.
    saved = json.loads((newest / "state.json").read_bytes())
    if saved["dataset_prefix_sha256"] != old["dataset_prefix_sha256"]:
        raise ValueError("registration changed at curriculum boundary")
    return new, dict(old, update=UPDATE, state_digest=DIGEST, next_source_cursor=251_392_000,
                     next_event_cursor=START, mastery_updates=17, mastered=True)


def check_sources(path, state, root):
    """For inspectors only, after manifest verification. Preserve both historical pins."""
    bound = state["sources"]
    actual = {k: sha(root / k) for k in bound}
    if (state["update"] in HISTORICAL and state["events"] == SCHEMA
            and sha(path / "complete.json") == HISTORICAL[state["update"]]
            and all(actual.get(k) == APPROVED[k] for k in LEGACY)):
        actual.update(LEGACY)
    if not bound or actual != bound:
        raise ValueError("checkpoint-bound source changed")
