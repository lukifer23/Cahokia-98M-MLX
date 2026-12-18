"""Verify retained rolls, interrupted intents, application history and performance gates."""

from collections import Counter
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import os

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.snapshots import inspect
from cahokia.iii.state import verify_boundary
from scripts.binding import storage as disk
from scripts.confluence_next import recovery, elementary
from . import release, runtime, spec


def replay(x, directory):
    src = x.parent
    return recovery.replay_window(
        directory,
        src.config,
        src.run,
        src,
        x.prepared["work"],
        x.history.attempts,
        verify_boundary(src.config, src.run, src.state),
        spec.BASE,
        spec.END,
        allow_partial=x.history.partial,
    )


def preview(x):
    """Exercise the inherited signed-intent commit on temporary hardlinks before a repair."""
    p = x.intent
    src = x.parent
    if p["ledger"] not in x.history.partial:
        raise ValueError("unattributed publication intent")
    actual = disk.source_path(x.folder, p)
    state = inspect(actual, src.config, src.run, expected=p["state"])
    previous = sorted(
        f.stem for f in (x.folder / "publications").glob("*.json") if f.stem != p["generation"]
    )
    disk.confirm(p, state, x.history.attempts[p["ledger"]], previous[-1] if previous else None)
    with TemporaryDirectory(dir=x.folder, prefix=".preview-") as tmp:
        view = Path(tmp)
        for name in ("checkpoints", "periodic", "publications", "steps", "intents", "published"):
            d = x.folder / name
            if d.exists():
                if d.resolve() != d or any(k.is_symlink() for k in d.rglob("*")):
                    raise ValueError("redirected interrupted history")
                copytree(d, view / name, copy_function=os.link)
        os.link(x.folder / "lineage.json", view / "lineage.json")
        if not (view / "checkpoints" / p["generation"]).exists():
            copytree(actual, view / "serialization" / p["generation"], copy_function=os.link)
        disk.commit(view, p, src.config, src.run)
        return replay(x, view)


def validate_rows(x):
    idx = 0
    for r in x.trail.rows:
        if r["stream"] == "event":
            if fingerprint(r["exposure"]) != x.prepared["events"][idx]:
                raise ValueError("procedural labels changed")
            idx += 1
        elif r["exposure"] != {"natural": 4096}:
            raise ValueError("wrong natural count")
        if r["health"]:
            i, u = r["ledger"], r["update"] - 1
            data = check(read_json(x.folder / "periodic" / f"{i}-{u}.json"), r["health"])["review"]
            validate(data)
            verify_scope(data, x.history.attempts[i]["evaluation"]["health"])
            if data["binding"] != dict(
                ledger=i,
                update=u,
                decision=r["decision"],
                run=x.parent.run["identity"],
                chain=r["previous"],
            ):
                raise ValueError("incorrect periodic validation")
    s = x.prepared["summary"]
    state = x.trail.state
    if (
        state["update"] < spec.END
        and state["next"]["work"] != x.prepared["work"][state["update"] - spec.BASE]
    ):
        raise ValueError("next proof does not address sealed work")
    p = x.trail.progress
    if p.update == spec.END:
        counts = Counter(p.exposure)
        counts.subtract(x.parent.state["progress"]["exposure"])
        if (
            counts != Counter(s["counts"], natural=s["added_targets"])
            or p.period_exposure != x.prepared["remaining"]
            or p.cursor != spec.FINAL
            or idx != len(x.prepared["events"])
            or not p.cursor.in_band(x.parent.config, spec.TARGETS)
        ):
            raise ValueError("incomplete endpoint exposure")


def verify(x):
    x.trail = preview(x) if x.intent else replay(x, x.folder)
    validate_rows(x)
    rows = x.trail.rows
    h = x.history
    blocks = runtime.blocks(rows, x.origin["rate"]["rate"])
    saved = {}
    for path in sorted((x.folder / "publications").glob("*.json")):
        pub = check(read_json(path))
        if check(read_json(x.folder / "intents" / path.name)) != pub or (
            pub != x.intent and check(read_json(x.folder / "published" / path.name)) != pub
        ):
            raise ValueError("invalid checkpoint publication receipt")
        saved[pub["ledger"]] = pub["state"]
    latest = {r["ledger"]: r for r in rows}
    for i, p in h.attempts.items():
        if i in h.partial:
            continue
        data = release.evidence(i, p)["data"]
        last = latest.get(i)
        b = p["boundary"]
        n = (data["applied"] - spec.BASE) // runtime.BLOCK
        if (
            data["chain"] != (last["identity"] if last else b["continuity"])
            or data["applied"] != (last["update"] if last else p["start"])
            or data["checkpoint"] != saved.get(i, b["checkpoint"])
            or data["blocks"] != blocks[:n]
            or data["replayed"] != len(b["tail"])
        ):
            raise ValueError("inconsistent closure or incomplete journal")
    for name in release.POST:
        if name in h.done and release.ticket(h.done[name])["boundary"] != x.trail.describe():
            raise ValueError("different evaluated checkpoint")
    if any(elementary.too_slow(blocks[i : i + 2]) for i in range(len(blocks) - 1)):
        raise PermissionError("two consecutive slow blocks require a verified correction")
