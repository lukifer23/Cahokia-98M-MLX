"""III.3 coverage and recovery over the same journal and publication protocol as III.2."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import os

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.snapshots import inspect
from cahokia.iii.state import verify_boundary
from scripts.binding import storage
from scripts.confluence_next import recovery, elementary
from scripts.deliberation import history as previous, runtime, spec
from . import policy, release, teacher


def replay(x, folder):
    s = x.parent
    initial = teacher.Progress(**vars(verify_boundary(s.config, s.run, s.state)))
    return recovery.replay_window(
        folder,
        s.config,
        s.run,
        s,
        x.prepared["work"],
        x.history.attempts,
        initial,
        spec.BASE,
        spec.END,
        allow_partial=x.history.partial,
    )


def preview(x):
    """Validate an interrupted publication and replay the bounded teacher on temporary links."""
    intent = x.intent
    s = x.parent
    if intent["ledger"] not in x.history.partial:
        raise ValueError("unattributed intent")
    path = storage.source_path(x.folder, intent)
    state = inspect(path, s.config, s.run, expected=intent["state"])
    prior = sorted(
        p.stem for p in (x.folder / "publications").glob("*.json") if p.stem != intent["generation"]
    )
    storage.confirm(
        intent, state, x.history.attempts[intent["ledger"]], prior[-1] if prior else None
    )
    with TemporaryDirectory(dir=x.folder, prefix=".preview-") as tmp:
        view = Path(tmp)
        for name in ("checkpoints", "periodic", "publications", "steps", "intents", "published"):
            d = x.folder / name
            if d.exists():
                if d.resolve() != d or any(p.is_symlink() for p in d.rglob("*")):
                    raise ValueError("redirected history")
                copytree(d, view / name, copy_function=os.link)
        os.link(x.folder / "lineage.json", view / "lineage.json")
        if not (view / "checkpoints" / intent["generation"]).exists():
            copytree(path, view / "serialization" / intent["generation"], copy_function=os.link)
        storage.commit(view, intent, s.config, s.run)
        return replay(x, view)


def verify(x):
    x.trail = preview(x) if x.intent else replay(x, x.folder)
    previous.validate_rows(x)
    rows = x.trail.rows
    blocks = runtime.blocks(rows, x.origin["rate"]["rate"])
    published = {}
    for path in sorted((x.folder / "publications").glob("*.json")):
        pub = check(read_json(path))
        if (
            check(read_json(x.folder / "intents" / path.name)) != pub
            or pub != x.intent
            and check(read_json(x.folder / "published" / path.name)) != pub
        ):
            raise ValueError("inconsistent publication")
        published[pub["ledger"]] = pub["state"]
    last = {r["ledger"]: r for r in rows}
    for i, p in x.history.attempts.items():
        if i in x.history.partial:
            continue
        d = release.evidence(i, p)["data"]
        b = p["boundary"]
        n = (d["applied"] - spec.BASE) // runtime.BLOCK
        if (
            d["chain"] != (last[i]["identity"] if i in last else b["continuity"])
            or d["applied"] != (last[i]["update"] if i in last else p["start"])
            or d["checkpoint"] != published.get(i, b["checkpoint"])
            or d["blocks"] != blocks[:n]
            or d["replayed"] != len(b["tail"])
        ):
            raise ValueError("attempt closure does not cover its journal")
    for name in policy.POST:
        if (
            name in x.history.done
            and release.ticket(x.history.done[name])["boundary"] != x.trail.describe()
        ):
            raise ValueError("evaluation checkpoint changed")
    if any(elementary.too_slow(blocks[i : i + 2]) for i in range(len(blocks) - 1)):
        raise PermissionError("two slow blocks require investigation and verified correction")
