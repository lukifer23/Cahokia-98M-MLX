"""Released-worker maintenance for III. A repair never executes a model or grants compute."""

import os
import re
import tempfile
from pathlib import Path

from cahokia.campaign import artifact_home

from .accounting import budget, entries, exclusive
from .admission import item, run_path
from .artifacts import check, read_json, sha, sign, space, sync, write_json
from .manager import history, verify_chain
from .provenance import clean_revision, validate_run
from .snapshots import FILES, GENERATION, head, inspect, pin, rotation_growth


def _pointer(directory):
    pointer = directory / "latest"
    if pointer.is_symlink() or (
        pointer.exists() and (not pointer.is_file() or pointer.stat().st_size > 128)
    ):
        raise ValueError("unsafe recovery pointer")
    if not pointer.exists():
        return None
    name = pointer.read_text().strip()
    if not GENERATION.fullmatch(name):
        raise ValueError("malformed recovery pointer requires manual inspection")
    return name


def _damage(path):
    """Only a real file-level checksum failure can permit an older roll."""
    if (
        path.is_symlink()
        or not path.is_dir()
        or {x.name for x in path.iterdir()} != set(FILES) | {"complete.json"}
    ):
        raise ValueError("unexpected contents in recovery storage")
    record = read_json(path / "complete.json")
    if record.get("format") != 1 or set(record["files"]) != set(FILES):
        raise ValueError("invalid recovery manifest")
    actual = {name: sha(path / name) for name in FILES}
    if record["files"] == actual:
        return None
    return dict(generation=path.name, manifest=sha(path / "complete.json"), observed=actual)


def recovery_plan(home, config, run):
    """Repair only a fully verified publication or an explicitly identified damaged child."""
    directory = home / "checkpoints"
    if directory.is_symlink() or (home / "quarantine").is_symlink():
        raise ValueError("redirected maintenance location")
    old = _pointer(directory)
    rolls = sorted((p for p in directory.iterdir() if GENERATION.fullmatch(p.name)), reverse=True)
    if not rolls or len({r.name[:13] for r in rolls}) != len(rolls):
        raise ValueError("missing or ambiguous rolls")
    if old and old not in {p.name for p in rolls}:
        raise ValueError("published roll no longer present")
    damaged = _damage(rolls[0])
    if damaged:
        if len(rolls) < 2:
            raise ValueError("no surviving recovery parent")
        # A signed, post-verify publication is independent of the damaged files.
        recorded = check(read_json(home / "publications" / (rolls[0].name + ".json")))
        if recorded["generation"] != rolls[0].name:
            raise ValueError("incorrect publication receipt")
        for folder in (home / "pins").glob("*"):
            if folder.is_dir() and not folder.name.startswith("."):
                if check(read_json(folder / "state.json"))["identity"] == recorded["state"]:
                    raise ValueError("damaged generation is also a milestone")
        rolls = rolls[1:]
    latest = rolls[0]
    parent = inspect(latest, config, run)
    verify_chain(home, parent, run)
    if damaged:
        if recorded["parent"] != parent["identity"]:
            raise ValueError("damaged generation is not an authenticated child")
    elif old == latest.name:
        raise ValueError("current pointer already covers the latest generation")
    if len(rolls) > 1:
        previous = inspect(rolls[1], config, run)
        if parent["parent"] != previous["identity"]:
            raise ValueError("broken rolling generation ancestry")
    elif parent["parent"] is not None and not damaged:
        raise ValueError("missing previous recovery generation")
    _, committed, attempted, count = history(home, parent, run)
    return sign(
        dict(
            action="iii-repair",
            lineage=run["identity"],
            pointer=old,
            verified=latest.name,
            checkpoint=parent["identity"],
            update=parent["update"],
            quarantine=damaged,
            uncovered_updates=count - len(committed),
            uncovered_text=attempted["natural"] - parent["progress"]["exposure"].get("natural", 0),
        )
    )


def repair(home, config, run, approved):
    decision = recovery_plan(home, config, run)
    check(decision, approved)
    directory = home / "checkpoints"
    dest = home / "quarantine"
    damaged = decision["quarantine"]
    if damaged:
        dest.mkdir(exist_ok=True)
        name = damaged["generation"]
        if (dest / name).exists():
            raise FileExistsError("prior quarantine record")
    # Publish the surviving pointer first. A newer damaged roll still blocks head()
    # if power fails before its move, so the transaction remains fail-closed.
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        tmp = Path(f.name)
        f.write((decision["verified"] + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.replace(directory / "latest")
        sync(directory)
        if damaged:
            (directory / name).rename(dest / name)
            sync(dest)
            sync(directory)
        inspect(head(directory), config, run, expected=decision["checkpoint"])
    finally:
        tmp.unlink(missing_ok=True)
    return decision


def maintain(config, action, *, name=None, approve=None):
    """Two-step approval tied to the observed files, ledger boundary and release."""
    home = run_path()
    with exclusive(home / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        run = validate_run(config, read_json(home / "lineage.json"))
        if action == "pin":
            if not name or name == "opening" or not re.fullmatch("[a-z][a-z0-9-]{0,62}", name):
                raise ValueError("expected unused public milestone label")
            if (home / "pins" / name).exists():
                raise FileExistsError("milestone already exists")
            state = inspect(head(home / "checkpoints"), config, run)
            verify_chain(home, state, run)
            growth = rotation_growth(config, home / "checkpoints", pin_head=True)
            space(growth)
            detail = dict(
                action="iii-pin",
                name=name,
                checkpoint=state["identity"],
                update=state["update"],
                growth=growth,
            )
        elif action == "repair" and name is None:
            detail = recovery_plan(home, config, run)
        else:
            raise ValueError("unexpected III maintenance request")
        proposal = sign(
            dict(
                revision=clean_revision(),
                lineage=run["identity"],
                ledger=budget(entries()),
                detail=detail,
            )
        )
        if approve is None:
            return proposal
        check(proposal, approve)
        write_json(item(home / "maintenance", approve), proposal)
        if action == "pin":
            pin(home, name, config, run, detail["checkpoint"])
        else:
            repair(home, config, run, detail["identity"])
        return dict(applied=approve, **detail)
