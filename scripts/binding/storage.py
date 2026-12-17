"""Reserve real rotation in addition to rollback, serialization and temporary room."""

import os
import tempfile
from time import monotonic

from cahokia.iii.artifacts import (
    FLOOR,
    PROJECT_BYTES,
    RESERVE,
    check,
    read_json,
    sign,
    storage,
    sync,
    write_json,
)
from cahokia.iii.limits import Limits, LimitExceeded
from cahokia.iii.snapshots import GENERATION, digests, head, inspect
from cahokia.iii.state import boundary, verify_boundary
from scripts.confluence_analysis.reserves import OVERHEAD
from scripts.retention import book, extended_storage as previous

MAXIMUM = PROJECT_BYTES + 10 * 2**30
MIB = 1 << 20


def projection(usage, growth, production, pin, serial):
    size = usage["project_allocated_bytes"]
    if (
        usage["project_cap_bytes"] != PROJECT_BYTES
        or usage["free_space_floor_bytes"] != FLOOR
        or usage["additional_peak_bytes"] != RESERVE
        or not serial
        or not production
        or any(type(n) is not int or n < 0 for n in (size, growth, production, pin, serial))
    ):
        raise ValueError("invalid measured storage or rollback")
    demand = growth + production + pin + serial + RESERVE + OVERHEAD
    extra = (max(0, size + demand - PROJECT_BYTES) + MIB - 1) // MIB * MIB
    if PROJECT_BYTES + extra > MAXIMUM or usage["available_bytes"] < FLOOR + demand:
        raise LimitExceeded("insufficient space for independent fork and simultaneous reserves")
    return dict(
        base=PROJECT_BYTES,
        reserved_ceiling=PROJECT_BYTES + extra,
        active_growth=growth,
        production=production,
        future_pin=pin,
        serialization=serial,
        evidence=OVERHEAD,
        physical_floor=FLOOR,
        temporary=RESERVE,
    )


def allocation(folder, repair=False):
    # During pointer repair count all occupied files and assume zero reclaimable rolls.
    path = folder / "unallocated" if repair else folder
    if repair and path.exists():
        raise ValueError("unexpected reserve path")
    return projection(storage(), *previous.reserves(path))


class Guard(Limits):
    def __init__(self, folder, plan, deadline):
        super().__init__(deadline)
        self.path = folder
        self.policy = plan["storage"]
        self.repair = plan["job"] == "repair"
        self.guard.power_telemetry_only = False

    def space(self):
        g, pin_prod, pin, serial = previous.reserves(
            self.path / "unallocated" if self.repair else self.path
        )
        use = storage()
        k = self.policy
        needed = g + pin_prod + pin + serial + RESERVE
        if (
            k["base"] != PROJECT_BYTES
            or k["temporary"] != RESERVE
            or k["physical_floor"] != FLOOR
            or k["serialization"] != serial
            or k["production"] != pin_prod
            or pin > k["future_pin"]
            or not PROJECT_BYTES <= k["reserved_ceiling"] <= MAXIMUM
            or use["available_bytes"] < FLOOR + needed
            or use["project_allocated_bytes"] + needed > k["reserved_ceiling"]
        ):
            raise LimitExceeded("storage projection no longer fits")
        self.last_storage = self.clock()

    def check(self, memory=0, *, margin=0):
        if self.left <= margin or memory > 11 * 2**30:
            raise LimitExceeded("allocation or time limit")
        obs, stop = self.guard.sample(memory)
        if stop:
            raise LimitExceeded(stop)
        if obs:
            self.last_reading = obs
            if not obs["on_ac"]:
                raise LimitExceeded("AC disconnected")
        if self.clock() - self.last_storage >= 60:
            self.space()
        if self.left <= margin:
            raise LimitExceeded("time reserve")
        return obs


def unfinished(folder):
    """An intent is durable only after the complete new tensor files verify."""
    files = sorted((folder / "intents").glob("*.json"))
    if not files:
        return None
    last = files[-1]
    receipt = check(read_json(last))
    name = receipt["generation"]
    if last.stem != name or not GENERATION.fullmatch(name):
        raise ValueError("invalid intent")
    done = folder / "published" / last.name
    if done.exists():
        if check(read_json(done), receipt["identity"]) != receipt:
            raise ValueError("different publication completion")
        return None
    return receipt


def source_path(folder, receipt):
    name = check(receipt)["generation"]
    if not GENERATION.fullmatch(name):
        raise ValueError("invalid generation")
    choices = [folder / "checkpoints" / name, folder / "serialization" / name]
    paths = [p for p in choices if p.is_dir() and p.resolve() == p]
    if len(paths) != 1:
        raise ValueError("missing or ambiguous serialized checkpoint")
    return paths[0]


def confirm(intent, state, plan, preceding):
    name = check(intent)["generation"]
    if (
        not GENERATION.fullmatch(name)
        or int(name[1:13]) != state["update"]
        or intent["ledger"] != state["ledger"]
        or intent["previous"] != preceding
        or state["decision"] != plan["identity"]
        or intent["state"] != state["identity"]
        or state["lineage"] != plan["run"]
        or intent["parent"] != state["parent"]
        or intent["chain"] != state["chain"]
        or not plan["boundary"]["durable"] < state["update"] <= plan["end"]
    ):
        raise ValueError("unbound checkpoint publication")


def commit(folder, intent, cfg, run):
    """Idempotent after any of the move, pointer, publication or pruning boundaries."""
    from cahokia.training.checkpoint import prune

    if unfinished(folder) != intent:
        raise ValueError("not the pending checkpoint")
    path = source_path(folder, intent)
    rolls = folder / "checkpoints"
    rolls.mkdir(exist_ok=True)
    name = intent["generation"]
    dest = rolls / name
    prior = intent["previous"]
    pointer = rolls / "latest"
    old = pointer.read_text().strip() if pointer.exists() else None
    if (
        pointer.is_symlink()
        or rolls.resolve() != rolls
        or old not in (prior, name)
        or old == name
        and path != dest
    ):
        raise ValueError("interrupted publication was superseded")
    if prior is not None:
        if not GENERATION.fullmatch(prior) or prior[:13] >= name[:13]:
            raise ValueError("not a later generation")
        inspect(rolls / prior, cfg, run, expected=intent["parent"])
    if path != dest:
        path.rename(dest)
        sync(rolls)
    if old != name:
        with tempfile.NamedTemporaryFile(
            dir=rolls, mode="w", delete=False, prefix=".pointer-"
        ) as tmp:
            tmp.write(name + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, pointer)
        sync(rolls)
    if head(rolls) != dest:
        raise ValueError("different durable head")
    inspect(dest, cfg, run, expected=intent["state"])
    book.ensure(folder / "publications" / (name + ".json"), intent)
    prune(rolls, 2, published=dest)
    book.ensure(folder / "published" / (name + ".json"), intent)


def publish(x, plan, i, stepper, p, state, probe, chain, why, limits):
    from cahokia.training.checkpoint import save_checkpoint
    from cahokia.iii.training import finite_state, validate_optimizer

    folder, cfg, run = x.folder, x.parent.config, x.parent.run
    at = monotonic()
    before = verify_boundary(cfg, run, state)
    current = head(folder / "checkpoints")
    if (
        unfinished(folder)
        or p.update <= before.update
        or p.cursor.stage != 1
        or not p.qualified
        or any(
            getattr(p, k) != getattr(before, k)
            for k in ("initial_loss", "calibration", "opening", "advances")
        )
        or not finite_state(stepper.model, stepper.opt).item()
    ):
        raise ValueError("ineligible state")
    if current is None:
        if state != x.parent.state or p.update != state["update"] + 1:
            raise ValueError("missing first cover")
    elif inspect(current, cfg, run, expected=state["identity"]) != state:
        raise ValueError("different previous generation")
    limits.space()
    saved = boundary(
        cfg,
        run,
        p,
        parent=state["identity"],
        decision=plan["identity"],
        ledger=i,
        digests=digests(stepper.model, stepper.opt),
        rates=validate_optimizer(cfg, stepper.opt, p.update),
        probe=probe,
        reason=why,
        chain=chain,
    )
    verify_boundary(cfg, run, saved)
    path = save_checkpoint(folder / "serialization", stepper.model, stepper.opt, saved)
    saved = inspect(path, cfg, run, expected=saved["identity"])
    prev = current.name if current else None
    intent = sign(
        dict(
            generation=path.name,
            previous=prev,
            parent=state["identity"],
            state=saved["identity"],
            chain=chain,
            ledger=i,
            seconds=monotonic() - at,
        )
    )
    confirm(intent, saved, plan, prev)
    write_json(folder / "intents" / (path.name + ".json"), intent)
    commit(folder, intent, cfg, run)
    limits.space()
    return saved


def validate_intent(folder, intent, parent, attempts, work, partial):
    """Inspect an interrupted publication before moving the live pointer."""
    from pathlib import Path
    from shutil import copytree
    from scripts.confluence_next import recovery
    from .material import START, END

    state = inspect(
        source_path(folder, intent), parent.config, parent.run, expected=intent["state"]
    )
    prev = sorted(
        f.stem for f in (folder / "publications").glob("*.json") if f.stem != intent["generation"]
    )
    confirm(intent, state, attempts[intent["ledger"]], prev[-1] if prev else None)
    # Exercise the same pointer, pruning and journal checks on links. Originals remain unchanged.
    with tempfile.TemporaryDirectory(dir=folder, prefix=".inspect-") as tmp:
        view = Path(tmp)
        for name in ("checkpoints", "periodic", "publications", "steps", "intents", "published"):
            root = folder / name
            if root.exists():
                if root.resolve() != root or any(p.is_symlink() for p in root.rglob("*")):
                    raise ValueError("redirected interrupted history")
                copytree(root, view / name, copy_function=os.link)
        os.link(folder / "lineage.json", view / "lineage.json")
        if not (view / "checkpoints" / intent["generation"]).exists():
            copytree(
                source_path(folder, intent),
                view / "serialization" / intent["generation"],
                copy_function=os.link,
            )
        commit(view, intent, parent.config, parent.run)
        return recovery.replay_window(
            view,
            parent.config,
            parent.run,
            parent,
            work,
            attempts,
            verify_boundary(parent.config, parent.run, parent.state),
            START,
            END,
            allow_partial=partial,
        )


def exercise(control, workspace):
    """Rehearse a torn pointer on the real retained pair, never on its original paths."""
    from pathlib import Path
    from shutil import copytree
    from scripts.retention import extension

    cfg = control.parent.config
    run = control.parent.run
    rolls = control.folder / "checkpoints"
    old, new = sorted(d for d in rolls.iterdir() if GENERATION.fullmatch(d.name))
    if head(rolls) != new or inspect(new, cfg, run) != control.trail.state:
        raise ValueError("control rolls changed")
    saved = control.trail.state
    pub = check(read_json(control.folder / "publications" / (new.name + ".json")))
    intent = sign(dict({k: v for k, v in pub.items() if k != "identity"}, previous=old.name))
    plan = extension.ticket(saved["ledger"])
    confirm(intent, saved, plan, old.name)
    with tempfile.TemporaryDirectory(dir=workspace, prefix=".rotation-test-") as tmp:
        view = Path(tmp)
        copytree(old, view / "checkpoints" / old.name, copy_function=os.link)
        copytree(new, view / "serialization" / new.name, copy_function=os.link)
        (view / "checkpoints" / "latest").write_text(old.name + "\n")
        write_json(view / "intents" / (new.name + ".json"), intent)
        src = source_path(view, intent)
        src.rename(view / "checkpoints" / new.name)
        try:
            head(view / "checkpoints")
        except ValueError:
            pass
        else:
            raise ValueError("accepted ambiguous recovery head")
        commit(view, intent, cfg, run)
        if (
            unfinished(view)
            or inspect(head(view / "checkpoints"), cfg, run) != saved
            or head(rolls) != new
            or inspect(new, cfg, run) != saved
        ):
            raise ValueError("recovery damaged original")
    return dict(previous=saved["parent"], current=saved["identity"], publication=pub["identity"])
