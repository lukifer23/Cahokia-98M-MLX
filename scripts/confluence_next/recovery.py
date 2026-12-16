"""Authenticate the applied journal and the physical rolls before every continuation."""

from dataclasses import dataclass, replace
import math

from cahokia.iii.artifacts import check, read_json, sha
from cahokia.iii.config import Config
from cahokia.iii.manager import receipts
from cahokia.iii.snapshots import head, inspect, GENERATION
from cahokia.iii.state import verify_boundary
from scripts.confluence.spec import BASE, END
from scripts.iii_pair.worker import verify_rolls


@dataclass(frozen=True)
class Trail:
    state: dict
    progress: object
    rows: tuple
    partial: tuple
    base: int = BASE

    @property
    def pending(self):
        return self.rows[self.state["update"] - self.base :]

    def describe(self):
        return dict(
            checkpoint=self.state["identity"],
            tensors=self.state["tensors"],
            next=self.state["next"],
            durable=self.state["update"],
            applied=self.progress.update,
            continuity=self.rows[-1]["identity"] if self.rows else self.state["chain"],
            tail=[r["identity"] for r in self.pending],
            incomplete=list(self.partial),
        )


def advance(cfg, total, work, progress, row, *, base=BASE):
    """Apply every work id once, including the partial period and time to the next health review."""
    i = progress.update - base
    duration = row["active_seconds"]
    due = progress.validation_seconds >= cfg.training.validation_seconds
    if (
        not 0 <= i < len(work)
        or work[i] != row["work"]
        or not math.isfinite(duration)
        or duration <= 0
        or not math.isfinite(row["synchronized_seconds"])
        or row["synchronized_seconds"] <= 0
        or duration < row["synchronized_seconds"]
        or not math.isfinite(row["loss"])
        or not math.isfinite(row["gradient_norm"])
        or row["gradient_norm"] <= 0
        or bool(row["health"]) != due
        or row["clip_multiplier"]
        != min(1.0, cfg.training.clip_norm / row["gradient_norm"])
    ):
        raise ValueError("inconsistent sealed application")
    if due:
        progress = replace(progress, validation_seconds=0.0)
    progress = progress.applied(cfg, total, row)
    return replace(progress, validation_seconds=progress.validation_seconds + duration)


def verify_rebuilt(old, new):
    """The performance trace is historical. Recomputed scientific quantities must match exactly."""
    for key in (
        "update",
        "work",
        "stream",
        "depth",
        "exposure",
        "loss",
        "losses",
        "gradient_norm",
        "gradient_groups",
        "clip_multiplier",
        "lr_fraction",
    ):
        if new[key] != old[key]:
            raise ArithmeticError("interrupted replay mismatch in " + key)


def physical(folder, cfg, run, source, *, base=BASE, end=END):
    root = folder / "checkpoints"
    if folder.resolve() != folder or any(
        (folder / d).is_symlink()
        for d in ("pins", "steps", "periodic", "publications", "lineage.json")
    ):
        raise ValueError("redirected recovery evidence")
    if (folder / "lineage.json").exists():
        check(read_json(folder / "lineage.json"), run["identity"])
    path = head(root)
    if path is None:
        if (folder / "pins" / "endpoint").exists() or any(
            (folder / "publications").glob("*.json")
        ):
            raise ValueError("lost every recovery generation")
        return source.state
    check(read_json(folder / "lineage.json"), run["identity"])
    state = inspect(path, cfg, run)
    if state["update"] == base + 1:
        if (
            state["parent"] != source.state["identity"]
            or len([p for p in root.iterdir() if GENERATION.fullmatch(p.name)]) != 1
        ):
            raise ValueError("unexpected fork")
    else:
        verify_rolls(folder, cfg, run, state)
    pin = folder / "pins" / "endpoint"
    if pin.exists() and (
        state["update"] != end
        or inspect(pin, cfg, run, expected=state["identity"]) != state
    ):
        raise ValueError("different frozen milestone")
    return state


def publications(folder, recorded, source, state, attempts, *, base=BASE):
    """Retain the identity, chain and predecessor of every rotated generation."""
    parent = source.state["identity"]
    last = base
    last_ticket = 0
    publications = []
    for path in sorted((folder / "publications").glob("*.json")):
        pub = check(read_json(path))
        name = pub["generation"]
        if not GENERATION.fullmatch(name) or path.stem != name:
            raise ValueError("bad generation name")
        update = int(name[1:13])
        if (
            not last < update <= state["update"]
            or pub["parent"] != parent
            or pub["chain"] != recorded[update - base - 1]["identity"]
            or pub["ledger"] not in attempts
            or pub["ledger"] < last_ticket
        ):
            raise ValueError("unlinked publication")
        ticket = attempts[pub["ledger"]]
        if not ticket["boundary"]["durable"] < update <= ticket["end"]:
            raise ValueError("publication outside approved work")
        path0 = folder / "checkpoints" / name
        if path0.exists():
            saved = check(read_json(path0 / "state.json"), pub["state"])
            if (
                saved["update"] != update
                or saved["chain"] != pub["chain"]
                or saved["parent"] != parent
                or saved["ledger"] != pub["ledger"]
                or saved["decision"] != ticket["identity"]
            ):
                raise ValueError("unbound retained roll")
        last_ticket = pub["ledger"]
        publications.append((last_ticket, update, pub["state"]))
        last = update
        parent = pub["state"]
    for i, plan in attempts.items():
        prior = [v for v in publications if v[0] < i]
        _, n, key = prior[-1] if prior else (0, base, source.state["identity"])
        b = plan["boundary"]
        if b["durable"] != n or b["checkpoint"] != key:
            raise ValueError("attempt did not start at the preceding publication")
    if parent != state["identity"] or last != state["update"]:
        raise ValueError("incomplete publication ancestry")


def replay(folder, cfg, run, source, work, attempts, *, allow_partial=frozenset()):
    """Historical interrupted rows keep their original digest and are never appended twice."""
    initial = verify_boundary(Config.load(), source.run, source.state)
    return replay_window(
        folder,
        cfg,
        run,
        source,
        work,
        attempts,
        initial,
        BASE,
        END,
        allow_partial=allow_partial,
    )


def replay_window(
    folder,
    cfg,
    run,
    source,
    work,
    attempts,
    initial,
    base,
    end,
    *,
    allow_partial=frozenset(),
):
    """Include the authenticated external checkpoint exactly once in the ancestry."""
    if source.state["update"] != base or end <= base:
        raise ValueError("wrong origin or application count")
    state = physical(folder, cfg, run, source, base=base, end=end)
    progress = initial.validate(cfg, run["targets"], base)
    chain = source.state["chain"]
    if (
        len(work) != end - base
        or progress.update != base
        or not base <= state["update"] <= end
    ):
        raise ValueError("changed matched boundaries")
    paths = {int(f.stem): f for f in (folder / "steps").glob("*.jsonl")}
    if (
        any(f.name != f"{i}.jsonl" for i, f in paths.items())
        or len(paths) != len(list((folder / "steps").glob("*.jsonl")))
        or not set(paths) <= set(attempts)
    ):
        raise ValueError("orphan step journal")
    recorded = []
    partial = []
    for i, plan in sorted(attempts.items()):
        check(plan)
        before = plan["boundary"]
        if (
            plan["run"] != run["identity"]
            or not base <= plan["start"] <= plan["end"] <= end
            or plan["start"] != progress.update
            or before["applied"] != plan["start"]
            or before["continuity"] != chain
            or not base <= before["durable"] <= progress.update
            or before["tail"]
            != [r["identity"] for r in recorded[before["durable"] - base :]]
            or before["incomplete"] != partial
        ):
            raise ValueError("unbound attempt start")
        if i not in paths:
            if i not in allow_partial and plan["start"] < plan["end"]:
                raise ValueError("missing applied journal")
            continue
        path = paths[i]
        if path.is_symlink():
            raise ValueError("redirected step journal")
        with path.open("rb") as handle:
            if path.stat().st_size:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    if i not in allow_partial:
                        raise ValueError("truncated completed journal")
                    partial.append([i, sha(path)])
        for r in receipts(path, incomplete=i in allow_partial):
            if (
                r["decision"] != plan["identity"]
                or r["ledger"] != i
                or r["previous"] != chain
                or r["update"] > plan["end"]
            ):
                raise ValueError("broken approval chain")
            if r["health"]:
                health = check(
                    read_json(folder / "periodic" / f"{i}-{progress.update}.json"),
                    r["health"],
                )
                if (
                    health["chain"] != chain
                    or health["ledger"] != i
                    or health["update"] != progress.update
                    or health["decision"] != plan["identity"]
                ):
                    raise ValueError("unmatched periodic evaluation")
            progress = advance(cfg, run["targets"], work, progress, r, base=base)
            recorded.append(r)
            chain = r["identity"]
            if progress.update == state["update"] and (
                chain != state["chain"] or verify_boundary(cfg, run, state) != progress
            ):
                raise ValueError("durable cursor disagrees with applications")
    if progress.update < state["update"]:
        raise ValueError("durable generation ahead of journal")
    publications(folder, recorded, source, state, attempts, base=base)
    trail = Trail(state, progress, tuple(recorded), tuple(partial), base)
    if any(r["ledger"] not in allow_partial for r in trail.pending):
        raise ValueError("uncovered completed attempt")
    return trail
