"""Read the bounded historical ledger. Link immutable tensors under new metadata."""

from dataclasses import dataclass, replace
import os
from pathlib import Path

from cahokia.iii.artifacts import check, publication, root, sha, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.provenance import validate_run
from cahokia.iii.snapshots import FILES, inspect
from cahokia.iii.state import boundary, verify_boundary
from scripts.binding import custody as binding, storage
from scripts.confluence_next import recovery
from scripts.deliberation import custody as previous, release as closed, runtime, spec
from scripts.retention import book
from scripts.retention.custody import wire
from . import policy as p

ROOT = Path(__file__).resolve().parents[2]


def folder():
    return root("runs", p.VERSION)


def frozen(rows):
    """Authenticate the full 465 prefix, including the migration and both old generations."""
    prefix = p.history(rows)
    w = check(closed.read_window(pinned=False), p.PREVIOUS)
    if w["revision"] != p.REVISION or w["tail"] != previous.TAIL:
        raise ValueError("different historical executable")
    x = closed.context(prefix, w)
    final = check(closed.evidence(p.TAIL), p.VERIFIED)["data"]
    source, end = x.parent, x.trail.state
    state = source.state
    progress = verify_boundary(source.config, source.run, state)
    reference = runtime.reference(x.historical)
    if (
        not final["complete"]
        or final["eligible"]
        or x.history.done.get("verify") != p.TAIL
        or x.intent
        or x.trail.pending
        or x.trail.partial
        or end["identity"] != p.COMPARATOR
        or final["checkpoint"] != p.COMPARATOR
        or end["chain"] != final["chain"]
        or end["update"] != spec.END
        or state["parent"] != spec.TRANSITION
        or state["identity"] != p.ORIGIN
        or state["lineage"] != p.LINEAGE
        or source.run["identity"] != p.LINEAGE
        or state["tensors"] != dict(model=p.MODEL, optimizer=p.OPTIMIZER)
        or state["next"]["schedule"] != ["text", 18823, 1]
        or state["next"]["loss"] != 3.5240988731384277
        or state["ledger"] != x.history.done["migrate"]
        or progress.cursor != spec.START
        or progress.update != spec.BASE
        or progress.exposure["natural"] != 183099392
        or reference != x.origin["rate"]
        or reference["warm"] != 20
        or source.config != spec.config()
        or len(source.config.model.inventory()) != 136
        or len(source.config.model.optimizer_inventory()) != 194
        or source.config.model.summary()["parameters"] != 82051792
        or final["manifest"] != fingerprint(x.prepared)
        or final["order"] != fingerprint([r["work"] for r in x.trail.rows])
    ):
        raise ValueError("unverified migrated origin, journal or assessment")
    previous.check_pin(source, source.directory / "checkpoints")
    previous.check_pin(replace(source, directory=x.folder, state=end), x.folder / "checkpoints")
    return x


@dataclass
class Context:
    folder: Path
    frozen: object
    parent: object
    trail: recovery.Trail
    history: book.History
    intent: dict | None
    prepared: dict | None = None

    @property
    def incoming(self):
        return self.frozen.parent

    @property
    def historical(self):
        return self.frozen.historical

    @property
    def matched(self):
        return self.frozen.matched

    @property
    def control(self):
        return self.frozen.control

    @property
    def comparator(self):
        return replace(self.incoming, state=self.frozen.trail.state, directory=self.frozen.folder)

    @property
    def origin(self):
        s = self.incoming.state
        return dict(
            checkpoint=s["identity"],
            run=s["lineage"],
            tensors=s["tensors"],
            next=s["next"],
            chain=s["chain"],
            rates=s["rates"],
            cursor=vars(spec.START),
            progress=fingerprint(s["progress"]),
            previous=spec.TRANSITION,
            rate=self.frozen.origin["rate"],
            comparator=p.COMPARATOR,
            ledger=p.TAIL,
        )


def initial(rows):
    prior = frozen(rows)
    s = prior.parent
    start = verify_boundary(s.config, s.run, s.state)
    return Context(
        folder(),
        prior,
        s,
        recovery.Trail(s.state, start, (), (), spec.BASE),
        book.History({}, {}, {}, set()),
        storage.unfinished(folder()),
    )


def linked(x, plan, ledger, *, create=False):
    """No transfer or initialization. The two origin files remain the same physical inodes."""
    src = x.incoming
    cfg, original, old = src.config, src.run, src.state
    check(plan)
    if (
        plan["job"] != "fork"
        or plan["run"] != p.LINEAGE
        or plan["origin"] != p.ORIGIN
        or plan["budget"]["tail"] + 1 != ledger
        or old["identity"] != p.ORIGIN
        or plan["material"] != fingerprint(x.prepared)
        or x.prepared["work"][0] != old["next"]["work"]
    ):
        raise ValueError("fork requires the sealed material and exact incoming state")
    lineage = {k: v for k, v in original.items() if k not in ("identity", "experiment")}
    lineage["experiment"] = dict(
        version=p.VERSION,
        source=plan["revision"],
        window=plan["window"],
        decision=plan["identity"],
        lineage=p.LINEAGE,
        parent=p.ORIGIN,
        tensors=old["tensors"],
        architecture=spec.architecture(),
        control=binding.CONTROL,
        qualified=binding.PARENT,
        comparator=p.COMPARATOR,
        material=plan["material"],
        panel=plan["research"],
        fresh=plan["fresh"],
    )
    run = validate_run(cfg, sign(wire(lineage)))
    progress = verify_boundary(cfg, original, old)
    state = wire(
        boundary(
            cfg,
            run,
            progress,
            parent=p.ORIGIN,
            decision=plan["identity"],
            ledger=ledger,
            digests=old["tensors"],
            rates=old["rates"],
            probe=old["next"],
            reason="compositional-fork",
            chain=old["chain"],
        )
    )
    dest = replace(src, run=run, state=state, directory=x.folder / "origin" / str(ledger))
    pin = dest.pin
    if pin.resolve() != pin or verify_boundary(cfg, run, state) != progress:
        raise ValueError("unsafe or inexact fork")
    if create:
        if inspect(src.pin, cfg, original, expected=p.ORIGIN) != old:
            raise ValueError("source pin changed")
        with publication(pin) as tmp:
            for name in FILES[:2]:
                os.link(src.pin / name, tmp / name)
            write_json(tmp / "state.json", state)
            write_json(
                tmp / "complete.json", dict(format=1, files={k: sha(tmp / k) for k in FILES})
            )
            inspect(tmp, cfg, run, expected=state["identity"])
    if (
        inspect(pin, cfg, run, expected=state["identity"]) != state
        or any(not (pin / k).samefile(src.pin / k) for k in FILES[:2])
        or any((pin / k).samefile(src.pin / k) for k in ("state.json", "complete.json"))
        or any(state[k] != old[k] for k in ("tensors", "next", "progress", "rates", "chain"))
    ):
        raise ValueError("fork changed clocks, work, tensors or custody")
    return dest
