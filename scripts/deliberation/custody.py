"""Immutable transition, source pin and separately identified successor lineage."""

from dataclasses import dataclass, replace
from pathlib import Path

from cahokia.iii.accounting import budget
from cahokia.iii.artifacts import root, sha, check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.provenance import validate_run
from cahokia.iii.snapshots import FILES, head, inspect
from cahokia.iii.state import verify_boundary
from scripts.binding import custody as binding, release as former, storage as disk
from scripts.confluence_next import recovery
from scripts.retention import book
from scripts.retention.custody import wire
from . import spec, runtime

TAIL = 453
RECEIPT = "d3f38e95aee7ae6c7f2d84de24d3f190ec0eba43c36af10b81966d23a23b29d6"
MATERIAL = "bc7ea41485cf2c40967504c4c6820e23ca8b136a4d204c9c80da388891d6cc7f"
ROOT = Path(__file__).resolve().parents[2]


def folder():
    return root("runs", spec.VERSION)


def source_hashes():
    files = [
        *Path(__file__).parent.glob("*.py"),
        *(
            ROOT / "scripts" / f"iii_{s}.py"
            for s in ("program_audit", "binding_coverage", "binding_report")
        ),
        *(
            ROOT / "docs/iii" / f"{s}.md"
            for s in ("GENERALIZATION", "PROGRAM_AUDIT", "DELIBERATION_PROTOCOL")
        ),
    ]
    return dict(
        inherited=fingerprint(binding.sources()),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
    )


def receipt():
    return check(
        sign(
            dict(
                assignment="Cahokia III.2 — Deliberation",
                charged_limit=spec.ACTIVE,
                deadline=spec.DEADLINE,
                previous=spec.BINDING,
                prior_end=spec.PLANNED_CUT,
                prior_ledger=TAIL,
                received=spec.RECEIVED,
                requested_natural=spec.FINAL.text_steps * 4096,
            )
        ),
        RECEIPT,
    )


def previous(rows):
    prefix = [r for r in rows if r["id"] <= TAIL]
    if not prefix or prefix[-1]["id"] != TAIL or prefix[-1]["outcome"] != "completed":
        raise PermissionError("unclosed Binding boundary")
    w = former.read_window(pinned=False)
    if w["identity"] != spec.BINDING or w["revision"] != spec.REVISION:
        raise ValueError("changed Binding registration")
    x = former.context(prefix, w)
    state = x.trail.state
    p = x.trail.progress
    closure = former.evidence(TAIL)
    if (
        x.intent
        or x.trail.pending
        or x.trail.partial
        or state["ledger"] != TAIL
        or state["identity"] != spec.TRANSITION
        or budget(prefix)["digest"] != spec.PREFIX
        or closure["data"]["reason"] != "operator-pause"
        or x.parent.run["identity"] != spec.LINEAGE
        or fingerprint(x.prepared["summary"]) != MATERIAL
        or state["identity"] != closure["data"]["checkpoint"]
        or closure["data"]["chain"] != state["chain"]
        or verify_boundary(x.parent.config, x.parent.run, state) != p
        or p.update != spec.BASE
        or p.cursor != spec.START
        or spec.horizon(p.cursor, p.opening, x.parent.run["targets"]) != (spec.END, spec.FINAL)
    ):
        raise ValueError("unverified source checkpoint or scheduled transition")
    return x, dict(
        prefix=budget(prefix)["digest"],
        ledger=TAIL,
        receipt=closure["identity"],
        binding=w["identity"],
        disposition="operator-transition",
        planned_stop=spec.PLANNED_CUT,
        update=spec.BASE,
        revision=w["revision"],
        material=MATERIAL,
        run=state["lineage"],
        checkpoint=state["identity"],
        tensors=state["tensors"],
        proof=state["next"],
        rates=state["rates"],
        chain=state["chain"],
        cursor=vars(p.cursor),
        progress=fingerprint(state["progress"]),
        rate=runtime.reference(x),
    )


def check_pin(source, directory, create=False):
    """Only the current verified checkpoint may be linked. Never republish a historical head."""
    from cahokia.training.milestones import pin_checkpoint

    pin = source.pin
    expected = source.state["identity"]
    old = head(directory)
    if (
        old is None
        or inspect(old, source.config, source.run, expected=expected) != source.state
        or pin.resolve() != pin
    ):
        raise ValueError("unmatched pin source")
    if create and not pin.exists():
        pin_checkpoint(directory, pin.parent, pin.name)
    if inspect(pin, source.config, source.run, expected=expected) != source.state or any(
        not (pin / f).samefile(old / f) for f in FILES[:2]
    ):
        raise ValueError("pin does not preserve immutable tensors")


@dataclass
class Context:
    folder: Path
    historical: object
    origin: dict
    parent: object
    trail: recovery.Trail
    history: book.History
    intent: dict | None
    prepared: dict | None = None

    @property
    def matched(self):
        return self.historical.matched

    @property
    def control(self):
        return self.historical.control

    @property
    def incoming(self):
        return replace(
            self.historical.parent,
            directory=self.folder / "source",
            state=self.historical.trail.state,
        )


def initial(rows):
    old, opening = previous(rows)
    d = folder()
    parent = replace(old.parent, directory=d / "source", state=old.trail.state)
    return Context(
        d,
        old,
        opening,
        parent,
        recovery.Trail(parent.state, old.trail.progress, (), (), spec.BASE),
        book.History({}, {}, {}, set()),
        disk.unfinished(d),
    )


def lineage(x, plan):
    source = x.incoming
    cfg = spec.config()
    fields = dict(source.run)
    fields.pop("identity")
    fields.update(
        config=cfg.identity,
        experiment=dict(
            version=spec.VERSION,
            source=plan["revision"],
            window=plan["window"],
            decision=plan["identity"],
            lineage=source.run["identity"],
            parent=source.state["identity"],
            tensors=source.state["tensors"],
            migration=fingerprint(spec.mapping()),
            architecture=spec.architecture(),
            control=binding.CONTROL,
            qualified=binding.PARENT,
            material=fingerprint(x.prepared),
            panel=x.prepared["summary"]["research"],
            origin=x.origin,
        ),
    )
    return validate_run(cfg, sign(wire(fields)))


def migrated(x, plan, i, data):
    cfg = spec.config()
    run = lineage(x, plan)
    directory = x.folder / "origin"
    state = inspect(directory / "pins" / "endpoint", cfg, run, expected=data["checkpoint_new"])
    if (
        run["identity"] != data["lineage"]
        or state["ledger"] != i
        or state["parent"] != x.incoming.state["identity"]
        or state["decision"] != plan["identity"]
        or state["chain"] != x.incoming.state["chain"]
        or state["progress"] != x.incoming.state["progress"]
        or state["rates"] != x.incoming.state["rates"]
        or state["next"] != data["new_proof"]
        or state["tensors"] != data["new_tensors"]
        or state["next"]["work"] != x.prepared["work"][0]
        or data["map"] != spec.mapping()
    ):
        raise ValueError("invalid migration or reset")
    check(read_json(x.folder / "lineage.json"), run["identity"])
    source = replace(x.incoming, directory=directory, state=state, config=cfg, run=run)
    check_pin(source, directory / "checkpoints")
    return source
