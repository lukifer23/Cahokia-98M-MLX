"""Native review, matched diagnostics, sealed challenges and independent closing replay."""

from dataclasses import replace
from pathlib import Path

from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import panel, Review
from cahokia.iii.snapshots import digests
from cahokia.iii.state import verify_boundary
from scripts.binding import custody as binding
from scripts.confluence_analysis import transfer
from scripts.confluence_next import recovery
from scripts.deliberation import (
    assessment as original,
    judgement as old,
    migration,
    research,
    semantic,
    spec,
)
from scripts.deliberation import panel as independent
from scripts.retention import extended_worker as extension
from scripts.retention.custody import wire
from . import judgement as judge, effects, material, observe, policy


class OriginReview:
    """Bind this review to the original pin. Use the preceding Binding rows for gradients."""

    def __init__(self, x):
        source = x.incoming
        if (
            x.trail.state != x.parent.state
            or any(
                source.state[k] != x.trail.state[k]
                for k in ("rates", "progress", "tensors", "next", "chain")
            )
            or x.trail.rows
        ):
            raise ValueError("review requires an exact fork before training")
        self.folder = Path(x.folder)
        self.parent = self.incoming = source
        self.matched = x.matched
        self.control = x.control
        self.historical = replace(x.historical, folder=source.directory)
        self.trail = recovery.Trail(
            source.state,
            verify_boundary(source.config, source.run, source.state),
            (),
            (),
            spec.BASE,
        )


def check_state(stepper, practice, p, source):
    if (
        digests(stepper.model, stepper.opt) != source.state["tensors"]
        or practice.proof(stepper, p) != source.state["next"]
    ):
        raise ArithmeticError("changed read-only source")


def derivative(b, x, practice, source, stream, guard):
    stepper, p = migration.reload(b, stream, source.run, source.state, source.pin)
    stepper.model.eval()
    rows = original.objective(stepper, x, b, practice, guard)
    check_state(stepper, stream, p, source)
    return dict(checkpoint=source.state["identity"], rows=rows)


def probe(plan, x, b, practice, stepper, guard, show):
    d, dev, _ = judge.records(x)
    source = replace(x.parent, review=dev, state=x.trail.state, directory=x.folder)
    out = original.probe(plan, x, b, practice, stepper, source, d, guard, show)
    # Reuse the archived common probes. Gradient inputs include changed work, so
    # match these particular derivatives again on the actual frozen weights.
    show("matched-historical-derivatives")
    previous = migration.Practice(x.frozen.prepared, b.corpus)
    out["previous_objective"] = original.objective(stepper, x.frozen, b, previous, guard)
    out["matched_objective"] = {}
    for name, ref, stream in (
        ("extension", binding.control_source(x.control), extension.Practice(x.control, b.corpus)),
        ("previous", x.comparator, previous),
    ):
        show("matched-derivatives-" + name)
        out["matched_objective"][name] = derivative(b, x, practice, ref, stream, guard)
    return out


def fresh_observation(source, b, practice, stepper, p, x, guard, show):
    stepper.model.eval()
    observed = observe.measure(
        stepper.model,
        b.corpus.tokenizer,
        practice.engine,
        x.prepared["fresh"],
        x.incoming,
        guard,
        show,
    )
    observe.replay(observed, x.prepared["fresh"], b.corpus.tokenizer, practice.engine, guard)
    check_state(stepper, practice, p, source)
    return dict(
        observed=source.state["identity"], fresh=x.prepared["summary"]["fresh"], responses=observed
    )


def verify(x, b, practice, guard, show):
    engine, tok = practice.engine, b.corpus.tokenizer
    show("regeneration")
    rebuilt = material.build(b, x, engine, guard, show)
    if fingerprint(rebuilt) != fingerprint(x.prepared):
        raise ValueError("complete material regeneration failed")
    groups = independent.unpack(rebuilt["research"])
    show("native-replay")
    for name in ("baseline", "review"):
        data, dev, held = judge.records(x, name)
        result = old.review_result(
            b, x, dev, data["development"]["focus"], guard, transition=name == "baseline"
        )
        if wire(result) != data["development"]:
            raise ValueError("native review did not reproduce")
        for sub, protocol, record in (
            ("reviews", Review(), dev),
            ("transfer", transfer.TRANSFER, held),
        ):
            audit = data["semantic"][sub]
            checked = semantic.recount(
                panel(practice.cfg, tok, engine, protocol), record, audit["programs"], engine, guard
            )
            if fingerprint(checked) != fingerprint(audit):
                raise ValueError("different same-request semantic audit")
    show("program-replay")
    observations = []
    for key, expected, rows in (
        ("extension", binding.CONTROL, judge.previous(x, "research-control")),
        ("previous", policy.COMPARATOR, judge.previous(x, "research-candidate")),
        ("candidate", x.trail.state["identity"], judge.read(x, "research")),
    ):
        if rows["observed"] != expected or rows["research"] != rebuilt["summary"]["research"]:
            raise ValueError("different historical research source")
        research.replay(rows["responses"], groups, tok, engine, guard, key != "extension")
        observations.append(rows["responses"])
    prior = judge.independent(groups, *observations)
    show("fresh-replay")
    observed = []
    for key, expected in (
        ("previous", policy.COMPARATOR),
        ("candidate", x.trail.state["identity"]),
    ):
        data = judge.read(x, "fresh-" + key)
        if data["observed"] != expected or data["fresh"] != rebuilt["summary"]["fresh"]:
            raise ValueError("different held-out weights or material")
        observe.replay(data["responses"], rebuilt["fresh"], tok, engine, guard)
        observed.append(data["responses"])
    held_out = effects.fresh_result(rebuilt["fresh"], *observed)
    show("registered-tests")
    native = judge.native(x)
    order = fingerprint([r["work"] for r in x.trail.rows])
    if (
        order != rebuilt["summary"]["work"]
        or x.trail.pending
        or x.intent
        or x.trail.state["update"] != spec.END
        or x.trail.progress.cursor != spec.FINAL
        or x.trail.progress.exposure["natural"] != 283398144
    ):
        raise ValueError("incomplete exposure")
    return dict(
        complete=True,
        manifest=fingerprint(rebuilt),
        order=order,
        **judge.decision(native, prior, held_out),
    )


def measure(plan, i, x, b, practice, stepper, guard, show):
    job = plan["job"]
    if job in ("baseline", "review"):
        view = OriginReview(x) if job == "baseline" else x
        result = original.review(plan, i, view, b, practice, stepper.model, guard, show)
        return dict(observed=view.trail.state["identity"], **result)
    if job == "probe":
        return probe(plan, x, b, practice, stepper, guard, show)
    if job == "research":
        groups = independent.unpack(x.prepared["research"])
        result = research.measure(stepper.model, b, practice.engine, groups, True, guard, show)
        research.replay(result, groups, b.corpus.tokenizer, practice.engine, guard, True)
        return dict(observed=x.trail.state["identity"], research=plan["research"], responses=result)
    if job == "fresh-previous":
        src = x.comparator
        stream = migration.Practice(x.frozen.prepared, b.corpus)
        restored, p = migration.reload(b, stream, src.run, src.state, src.pin)
        return fresh_observation(src, b, stream, restored, p, x, guard, show)
    if job == "fresh-candidate":
        src = replace(x.parent, directory=x.folder, state=x.trail.state)
        return fresh_observation(src, b, practice, stepper, x.trail.progress, x, guard, show)
    if job == "verify":
        return verify(x, b, practice, guard, show)
    raise ValueError("unregistered operation")
