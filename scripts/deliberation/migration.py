"""Strict, additive FP32 transfer and an independent, reloadable origin."""

from dataclasses import replace
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.objectives import event_work
from cahokia.iii.snapshots import digests, head, restore, tensor_digest
from cahokia.iii.state import boundary, verify_boundary
from cahokia.iii.training import Stepper, finite_state, new_optimizer, next_work, validate_optimizer
from cahokia.training.checkpoint import save_checkpoint
from scripts.binding.worker import Practice as Previous
from scripts.confluence.model import Confluence
from scripts.confluence_next import worker as native
from scripts.iii_select.learn import load
from scripts.retention import book
from . import custody as c, curriculum, spec
from .model import Deliberation


class Practice(native.Practice):
    def __init__(self, prepared, corpus):
        super().__init__(spec.config(), corpus, DecimalEngine(), prepared["reserved"], spec.TARGETS)
        self.prepared = prepared
        self.stream = curriculum.Stream(self.cfg, corpus.tokenizer, self.engine, self.material)

    def batch(self, index):
        data = self.stream.batch(index)
        if fingerprint(dict(data.exposure())) != self.prepared["events"][index - curriculum.FIRST]:
            raise ValueError("changed authorized label exposure")
        return data

    def work(self, p):
        if not spec.BASE <= p.update <= spec.END or p.cursor.stage != 1:
            raise ValueError("unregistered progress")
        stream, index, d = p.cursor.next(self.cfg)
        result = (
            event_work(self.batch(index), self.cfg.training.event_microbatch)
            if stream == "event"
            else next_work(self.cfg, self.corpus, self.engine, p)
        )
        if p.update == spec.END:
            if p.cursor != spec.FINAL or result.stream != "text":
                raise ValueError("wrong endpoint witness")
        elif result.identity != self.prepared["work"][p.update - spec.BASE]:
            raise ValueError("wrong work after restoration")
        if d != result.depth:
            raise ValueError("wrong depth")
        return result


def models(b, cfg, **options):
    pool = load(b.selector)[0]["pool"]
    if cfg == spec.config():
        model = Deliberation(pool, **options)
    elif cfg == spec.recipe.config() and not options:
        model = Confluence(pool)
        model._config = cfg
    else:
        raise ValueError("unrecognized architecture")
    return model, new_optimizer(model)


def reload(b, practice, run, state, path):
    cfg = practice.cfg
    model, opt = models(b, cfg)
    if restore(path, cfg, run, model, opt, state["identity"]) != state:
        raise ValueError("different checkpoint")
    p = verify_boundary(cfg, run, state)
    stepper = Stepper(model, opt)
    if practice.proof(stepper, p) != state["next"] or digests(model, opt) != state["tensors"]:
        raise ArithmeticError("model, optimizer or exact next-work loss mismatch")
    return stepper, p


def incoming(plan, i, x, b, guard):
    t = monotonic()
    state = x.trail.state
    path = x.parent.pin if state["update"] == spec.BASE else head(x.folder / "checkpoints")
    if plan["job"] == "prepare":
        c.check_pin(x.incoming, x.historical.folder / "checkpoints", True)
    practice = (
        Previous(x.historical, b.corpus)
        if state["lineage"] == spec.LINEAGE
        else Practice(x.prepared, b.corpus)
    )
    if plan["boundary"] != x.trail.describe():
        raise ArithmeticError("changed incoming proof")
    stepper, p = reload(b, practice, x.parent.run, state, path)
    proof = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            run=plan["run"],
            checkpoint=state["identity"],
            tensors=state["tensors"],
            proof=state["next"],
            seconds=monotonic() - t,
        )
    )
    write_json(x.folder / "restored" / f"{i}.json", proof)
    guard()
    return stepper, p, practice, proof


def transfer(base, old, net, opt, state):
    """Check every unchanged tensor byte, including the three clocks and the rates."""
    fields = spec.mapping()
    src = dict(tree_flatten(base.trainable_parameters()))
    slots = dict(tree_flatten(old.state))
    new = dict(tree_flatten(opt.state))
    if (
        set(src) != {k for k, v in fields["model"].items() if v["mode"] == "copy"}
        or set(slots) != {k for k, v in fields["optimizer"].items() if v["mode"] == "copy"}
        or set(new) != set(fields["optimizer"])
        or digests(base, old) != state["tensors"]
    ):
        raise ValueError("wrong transfer inventory or altered source")
    net.load_weights(list(src.items()), strict=False)
    new.update(slots)
    opt.state = tree_unflatten(list(new.items()))
    opt.init(net.trainable_parameters())
    mx.eval(net.state, opt.state)
    current = dict(tree_flatten(net.trainable_parameters()))
    actual = dict(tree_flatten(opt.state))
    copied = dict(
        model=tensor_digest(tree_unflatten([(k, current[k]) for k in src])),
        optimizer=tensor_digest(tree_unflatten([(k, actual[k]) for k in slots])),
    )
    fresh = {k: v for k, v in actual.items() if k not in slots}
    if (
        copied != state["tensors"]
        or len(fresh) != 2 * len(net.config.model.additions())
        or not mx.all(mx.stack([mx.all(t == 0) for t in fresh.values()])).item()
        or not finite_state(net, opt).item()
        or set(current) != set(net.parameter_inventory())
        or list(validate_optimizer(net.config, opt, state["update"])) != state["rates"]
    ):
        raise ArithmeticError("inexact transfer, nonfinite state or wrong new moments")
    return dict(
        copied=copied,
        weights=len(src),
        slots=len(slots),
        new_moments=len(fresh),
        retained=sum(v.size for v in src.values()),
        initialized=sum(v.size for k, v in current.items() if k not in src),
    )


def migrate(plan, i, x, b, source, p, guard, limits, show):
    from . import checks

    show("transfer", applied=p.update)
    practice = Practice(x.prepared, b.corpus)
    cfg = practice.cfg
    run = c.lineage(x, plan)
    net, opt = models(b, cfg)
    copied = transfer(source.model, source.opt, net, opt, x.incoming.state)
    stepper = Stepper(net, opt)
    guard()
    show("native-checks")
    measurements = checks.engineering(b, source, stepper, practice, guard)
    net.train()
    new_proof = practice.proof(stepper, p)
    if new_proof["work"] != x.incoming.state["next"]["work"]:
        raise ValueError("migration shifted the cursor")
    directory = x.folder / "origin"
    state = c.wire(
        boundary(
            cfg,
            run,
            p,
            parent=x.incoming.state["identity"],
            decision=plan["identity"],
            ledger=i,
            digests=digests(net, opt),
            rates=validate_optimizer(cfg, opt, p.update),
            probe=new_proof,
            reason="deliberation-migration",
            chain=x.incoming.state["chain"],
        )
    )
    verify_boundary(cfg, run, state)
    if directory.exists():
        raise FileExistsError("migration evidence already exists")
    limits.space()
    show("publishing-origin")
    save_checkpoint(directory / "checkpoints", net, opt, state)
    origin = replace(x.parent, run=run, state=state, config=cfg, directory=directory)
    c.check_pin(origin, directory / "checkpoints", True)
    guard()
    show("reload-origin")
    restored, after = reload(b, practice, run, state, origin.pin)
    if after != p or digests(restored.model, restored.opt) != state["tensors"]:
        raise ValueError("migration reload failed")
    book.ensure(x.folder / "lineage.json", run)
    data = dict(
        lineage=run["identity"],
        checkpoint_new=state["identity"],
        new_tensors=state["tensors"],
        new_proof=new_proof,
        map=spec.mapping(),
        copied=copied,
        engineering=measurements,
    )
    c.migrated(x, plan, i, data)
    return data
