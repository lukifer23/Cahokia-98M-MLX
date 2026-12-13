"""Qualify the exact II.1 migration on the verified parent. Never update parameters by training."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

from cahokia.campaign import artifact_home, compute_session
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.runtime.supervisor import atomic_json, status


def qualify(receipt):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from cahokia.compute.decimal import DecimalEngine, VERSION as CODE
    from cahokia.compute.program import DIGEST
    from cahokia.data.events import batch, SCHEMA
    from cahokia.data.ii_places import START, verified_batch
    from cahokia.data.stream import read_parts, open_tokens
    from cahokia.data.tokenizer import load_tokenizer
    from cahokia.eval.ii import generate
    from cahokia.eval.ii_recurrence import event_losses
    from cahokia.eval.ii_diagnostics import forced_answer
    from cahokia.compute.integers import strict_literals
    from cahokia.model.ii import CahokiaII, IIConfig
    from cahokia.optim import optimizer_for
    from cahokia.runtime import ii_migration as migration, ii_refinement as refined, ii_transition as mixed
    from cahokia.training import read_batch
    from cahokia.training.checkpoint import restore_checkpoint, verify_generation, generations
    from cahokia.training.ii import RUN, validate_plan, state_digest, check_causality, validate_cursor

    home = artifact_home()
    if not mx.metal.is_available() or status(RUN)["worker_lock_held"]:
        raise RuntimeError("exclusive Metal access required")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2*GIB)
    guard = ResourceGuard(home, interval=0, power_telemetry_only=True)

    def check():
        _, reason = guard.sample(mx.get_active_memory())
        if reason or mx.get_peak_memory() > 11*GIB:
            raise RuntimeError(reason or "peak memory exceeded")

    check()
    config = json.loads((home/"runs/managed"/RUN/"config.json").read_bytes())
    validate_plan(config)
    dataset = home/"data"/config.pop("dataset_name")
    if config.pop("checkpoint_interval") != 1200 or config["validation_interval"] != 1800:
        raise ValueError("checkpoint or validation schedule changed")
    root = home/"checkpoints"/("managed-"+RUN)
    newest = generations(root)[0]
    parent = home/"milestones"/RUN/migration.PARENT
    state = verify_generation(parent)
    migration.authenticate(state, mixed.sha(parent/"complete.json"))
    source = Path(__file__).resolve().parents[1]/"src/cahokia"
    mixed.check_sources(parent, state, source)
    parts = read_parts(dataset)
    tokenizer = load_tokenizer(dataset/"tokenizer.json")
    model = CahokiaII(IIConfig(**config["model"]))
    inventory = model.parameter_inventory()
    optimizer = optimizer_for(model, config["recipe"], config["ns_steps"])
    base_files = set(state["sources"])-(set(mixed.APPROVED)-set(mixed.LEGACY))-{mixed.POLICY}
    identity = dict(config, run=RUN, mlx=mx.__version__, events=SCHEMA, module_sha256=DIGEST,
                    tokenizer_sha256=mixed.sha(dataset/"tokenizer.json"),
                    dataset_prefix_sha256=[p.digest for p in parts], dataset_sha256=parts[0].digest,
                    rates=[g.learning_rate.item() for g in optimizer.optimizers],
                    sources={k: mixed.sha(source/k) for k in base_files})
    new, expected, first = refined.admission(identity, newest, source)
    path, old = restore_checkpoint(root, model, optimizer, expected, validate=validate_cursor)
    if path != newest or old != state or not first or state_digest(model, optimizer) != migration.DIGEST:
        raise ValueError("wrong parent")
    check()
    with open_tokens(parts) as data:
        x, y = read_batch(data, old["next_source_cursor"], 1024)
    before = {d: model(x, d, last_only=True) for d in (1, 2, 3)}
    mx.eval(list(before.values()))
    record = migration.migrate(model, optimizer, state, mixed.sha(path/"complete.json"))
    try:
        migration.migrate(model, optimizer, state, mixed.sha(path/"complete.json"))
    except ArithmeticError:
        pass
    else:
        raise AssertionError("migration was repeatable")
    check()
    engine = DecimalEngine()
    cases = verified_batch(START, tokenizer, engine).cases
    example = batch(tokenizer, engine, cases)
    causal = check_causality(model, example)
    depths = {}
    program = next(c for c in cases if c.program)
    value = engine.run(program.program, strict_literals(program.text))

    def text_loss(x, y):
        return mx.mean(mx.fast.cross_entropy(model(x, depth), y))

    for depth in (1, 2, 3):
        if not mx.array_equal(before[depth], model(x, depth, last_only=True)).item():
            raise ArithmeticError("migration altered ordinary language")
        t = time.monotonic()
        loss, grads = nn.value_and_grad(model, text_loss)(x, y)
        norm = mx.sqrt(sum(mx.sum(g.astype(mx.float32)**2) for _, g in tree_flatten(grads)))
        mx.eval(norm, loss)
        if not 0 < norm.item() < math.inf or not math.isfinite(loss.item()):
            raise ArithmeticError("invalid text gradient")
        seconds = time.monotonic()-t
        del grads
        check()
        t = time.monotonic()
        components = event_losses(model, depth, example)
        if any(components["gradient_l2"][k] <= 0 for k in ("reader", "writer", "shared")):
            raise ArithmeticError("inactive procedural path")
        event_seconds = time.monotonic()-t
        forced, _ = forced_answer(model, tokenizer, program, depth, value)
        generated = generate(model, tokenizer, engine, program.text, program.clock, depth)
        depths[depth] = dict(text_nll=loss.item(), text_grad=norm.item(), text_seconds=seconds,
                             events=components, event_seconds=event_seconds, supplied_nll=forced["nll"],
                             called=generated["program"] is not None, **causal[depth])
        check()
    if state_digest(model, optimizer) != record["transformed"]:
        raise ArithmeticError("qualification changed successor state")
    receipt.update(migration=record, depths=depths, parameters=sum(math.prod(shape) for shape in inventory.values()),
                   source_sha256=refined.fingerprint(new["sources"]), representation=CODE, peak=mx.get_peak_memory(),
                   mlx=mx.__version__, tokenizer=identity["tokenizer_sha256"],
                   prefix=hashlib.sha256(json.dumps(identity["dataset_prefix_sha256"]).encode()).hexdigest())
    return refined.record_path(new["sources"])


if __name__ == "__main__":
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("qualification requires clean source")
    record = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    with compute_session("ii-refinement-qualification", receipt=record) as remaining:
        if remaining < 600:
            raise RuntimeError("insufficient campaign headroom")
        destination = qualify(record)
    atomic_json(destination, record)
    print(json.dumps(record, allow_nan=False))
