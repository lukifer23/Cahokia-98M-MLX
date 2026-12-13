"""One integrated Cahokia II trajectory, with separate text and event cursors."""

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.program import DIGEST, decode, literals
from cahokia.data.events import BATCH, LENGTH, SCHEMA, batch, stream_at
from cahokia.data.ii_places import START, verified_batch
from cahokia.data.stream import open_tokens, read_parts
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.depth_review import file_digest
from cahokia.eval.ii import evaluate_events
from cahokia.eval.language import evaluate_language, mixture_nll
from cahokia.model.ii import CahokiaII, IIConfig
from cahokia.optim import optimizer_for
from cahokia.runtime import ii22
from cahokia.runtime.ii_refinement import admission, check_qualification
from cahokia.runtime.resources import GIB
from cahokia.training import build_update, read_batch
from cahokia.training.checkpoint import generations, restore_checkpoint, save_checkpoint

RUN = "cahokia-ii"
PHASE = "ii-broad"


def validate_plan(config):
    IIConfig(**config["model"])
    if (config["phase"] != PHASE or config["dataset_name"] != "broad-v1"
            or config["recipe"] != "hybrid" or config["ns_steps"] != 3
            or (config["context"], config["accumulation"]) != (1024, 4)
            or config["warmup_updates"] < 1 or config["eval_documents"] != 72
            or config["event_examples"] < 8 or min(config["checkpoint_interval"], config["validation_interval"]) < 60):
        raise ValueError("invalid Cahokia II training plan")


def fields(program, counts):
    active = mx.arange(40)
    valid = (active < counts[:, None, None]) | (active >= 32)
    return (program[..., :8], mx.where(valid, program[..., 8:48], -1e9),
            mx.where(valid, program[..., 48:], -1e9))


def objective(model, depth):
    def loss(tokens, targets, mask, clock, marker, returns, labels, counts):
        states, scores = model.forward(tokens, depth, clock=clock, positions=marker, returns=returns)
        nll = mx.fast.cross_entropy(model.logits(states), targets)
        assistant = mx.sum(mx.where(mask, nll, 0.)) / mx.sum(mask)
        tape = 0.
        for i, logits in enumerate(fields(scores, counts)):
            label = labels[..., i]
            chosen = mx.take_along_axis(logits, mx.maximum(label, 0)[..., None], axis=-1)[..., 0]
            tape = tape + mx.sum(mx.where(label >= 0, mx.logsumexp(logits, axis=-1) - chosen, 0.))
        return assistant + tape / mx.maximum(mx.sum(labels >= 0), 1)
    return loss


def predicted_returns(model, depth, example, cases, engine):
    # The marker is supervised. No gold result or future token is visible to the writer.
    tokens, _, _, clock, marker, returns, _, _ = example
    prefix = mx.where(mx.arange(tokens.shape[1]) <= marker[:, None], tokens, 1)
    _, scores = model.forward(prefix, depth, clock=clock, positions=marker, returns=mx.zeros_like(returns))
    rows = scores.tolist()
    observed = []
    for case, logits in zip(cases, rows, strict=True):
        if not case.program:
            observed.append([0.] * 48)
            continue
        values = literals(case.text)
        result = engine.run(decode(logits, len(values)), values)
        observed.append(result.features())
    return (*example[:5], mx.array(observed), *example[6:])


def state_digest(model, optimizer):
    """Read actual materialized leaves, including optimizer moments and step counters."""
    h = hashlib.sha256()
    for group in (model.trainable_parameters(), optimizer.state):
        for name, leaf in sorted(tree_flatten(group)):
            h.update(repr((name, leaf.shape, str(leaf.dtype))).encode())
            h.update(memoryview(mx.contiguous(leaf)).cast("B"))
    return h.hexdigest()


def check_causality(model, example):
    """Check the actual full-size trajectory before training, without creating a second model."""
    tokens, _, _, clock, marker, returns, _, _ = example
    x = tokens[:1]
    pos = marker[0].item()
    if pos < 1 or x[0, pos].item() != 6:
        raise ValueError("missing authorization marker")
    c = clock[:1]
    r = returns[:1]
    errors = {}
    for depth in (1, 2, 3):
        states, scores = model.forward(x, depth, clock=c, positions=marker[:1], returns=r)
        cache = model.new_cache(depth, capacity=x.shape[1])
        prefix = model.hidden(x[:, :pos], depth, cache=cache, clock=c)
        selected, observed = model.forward(x[:, pos:pos+1], depth, cache=cache, clock=c,
                                           positions=mx.array([0]), returns=r)
        tail = model.hidden(x[:, pos+1:], depth, cache=cache, clock=c)
        streamed = mx.concatenate((prefix, selected, tail), axis=1)
        # BF16 kernels use different reductions for single queries.
        relative = (mx.linalg.norm((states - streamed).astype(mx.float32)) /
                    mx.linalg.norm(states.astype(mx.float32))).item()
        writer_error = (mx.linalg.norm(scores - observed) / mx.linalg.norm(scores)).item()
        if not max(relative, writer_error) < .05:
            raise ArithmeticError(f"full/cached disagreement at depth {depth}: {relative}, {writer_error}")
        changed = mx.concatenate((x[:, :pos+1], mx.full(x[:, pos+1:].shape, 11, mx.int32)), axis=1)
        future, other = model.forward(changed, depth, clock=c, positions=marker[:1], returns=r)
        if not mx.array_equal(scores, other).item() or not mx.array_equal(states[:, :pos+1], future[:, :pos+1]).item():
            raise ArithmeticError("future token affected the writer or preceding states")
        errors[depth] = {"hidden_relative_rms": relative, "writer_relative_rms": writer_error}
    # The document marker resets each kind of sequence memory.
    cut = 38
    reset = mx.concatenate((x[:, :cut], mx.array([[0]]), x[:, cut+1:]), axis=1)
    changed = mx.concatenate((mx.full((1, cut), 12, mx.int32), reset[:, cut:]), axis=1)
    if not mx.array_equal(model.hidden(reset)[:, cut:], model.hidden(changed)[:, cut:]).item():
        raise ArithmeticError("cross-document state leakage")
    return errors


def cursor_at(index):
    block, slot = divmod(index, 20)
    programs = block + sum(stream_at(i)[0] for i in range(block * 20, block * 20 + slot))
    return (index - programs) * 4096, programs * BATCH


def validate_cursor(state):
    if state.get("events")==ii22.VERSION:
        return ii22.validate(state)
    warm = state["mastery_updates"]
    index = state["update"] - warm
    if min(index, warm) < 0 or (index and not state["mastered"]):
        raise ValueError("invalid mastery history")
    if cursor_at(index) != (state["next_source_cursor"], state["next_event_cursor"]):
        raise ValueError("invalid Cahokia II stream boundary")
    if state["targets_seen"] != state["next_source_cursor"] + state["event_targets_seen"]:
        raise ValueError("invalid target accounting")


def fit(dataset, output, *, config, time_budget, checkpoint_root, resume, control, guard,
        checkpoint_interval, admit_checkpoint, session):
    if not mx.metal.is_available() or session["run"] != RUN:
        raise RuntimeError("Cahokia II requires the managed Metal lineage")
    started = time.monotonic()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    _, reason = guard.sample()
    if reason:
        raise RuntimeError(reason)
    parts = read_parts(dataset)
    available = sum(p.manifest["splits"]["train"]["tokens"] for p in parts)
    tokenizer = load_tokenizer(dataset / "tokenizer.json")
    model = CahokiaII(IIConfig(**config["model"]))
    optimizer = optimizer_for(model, config["recipe"], config["ns_steps"])
    rates = [g.learning_rate.item() for g in optimizer.optimizers]
    source = Path(__file__).resolve().parents[1]
    sources = ("model/ii.py", "model/delta.py", "model/__init__.py", "compute/program.py",
               "data/events.py", "data/chat.py", "data/tokenizer.py", "optim/__init__.py",
               "training/ii.py", "training/__init__.py", "eval/ii.py", "eval/language.py")
    identity = {**config, "run": RUN, "model": asdict(model.config), "mlx": mx.__version__,
                "tokenizer_sha256": file_digest(dataset / "tokenizer.json"),
                "dataset_prefix_sha256": [p.digest for p in parts], "dataset_sha256": parts[0].digest,
                "events": SCHEMA, "module_sha256": DIGEST, "rates": rates,
                "sources": {name: file_digest(source / name) for name in sources}}
    state = dict(update=0, mastery_updates=0, mastered=False, next_source_cursor=0,
                 next_event_cursor=0, targets_seen=0, event_targets_seen=0, event_fields_seen=0)
    restored = None
    migration = None
    screen = session.get("refinement_window")==ii22.WINDOW
    if resume:
        newest = generations(checkpoint_root)[0]
        if screen:
            from cahokia.eval import ii_serialization as serial
            identity, expected = ii22.continuation(identity,newest,session)
            first = False
            model.set_delta_size(ii22.DELTA)
        else:
            identity, expected, first = admission(identity, newest, source)
        restored, previous = restore_checkpoint(checkpoint_root, model, optimizer, expected,
                                                validate=validate_cursor)
        state = {key: previous[key] for key in state}
        if state_digest(model, optimizer) != previous["state_digest"]:
            raise ArithmeticError("optimizer or model values differ after reload")
        if restored != newest:
            raise ArithmeticError("unexpected rollback during II.1 restore")
        if first:
            from cahokia.runtime.ii_migration import migrate
            migration = migrate(model, optimizer, previous, file_digest(restored/"complete.json"))
            check_qualification(identity, migration)
        engine = DecimalEngine()
        if screen:
            def check():
                _, reason = guard.sample(mx.get_active_memory())
                if reason or time.monotonic()-started >= time_budget:
                    raise RuntimeError(reason or "insufficient II.2 preparation time")
            held = serial.exclusions(tokenizer,check)
            audited = serial.inspect(tokenizer,engine,held,check)["windows"][160]
            if audited["sha256"]!=ii22.PREFIX:
                raise ValueError("II.2 labels changed")
            speed = ii22.SpeedGuard()
            if state["update"] == ii22.BASE+5:
                initial = serial.materialize(tokenizer,engine,serial.examples(0,held[0]))
                if (state["event_targets_seen"]!=193649+mx.sum(initial[2]).item()
                        or state["event_fields_seen"]!=226901+mx.sum(initial[6]>=0).item()):
                    raise ValueError("first restored batch accounting mismatch")
    else:
        raise ValueError("Cahokia II.1 requires its existing managed checkpoint")
    mx.eval(model.state, optimizer.state)
    mx.reset_peak_memory()
    start = saved = state["update"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    report = output / f"{stamp}-{os.getpid()}-hybrid.jsonl"
    origin = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"]))}
    if origin["source_dirty"]:
        raise ValueError("II.1 requires a clean source revision")
    updates = {}
    if not state["mastered"]:
        raise ValueError("II.1 requires completed opening supervision")
    last_validation = last_checkpoint = time.monotonic()
    outcome = "paused"
    with report.open("x", buffering=1) as log, open_tokens(parts) as tokens:
        def emit(row):
            line = json.dumps(row, allow_nan=False)
            print(line, file=log)
            print(line, flush=True)

        def save():
            nonlocal saved, last_checkpoint
            if saved == state["update"]:
                return
            admit_checkpoint()
            if screen:
                state["serialization_cycle"],state["serialization_slot"] = divmod(state["update"]-ii22.BASE,5)
            validate_cursor({**identity, **state})
            before = time.monotonic()
            digest = state_digest(model, optimizer)
            generation = save_checkpoint(checkpoint_root, model, optimizer,
                                         {**identity, **session, **origin, **state, "state_digest": digest})
            saved = state["update"]
            last_checkpoint = time.monotonic()
            emit({"checkpoint": str(generation), "seconds": last_checkpoint - before,
                  "bytes": sum(p.stat().st_size for p in generation.iterdir()), "state_digest": digest})

        def measure(label):
            scores = evaluate_language(model, dataset, context=config["context"], depth=2,
                                       documents=config["eval_documents"])
            events = evaluate_events(model, tokenizer, engine, depth=2, count=config["event_examples"])
            emit({"evaluation": label, "update": state["update"], **scores,
                  "mixture_nll": mixture_nll(scores), "events": events})

        emit({**identity, **origin, **session, "start_update": start, "registered_ids": available})
        if restored:
            emit({"restored": restored.name, "verified": previous["state_digest"],
                  "next": ii22.stream(start) if screen else stream_at(start - state["mastery_updates"]), **state})
        if migration:
            emit({"migration": migration})
        end = None
        if screen:
            end = ii22.BASE+(5 if start==ii22.BASE else 800)
        planned = False
        while time.monotonic() - started < time_budget:
            if screen and (state["update"]>=end or
                           (state["update"]-ii22.BASE)%5==0 and time_budget-(time.monotonic()-started)<15):
                planned = True
                break
            action = control(None)
            if action:
                outcome = "stopped" if action == "stop" else "paused"
                break
            index = state["update"] - state["mastery_updates"]
            procedure, cursor, depth = ii22.stream(state["update"]) if screen else stream_at(index)
            load_at = time.monotonic()
            audit = {}
            if procedure:
                if cursor * BATCH != state["next_event_cursor"]:
                    raise ValueError("procedural cursor mismatch")
                if screen:
                    group = serial.examples(cursor-ii22.EVENT//BATCH,held[0])
                    example = serial.materialize(tokenizer,engine,group)
                    audit = dict(rejected_pairs=0, neutral_supplied=sum(bool(r.neutral) for r in group),
                                 required_calls=sum(bool(r.case.program) and not r.neutral for r in group),
                                 longest=int(mx.max(mx.sum(example[0]!=1,axis=1)).item()))
                else:
                    group = verified_batch(cursor * BATCH, tokenizer, engine)
                    cases = group.cases
                    audit = dict(rejected_pairs=group.rejected_pairs, longest=group.longest,
                                 required_calls=sum(bool(c.program) for c in cases))
                    example = batch(tokenizer, engine, cases)
                batches = [example]
                useful = int(mx.sum(example[2]).item())
                field_count = int(mx.sum(example[6] >= 0).item())
                stream = "events"
            else:
                useful = config["context"] * config["accumulation"]
                if state["next_source_cursor"] + useful >= available:
                    outcome = "awaiting-corpus"
                    break
                cursor = state["next_source_cursor"]
                batches = [read_batch(tokens, cursor + i * config["context"], config["context"])
                           for i in range(config["accumulation"])]
                field_count = 0
                stream = "text"
            data_seconds = time.monotonic() - load_at
            key = procedure, depth
            if key not in updates:
                updates[key] = build_update(model, optimizer, depth, rates,
                                            objective=objective(model, depth) if procedure else None)
            fraction = min(1., (state["update"] + 1) / config["warmup_updates"])
            loss, norm, seconds, profile = updates[key](batches, fraction)
            state["update"] += 1
            state["targets_seen"] += useful
            if procedure:
                state["event_targets_seen"] += useful
                state["event_fields_seen"] += field_count
                state["next_event_cursor"] += BATCH
            else:
                state["next_source_cursor"] += useful
            row = {"update": state["update"], "stream": stream, "cursor": cursor, "depth": depth,
                   "context": LENGTH if procedure else config["context"], "useful_targets": useful,
                   "program_fields": field_count, "predicted_programs": False, "loss": loss, "gradient_norm": norm,
                   "lr_fraction": fraction, "update_seconds": seconds, "data_seconds": data_seconds,
                   **audit, **profile, "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory()}
            sample, reason = guard.sample(row["active_bytes"])
            if sample:
                row["system"] = sample
            if screen and speed.observe(row):
                reason = reason or "two consecutive matched latency regressions over 10 percent"
            emit(row)
            action = control(row)
            if row["peak_bytes"] > 11 * GIB:
                reason = "MLX peak over 11 GiB"
            if reason or action:
                outcome = "stopped" if action == "stop" else "paused"
                emit({"boundary": state["update"], "reason": reason or action})
                break
            if (time.monotonic() - last_checkpoint >= checkpoint_interval
                    or (restored and state["update"] == start + 1)
                    or (stream == "events" and state["next_event_cursor"] == START + BATCH)):
                save()
            if time.monotonic() - last_validation >= config["validation_interval"]:
                measure("periodic")
                last_validation = time.monotonic()
        save()
        if screen and planned:
            emit({"controlled_end":state["update"],"cap":end})
        if (outcome == "paused" and (not screen or start>ii22.BASE)
                and (planned or time.monotonic()-started>=time_budget)):
            measure("after")
    return report, outcome
