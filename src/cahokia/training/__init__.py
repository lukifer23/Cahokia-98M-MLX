import json
import math
import os
import resource
import struct
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from cahokia.data.stream import open_tokens, read_parts, validate_checkpoint_prefix
from cahokia.eval.language import evaluate_language
from cahokia.model import Cahokia
from cahokia.optim import optimizer_for
from cahokia.training.checkpoint import restore_checkpoint, save_checkpoint


def build_update(model, optimizer, depth, rates, *, supervised=False, objective=None):
    def loss(tokens, targets, assistant=None):
        losses = mx.fast.cross_entropy(model(tokens, depth), targets)
        if supervised:
            return mx.sum(mx.where(assistant, losses, 0.0)) / mx.maximum(mx.sum(assistant), 1)
        return mx.mean(losses)

    value_and_grad = nn.value_and_grad(model, objective if objective is not None else loss)
    gradient = mx.compile(value_and_grad, inputs=model.state, outputs=model.state)
    states = [model.state, optimizer.state]

    def apply(gradients, fraction, norm):
        scale = mx.minimum(1.0, 1.0 / mx.maximum(norm, 1e-12))
        for group, rate in zip(optimizer.optimizers, rates, strict=True):
            group.learning_rate = fraction * rate
        optimizer.update(model, tree_map(lambda gradient: gradient * scale, gradients))

    apply_update = mx.compile(apply, inputs=states, outputs=states)

    def update(batches, lr_fraction):
        start = time.monotonic()
        gradients = loss_total = None
        count = 0
        for batch in batches:
            weight = 1
            if supervised:
                x, y, assistant, weight = batch
                if weight <= 0:
                    raise ValueError("instruction microbatch has no assistant targets")
                value, current = gradient(x, y, assistant)
                value = value * weight
                current = tree_map(lambda leaf: leaf * weight, current)
            else:
                value, current = gradient(*batch)
            count += weight
            gradients = current if gradients is None else tree_map(mx.add, gradients, current)
            loss_total = value if loss_total is None else loss_total + value
            mx.eval(gradients, loss_total)
        backward_done = time.monotonic()
        if count > 1:
            gradients = tree_map(lambda leaf: leaf / count, gradients)
        squared = [(name, mx.sum(leaf.astype(mx.float32) ** 2)) for name, leaf in tree_flatten(gradients)]
        norm = mx.sqrt(mx.sum(mx.stack([value for _, value in squared])))
        core = mx.sqrt(mx.sum(mx.stack([value for name, value in squared
                                       if name.startswith(("blocks.5.", "blocks.6."))])))
        gates = mx.sqrt(mx.sum(mx.stack([value for name, value in squared if name.endswith(".gate")])))
        mean = loss_total / count
        mx.eval(mean, norm, core, gates)
        value, grad_norm = mean.item(), norm.item()
        if not math.isfinite(value) or not math.isfinite(grad_norm) or grad_norm == 0:
            raise ArithmeticError(f"unusable update signal: loss={value}, gradient norm={grad_norm}")
        reduce_done = time.monotonic()
        apply_update(gradients, mx.array(lr_fraction, dtype=mx.float32), norm)
        mx.eval(model.state, optimizer.state)
        end = time.monotonic()
        profile = {"forward_backward_seconds": backward_done - start,
                   "gradient_norm_seconds": reduce_done - backward_done,
                   "optimizer_seconds": end - reduce_done,
                   "recurrent_grad_norm": core.item(), "gate_grad_norm": gates.item(),
                   "clip_scale": min(1.0, 1.0 / grad_norm)}
        return value, grad_norm, end - start, profile

    return update


def read_batch(tokens, start, length, batch_size=1):
    block = length * batch_size
    packed = tokens.take(start, block + 1)
    ids = struct.unpack(f"<{block + 1}H", packed)
    return (mx.array(ids[:-1], dtype=mx.int32).reshape(batch_size, length),
            mx.array(ids[1:], dtype=mx.int32).reshape(batch_size, length))


def scheduled_depth(index, varying, standard_updates):
    if not varying or index < standard_updates:
        return 2
    slot = (index - standard_updates) % 20
    return 1 if slot < 3 else 3 if slot < 6 else 2


def qualify(
    dataset, output, *, recipe, context, steps, accumulation, repeat, ns_steps, time_budget,
    checkpoint_root=None, resume=False, varying=False, target=False, control=None, guard=None,
    checkpoint_interval=None, admit_checkpoint=None, eval_documents=0, max_update_seconds=None,
    phase="qualification", warmup_updates=5, standard_updates=10, validation_interval=None, batch_size=1, session=None,
):
    if not mx.metal.is_available():
        raise RuntimeError("qualification requires Metal")
    mx.set_default_device(mx.gpu)
    if batch_size not in (1, 2, 4) or context * batch_size > 8192:
        raise ValueError("microbatch shape exceeds the supported qualification envelope")
    microbatch_targets = context * batch_size
    targets_per_update = microbatch_targets * accumulation
    parts = read_parts(dataset)
    manifest = parts[0].manifest
    input_tokens = sum(part.manifest["splits"]["train"]["tokens"] for part in parts)
    output.mkdir(parents=True, exist_ok=True)
    if guard is not None:
        _, reason = guard.sample()
        if reason:
            raise RuntimeError(f"resource admission: {reason}")
        mx.set_cache_limit(2 * 1024**3)
    model = Cahokia()
    optimizer = optimizer_for(model, recipe, ns_steps)
    rates = tuple(group.learning_rate.item() for group in optimizer.optimizers)
    identity = {
        "recipe": recipe, "context": context, "accumulation": accumulation, "repeat": repeat,
        "depth": 2, "ns_steps": ns_steps, "mlx": mx.__version__,
        "model": asdict(model.config), "dataset_sha256": parts[0].digest,
        "tokenizer_sha256": manifest["sha256"]["tokenizer.json"], "phase": phase,
        "schedule": {"warmup_updates": warmup_updates, "depth": 2, "base_rates": list(rates)},
    }
    if batch_size != 1:
        identity["batch_size"] = batch_size
    if varying:
        identity["schedule"] = {"warmup_updates": warmup_updates, "standard_updates": standard_updates,
                                "cycle": [[1, 3], [3, 3], [2, 14]], "base_rates": list(rates)}
    start_update = 0
    restored = None
    if resume:
        replay_identity = identity
        if phase == "broad-pretraining":
            # Regrouping identical sequences may change floating-point rounding, but not the data boundary.
            replay_identity = {key: value for key, value in identity.items() if key not in {"batch_size", "accumulation"}}

        def validate_replay(state):
            if phase == "broad-pretraining":
                old_targets = state["context"] * state["accumulation"] * state.get("batch_size", 1)
                if old_targets != targets_per_update:
                    raise ValueError("batch regrouping changed targets per optimizer update")
                validate_checkpoint_prefix(state, parts, targets_per_update)

        restored, state = restore_checkpoint(
            checkpoint_root, model, optimizer, replay_identity, validate=validate_replay,
        )
        start_update = state["update"]
        print(json.dumps({"restored": str(restored), "update": start_update}), flush=True)
    elif checkpoint_root is not None and checkpoint_root.exists():
        raise FileExistsError(f"checkpoint run already exists: {checkpoint_root}")
    if steps is None:
        if phase != "broad-pretraining" or repeat:
            raise ValueError("only broad pretraining can consume an entire tranche")
        end_update = (input_tokens - 1) // targets_per_update
    else:
        end_update = steps if target else start_update + steps
    if (1 if repeat else end_update) * targets_per_update >= input_tokens:
        raise ValueError("qualification does not wrap the corpus")
    mx.eval(model.state, optimizer.state)
    updates = {}
    path = output / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}-{recipe}.jsonl"
    started = last_checkpoint_at = last_validation_at = time.monotonic()
    last_saved = completed = start_update
    outcome = "completed"
    natural_boundary = False
    latest_generation = restored
    measured_update_seconds = 0.0
    mx.reset_peak_memory()
    with path.open("x", buffering=1) as report:
        context_record = {
            **identity, **(session or {}), "start_update": start_update, "end_update": end_update,
            "optimizer_metadata": {"adamw_bias_correction": False},
            "dataset_prefix_sha256": [part.digest for part in parts],
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        }
        print(json.dumps(context_record), file=report)

        if phase == "broad-pretraining" and eval_documents:
            from cahokia.eval.restart import compare_restart, evaluator_identity, score_restart

            evaluator = evaluator_identity(context_record["source_commit"], context_record["source_dirty"], mx.__version__)

        def validate(label, *, outgoing=False):
            if not eval_documents:
                return
            record = {"evaluation": label, "update": completed}
            previous = None
            checkpoint_digest = None
            if latest_generation is not None and phase == "broad-pretraining" and (outgoing or label == "before"):
                from cahokia.eval.depth_review import file_digest

                checkpoint_digest = file_digest(latest_generation / "complete.json")
                if label == "before":
                    from cahokia.runtime.report import json_lines

                    for source in sorted(output.glob("*.jsonl"), reverse=True):
                        if source == path:
                            continue
                        records = json_lines(source)
                        header = next(records, {})
                        if state.get("attempt") and header.get("attempt") != state["attempt"]:
                            continue
                        for candidate in records:
                            if (candidate.get("evaluation") == "after"
                                    and candidate.get("restart_checkpoint_sha256") == checkpoint_digest):
                                previous = candidate
                        if previous is not None:
                            break
                record.update(score_restart(
                    model, dataset, context=context, documents=eval_documents, checkpoint=checkpoint_digest,
                    evaluator=evaluator,
                ))
                record["restart_event_id"] = f"{path.stem}:{label}"
                if label == "before" and previous is None:
                    record["restart_parity"] = "outgoing receipt unavailable"
            if "restart_documents" not in record:
                record.update(evaluate_language(model, dataset, context=context, depth=2, documents=eval_documents))
            print(json.dumps(record), file=report)
            print(json.dumps({key: value for key, value in record.items() if key != "restart_documents"}), flush=True)
            if previous is not None:
                try:
                    comparison = compare_restart(previous, record)
                except ValueError as error:
                    print(json.dumps({"restart_parity_error": str(error),
                                      "outgoing_event": previous["restart_event_id"],
                                      "restored_event": record["restart_event_id"]}), file=report)
                    raise
                print(json.dumps({"restart_parity": comparison}), file=report)

        validate("before")

        def checkpoint():
            nonlocal last_saved, last_checkpoint_at, latest_generation
            if checkpoint_root is None or completed == last_saved:
                return
            if admit_checkpoint is not None:
                admit_checkpoint()
            checkpoint_started = time.monotonic()
            generation = save_checkpoint(checkpoint_root, model, optimizer, {
                **identity, **(session or {}), "update": completed,
                "optimizer_metadata": context_record["optimizer_metadata"],
                "dataset_prefix_sha256": [part.digest for part in parts],
                "targets_seen": completed * targets_per_update,
                "next_source_cursor": 0 if repeat else completed * targets_per_update,
                "source_commit": context_record["source_commit"],
                "source_dirty": context_record["source_dirty"],
                "python": os.sys.version.split()[0], "ledger_path": "campaign.sqlite3",
            })
            receipt = {
                "checkpoint": str(generation), "seconds": time.monotonic() - checkpoint_started,
                "bytes": sum(file.stat().st_size for file in generation.iterdir()),
            }
            print(json.dumps(receipt), file=report)
            print(json.dumps(receipt), flush=True)
            latest_generation = generation
            last_saved = completed
            last_checkpoint_at = time.monotonic()

        with open_tokens(parts) as tokens:
            for index in range(start_update, end_update):
                if time.monotonic() - started >= time_budget:
                    if control is None:
                        raise RuntimeError("qualification exceeded its active time budget")
                    outcome = "paused"
                    natural_boundary = True
                    break
                action = control(None) if control is not None else None
                if action:
                    outcome = "stopped" if action == "stop" else "paused"
                    break
                depth = scheduled_depth(index, varying, standard_updates)
                if depth not in updates:
                    updates[depth] = build_update(model, optimizer, depth, rates)
                batch_start = time.monotonic()
                cursor = (0 if repeat else index) * targets_per_update
                batches = [read_batch(tokens, cursor + j * microbatch_targets, context, batch_size)
                           for j in range(accumulation)]
                data_seconds = time.monotonic() - batch_start
                fraction = min(1.0, (index + 1) / warmup_updates)
                loss, norm, seconds, profile = updates[depth](batches, fraction)
                completed = index + 1
                measured_update_seconds += seconds
                row = {
                    "update": index + 1, "useful_targets": targets_per_update, "depth": depth, "context": context,
                    "cursor": cursor, "lr_fraction": fraction, "loss": loss, "gradient_norm": norm,
                    "update_seconds": seconds, "data_seconds": data_seconds, **profile,
                    "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
                    "cache_bytes": mx.get_cache_memory(), "rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
                if guard is not None:
                    sample, reason = guard.sample(row["active_bytes"])
                    if sample is not None:
                        row["system"] = sample
                else:
                    reason = None
                print(json.dumps(row), file=report)
                print(json.dumps(row), flush=True)
                action = control(row) if control is not None else None
                if reason or action:
                    print(json.dumps({"boundary": completed, "reason": reason or action}), file=report)
                    outcome = "stopped" if action == "stop" else "paused"
                    break
                if checkpoint_interval is not None and time.monotonic() - last_checkpoint_at >= checkpoint_interval:
                    checkpoint()
                if validation_interval is not None and time.monotonic() - last_validation_at >= validation_interval:
                    validate("periodic")
                    last_validation_at = time.monotonic()
                if max(row["rss_high_water_bytes"], row["peak_bytes"]) > 11 * 1024**3:
                    if control is None:
                        raise RuntimeError("qualification exceeded its 11 GiB process memory target")
                    print(json.dumps({"boundary": completed, "reason": "MLX peak or process RSS over 11 GiB"}), file=report)
                    outcome = "paused"
                    break
                if max_update_seconds is not None and measured_update_seconds >= max_update_seconds:
                    break
        checkpoint()
        if outcome == "completed" or (natural_boundary and phase == "broad-pretraining"):
            validate("after", outgoing=phase == "broad-pretraining" and completed > start_update)
    if phase == "broad-pretraining" and outcome == "completed":
        outcome = "awaiting-corpus"
    return (path, outcome) if control is not None else path
