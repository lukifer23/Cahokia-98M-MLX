"""Restartable mixed-context continuation of a full broad checkpoint."""

import json
import math
import os
import resource
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime

import mlx.core as mx

from cahokia.campaign import artifact_home
from cahokia.config import ModelConfig
from cahokia.data.context import SEED, TARGETS_PER_UPDATE, context_plan, context_windows, planned_context
from cahokia.data.fineweb import sha256_file
from cahokia.data.stream import open_tokens, read_parts, validate_checkpoint_prefix
from cahokia.eval.depth_review import PROTOCOL as LANGUAGE_PANEL_PROTOCOL, freeze_panel
from cahokia.eval.language import evaluate_language
from cahokia.model import Cahokia
from cahokia.optim import optimizer_for
from cahokia.training import build_update, read_batch, scheduled_depth
from cahokia.training.checkpoint import restore_checkpoint, save_checkpoint, verify_generation

GIB = 1024**3
BUCKET_DEPTH_POLICY = "context-depth-by-bucket-v2"


def context_depth(policy, *, index, cursor, count, base_update, standard_updates):
    if policy is None:
        return scheduled_depth(base_update + index, True, standard_updates)
    if policy != BUCKET_DEPTH_POLICY:
        raise ValueError(f"unsupported context depth policy: {policy}")
    phase = max(0, base_update - standard_updates) % 20
    return scheduled_depth(phase + cursor // count, True, 0)


def validate_context_policy(state):
    if state.get("context_depth_policy") not in (None, BUCKET_DEPTH_POLICY):
        raise ValueError("unsupported context checkpoint depth policy")


def inventory(dataset, *, updates=None, maximum=8192, broad_targets=None):
    parts = read_parts(dataset)
    windows = context_windows(parts)
    domains = ["unclassified", *(row["domain"] for row in parts[0].manifest.get("sources", ()))]
    sizes = {}
    for size, pool in windows.items():
        by_domain = Counter()
        for doc in pool.documents:
            by_domain[domains[doc.source_cursor >> 56]] += (doc.length - 1) // size * size
        sizes[str(size)] = {"documents": len(pool.documents), "windows": len(pool),
                            "available_targets": len(pool) * size, "available_targets_by_domain": dict(by_domain)}
    result = {"corpus_parts": len(parts), "policy": SEED, "size": sizes}
    if updates is None:
        return result
    demand = Counter(planned_context(index, maximum) for index in range(updates))
    result["planned_updates"] = updates
    result["planned_targets"] = {str(size): demand[size] * TARGETS_PER_UPDATE for size in windows}
    result["missing_targets"] = {str(size): max(0, demand[size] * TARGETS_PER_UPDATE - len(pool) * size)
                                 for size, pool in windows.items()}
    if broad_targets is not None:
        if not 0 <= broad_targets < sum(part.manifest["splits"]["train"]["tokens"] for part in parts):
            raise ValueError("broad target cursor exceeds the verified corpus")
        repeated, scheduled = {}, {}
        for size, pool in windows.items():
            count = min(len(pool), demand[size] * TARGETS_PER_UPDATE // size)
            scheduled[str(size)] = count * size
            repeated[str(size)] = sum(max(0, min(size, broad_targets - pool.at(index))) for index in range(count))
        result["verified_scheduled_targets"] = scheduled
        result["targets_repeated_from_broad"] = repeated
    return result


def learning_fraction(index, total, cooldown):
    if not cooldown:
        return 1.0
    start = total - cooldown
    if index < start:
        return 1.0
    progress = (index + 1 - start) / cooldown
    return 0.1 + 0.9 * (1.0 + math.cos(math.pi * progress)) / 2.0


def continue_context(
    dataset, base, output, checkpoint_root, *, run, epochs_updates, maximum, cooldown_updates,
    time_budget, checkpoint_interval, resume, control, guard, admit_checkpoint, session=None,
):
    if not mx.metal.is_available():
        raise RuntimeError("context continuation requires Metal")
    mx.set_default_device(mx.gpu)
    _, reason = guard.sample()
    if reason:
        raise RuntimeError(f"resource admission: {reason}")
    mx.set_cache_limit(2 * GIB)
    parts = read_parts(dataset)
    windows = context_windows(parts)
    plan, _ = context_plan(windows, epochs_updates, maximum)
    base_state = verify_generation(base)
    if base_state["phase"] != "broad-pretraining" or base_state["recipe"] != "hybrid":
        raise ValueError("context continuation requires a broad hybrid Muon checkpoint")
    tokenizer = parts[0].manifest["sha256"]["tokenizer.json"]
    if base_state["dataset_sha256"] != parts[0].digest or base_state["tokenizer_sha256"] != tokenizer:
        raise ValueError("context corpus differs from the base corpus")
    validate_checkpoint_prefix(base_state, parts, base_state["context"] * base_state["accumulation"] * base_state.get("batch_size", 1))
    model = Cahokia(ModelConfig(**base_state["model"]))
    optimizer = optimizer_for(model, "hybrid", base_state["ns_steps"])
    rates = tuple(group.learning_rate.item() for group in optimizer.optimizers)
    identity = {
        "phase": "context-continuation", "recipe": "hybrid", "model": asdict(model.config), "mlx": mx.__version__,
        "ns_steps": base_state["ns_steps"], "base_rates": list(rates), "base_update": base_state["update"],
        "base_targets_seen": base_state["targets_seen"], "base_generation_sha256": sha256_file(base / "complete.json"),
        "tokenizer_sha256": tokenizer, "dataset_sha256": parts[0].digest,
        "dataset_prefix_sha256": [part.digest for part in parts], "context_window_policy": SEED,
        "max_context": maximum, "planned_updates": epochs_updates, "cooldown_updates": cooldown_updates,
    }
    if resume:
        _, state = restore_checkpoint(checkpoint_root, model, optimizer, identity, validate=validate_context_policy)
        depth_policy = state.get("context_depth_policy")
        completed = state["update"]
        if not 0 <= completed <= len(plan) or state["targets_seen"] != completed * TARGETS_PER_UPDATE:
            raise ValueError("context checkpoint schedule cursor differs")
    else:
        # Restore both tensors and moments from the broad stage and continue their step counters.
        # This base may be a named immutable archive rather than a rolling directory.
        from mlx.utils import tree_flatten, tree_unflatten

        weights = mx.load(str(base / "optimizer.safetensors"))
        spec = {key: (value.shape, value.dtype) for key, value in tree_flatten(optimizer.state)}
        if {key: (value.shape, value.dtype) for key, value in weights.items()} != spec:
            raise ValueError("base optimizer tensor schema differs")
        model.load_weights(str(base / "model.safetensors"))
        optimizer.state = tree_unflatten(list(weights.items()))
        depth_policy = BUCKET_DEPTH_POLICY
        completed = 0
    if depth_policy is not None:
        identity["context_depth_policy"] = depth_policy
    panel_path = artifact_home() / "private" / "language-depth" / f"{LANGUAGE_PANEL_PROTOCOL}.json"
    panel, documents = freeze_panel(dataset, panel_path)
    selected = [documents[document_id] for document_id in panel["subset"]]
    mx.eval(model.state, optimizer.state)
    mx.reset_peak_memory()
    first = last_saved = completed
    started = last_save = last_eval = time.monotonic()
    outcome = "completed"
    kernels = {}
    report = output / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}-hybrid.jsonl"
    prior = Counter()
    for length, _, count in plan[:completed]:
        prior[length] += length * count

    with report.open("x", buffering=1) as log, open_tokens(parts) as tokens:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
        print(json.dumps({**identity, **(session or {}), "start_update": first, "end_update": len(plan),
                          "source_commit": source_commit, "source_dirty": dirty}), file=log)

        def checkpoint():
            nonlocal last_saved, last_save
            if completed == last_saved:
                return
            admit_checkpoint()
            began = time.monotonic()
            generation = save_checkpoint(checkpoint_root, model, optimizer, {
                **identity, **(session or {}), "update": completed, "targets_seen": completed * TARGETS_PER_UPDATE,
                "targets_by_context": dict(prior), "global_optimizer_update": base_state["update"] + completed,
                "source_commit": source_commit, "source_dirty": dirty, "ledger_path": "campaign.sqlite3",
            })
            record = {"checkpoint": str(generation), "seconds": time.monotonic() - began,
                      "bytes": sum(file.stat().st_size for file in generation.iterdir())}
            print(json.dumps(record), file=log)
            print(json.dumps(record), flush=True)
            last_saved = completed
            last_save = time.monotonic()

        def heldout(label):
            widths = (1024, maximum) if maximum > 1024 and prior[maximum] else (1024,)
            for width in widths:
                scores = evaluate_language(model, dataset, context=width, depth=2, documents=len(selected),
                                           selection=selected)
                row = {"evaluation": label, "update": completed, "context": width,
                       "language_panel": "balanced-subset", "panel_fingerprint": panel["fingerprint"], **scores}
                print(json.dumps(row), file=log)
                print(json.dumps(row), flush=True)

        heldout("before")
        for index in range(first, len(plan)):
            action = control(None)
            if action or time.monotonic() - started >= time_budget:
                outcome = "stopped" if action == "stop" else "paused"
                break
            length, cursor, count = plan[index]
            if cooldown_updates and index == len(plan) - cooldown_updates and completed > 0:
                from cahokia.training.milestones import pin_checkpoint

                checkpoint()
                archive = artifact_home() / "milestones" / run
                if not (archive / "pre-cooldown").is_dir():
                    print(json.dumps({"pin": pin_checkpoint(checkpoint_root, archive, "pre-cooldown",
                                                           update=completed)}), file=log)

            depth = context_depth(depth_policy, index=index, cursor=cursor, count=count,
                                  base_update=base_state["update"],
                                  standard_updates=base_state["schedule"].get("standard_updates", 250))
            if depth not in kernels:
                kernels[depth] = build_update(model, optimizer, depth, rates)
            data_started = time.monotonic()
            positions = [windows[length].at(cursor + j) for j in range(count)]
            micro = [read_batch(tokens, position, length) for position in positions]
            repeated = sum(max(0, min(length, base_state["targets_seen"] - position)) for position in positions)
            data_seconds = time.monotonic() - data_started
            fraction = learning_fraction(index, len(plan), cooldown_updates)
            loss, norm, seconds, profile = kernels[depth](micro, fraction)
            completed += 1
            prior[length] += length * count
            row = {
                "update": completed, "cursor": cursor, "context": length, "depth": depth,
                "useful_targets": length * count, "repeated_broad_targets": repeated, "loss": loss, "gradient_norm": norm,
                "data_seconds": data_seconds, "update_seconds": seconds, **profile, "lr_fraction": fraction,
                "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
                "cache_bytes": mx.get_cache_memory(), "rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            sample, reason = guard.sample(row["active_bytes"])
            if sample is not None:
                row["system"] = sample
            if row["peak_bytes"] > 11 * GIB or row["rss_high_water_bytes"] > 11 * GIB:
                reason = "long-context memory boundary"
            print(json.dumps(row), file=log)
            print(json.dumps(row), flush=True)
            action = control(row)
            if reason or action:
                print(json.dumps({"boundary": completed, "reason": reason or action}), file=log)
                outcome = "stopped" if action == "stop" else "paused"
                break
            if time.monotonic() - last_save >= checkpoint_interval:
                checkpoint()
            if time.monotonic() - last_eval >= 1800:
                heldout("periodic")
                last_eval = time.monotonic()
        checkpoint()
        if outcome == "completed":
            heldout("after")
    return report, outcome
