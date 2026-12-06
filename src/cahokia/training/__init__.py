import json
import struct
import math
import mmap
import os
import resource
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from cahokia.data.fineweb import sha256_file, verify_dataset
from cahokia.model import Cahokia
from cahokia.optim import optimizer_for
from cahokia.training.checkpoint import restore_checkpoint, save_checkpoint


def build_update(model, optimizer, depth, rates):
    def loss(tokens, targets):
        return mx.mean(mx.fast.cross_entropy(model(tokens, depth), targets))

    value_and_grad = nn.value_and_grad(model, loss)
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
        for x, y in batches:
            value, current = gradient(x, y)
            gradients = current if gradients is None else tree_map(mx.add, gradients, current)
            loss_total = value if loss_total is None else loss_total + value
            mx.eval(gradients, loss_total)
        count = len(batches)
        if count > 1:
            gradients = tree_map(lambda leaf: leaf / count, gradients)
        squared = [mx.sum(leaf.astype(mx.float32) ** 2) for _, leaf in tree_flatten(gradients)]
        norm = mx.sqrt(mx.sum(mx.stack(squared)))
        mean = loss_total / count
        mx.eval(mean, norm)
        value, grad_norm = mean.item(), norm.item()
        if not math.isfinite(value) or not math.isfinite(grad_norm) or grad_norm == 0:
            raise ArithmeticError(f"unusable update signal: loss={value}, gradient norm={grad_norm}")
        apply_update(gradients, mx.array(lr_fraction, dtype=mx.float32), norm)
        mx.eval(model.state, optimizer.state)
        return value, grad_norm, time.monotonic() - start

    return update


def read_batch(tokens, start, length):
    packed = tokens[2 * start:2 * (start + length + 1)]
    if len(packed) != 2 * (length + 1):
        raise ValueError("qualification cursor exceeds source tokens")
    ids = struct.unpack(f"<{length + 1}H", packed)
    return mx.array([ids[:-1]], dtype=mx.int32), mx.array([ids[1:]], dtype=mx.int32)


def qualify(
    dataset, output, *, recipe, context, steps, accumulation, repeat, ns_steps, time_budget,
    checkpoint_root=None, resume=False,
):
    if not mx.metal.is_available():
        raise RuntimeError("qualification requires Metal")
    mx.set_default_device(mx.gpu)
    manifest = verify_dataset(dataset)
    input_tokens = manifest["splits"]["train"]["tokens"]
    output.mkdir(parents=True, exist_ok=True)
    depth = 2
    model = Cahokia()
    optimizer = optimizer_for(model, recipe, ns_steps)
    rates = tuple(group.learning_rate.item() for group in optimizer.optimizers)
    identity = {
        "recipe": recipe, "context": context, "accumulation": accumulation, "repeat": repeat,
        "depth": depth, "ns_steps": ns_steps, "mlx": mx.__version__,
        "model": asdict(model.config), "dataset_sha256": sha256_file(dataset / "manifest.json"),
        "tokenizer_sha256": manifest["sha256"]["tokenizer.json"], "phase": "qualification",
        "schedule": {"warmup_updates": 5, "depth": depth, "base_rates": list(rates)},
    }
    start_update = 0
    if resume:
        restored, state = restore_checkpoint(checkpoint_root, model, optimizer, identity)
        start_update = state["update"]
        print(json.dumps({"restored": str(restored), "update": start_update}), flush=True)
    elif checkpoint_root is not None and checkpoint_root.exists():
        raise FileExistsError(f"checkpoint run already exists: {checkpoint_root}")
    if (1 if repeat else start_update + steps) * accumulation * context >= input_tokens:
        raise ValueError("qualification does not wrap the corpus")
    mx.eval(model.state, optimizer.state)
    update = build_update(model, optimizer, depth, rates)
    path = output / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}-{recipe}.jsonl"
    started = time.monotonic()
    mx.reset_peak_memory()
    with path.open("x", buffering=1) as report, (dataset / "train.uint16").open("rb") as handle:
        context_record = {
            **identity, "start_update": start_update, "steps": steps,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        }
        print(json.dumps(context_record), file=report)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as tokens:
            for index in range(start_update, start_update + steps):
                if time.monotonic() - started >= time_budget:
                    raise RuntimeError("qualification exceeded its active time budget")
                batch_start = time.monotonic()
                cursor = (0 if repeat else index) * accumulation * context
                batches = [read_batch(tokens, cursor + j * context, context) for j in range(accumulation)]
                data_seconds = time.monotonic() - batch_start
                fraction = min(1.0, (index + 1) / 5)
                loss, norm, seconds = update(batches, fraction)
                row = {
                    "update": index + 1, "useful_targets": accumulation * context, "depth": depth,
                    "cursor": cursor, "lr_fraction": fraction, "loss": loss, "gradient_norm": norm,
                    "update_seconds": seconds, "data_seconds": data_seconds,
                    "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
                    "cache_bytes": mx.get_cache_memory(), "rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
                print(json.dumps(row), file=report)
                print(json.dumps(row), flush=True)
                if row["rss_high_water_bytes"] > 11 * 1024**3:
                    raise RuntimeError("qualification exceeded its 11 GiB process memory target")
    if checkpoint_root is not None:
        checkpoint_started = time.monotonic()
        generation = save_checkpoint(checkpoint_root, model, optimizer, {
            **identity, "update": start_update + steps,
            "targets_seen": (start_update + steps) * accumulation * context,
            "next_source_cursor": 0 if repeat else (start_update + steps) * accumulation * context,
            "source_commit": context_record["source_commit"],
            "source_dirty": context_record["source_dirty"],
            "python": os.sys.version.split()[0],
            "ledger_path": "campaign.sqlite3",
        })
        receipt = {
            "checkpoint": str(generation), "seconds": time.monotonic() - checkpoint_started,
            "bytes": sum(file.stat().st_size for file in generation.iterdir()),
        }
        with path.open("a") as report:
            print(json.dumps(receipt), file=report)
        print(json.dumps(receipt), flush=True)
    return path
