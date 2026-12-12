#!/usr/bin/env python3
"""Replay an unchanged broad recipe in memory for a bounded performance check."""

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path

from cahokia.campaign import STORAGE_CAP_GIB, artifact_home, compute_session


def packed_swiglu_inputs(x, positive, up):
    import mlx.core as mx

    joined = mx.concatenate((positive.astype(x.dtype), up.astype(x.dtype)), axis=0)
    return mx.split(x @ joined.T, 2, axis=-1)


def replay(args, trace):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from cahokia.cli import GIB, storage_plan
    from cahokia.config import ModelConfig
    from cahokia.data.stream import open_tokens, read_parts, validate_checkpoint_prefix
    from cahokia.eval.language import evaluate_language
    from cahokia.model import Block, Cahokia
    from cahokia.optim import optimizer_for
    from cahokia.runtime.resources import ResourceGuard
    from cahokia.training import build_update, read_batch, scheduled_depth
    from cahokia.training.checkpoint import verify_generation

    home = artifact_home()
    if trace is not None:
        plan = storage_plan(home, Path(__file__).resolve().parents[1], STORAGE_CAP_GIB * GIB, 15 * GIB, 3 * GIB)
        if not plan["fits"]:
            raise RuntimeError("Metal capture needs additional project disk headroom")
    if not mx.metal.is_available():
        raise RuntimeError("broad replay requires MLX Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    guard = ResourceGuard(home)
    _, reason = guard.sample()
    if reason:
        raise RuntimeError(f"profile resource admission: {reason}")

    generation = args.checkpoint.resolve(strict=True)
    state = verify_generation(generation)
    if state["phase"] != "broad-pretraining" or state["repeat"]:
        raise ValueError("select a non-repeating broad-pretraining checkpoint")
    parts = read_parts(home / "data" / "broad-v1")
    context, accumulation = state["context"], state["accumulation"]
    batch = state.get("batch_size", 1)
    micro_targets = context * batch
    targets = micro_targets * accumulation
    validate_checkpoint_prefix(state, parts, targets)
    schedule = state["schedule"]
    start = state["update"]
    if start < schedule["standard_updates"]:
        raise ValueError("profile requires a checkpoint after the Standard warmup")
    model_class = Cahokia
    if args.projection_mode == "packed-swiglu":
        import mlx.nn as nn

        class PackedBlock(Block):
            def feed_forward(self, x):
                positive, up = packed_swiglu_inputs(x, self.positive.weight, self.up.weight)
                return self.down(nn.silu(positive) * up)

        class PackedReplay(Cahokia):
            _block_type = PackedBlock

        model_class = PackedReplay
    model = model_class(ModelConfig(**state["model"]))
    optimizer = optimizer_for(model, state["recipe"], state["ns_steps"])
    weights = mx.load(str(generation / "model.safetensors"))
    moments = mx.load(str(generation / "optimizer.safetensors"))
    for actual, template in ((weights, model.trainable_parameters()), (moments, optimizer.state)):
        expected = {key: (value.shape, value.dtype) for key, value in tree_flatten(template)}
        if {key: (value.shape, value.dtype) for key, value in actual.items()} != expected:
            raise ValueError("checkpoint tensor schema differs")
    model.load_weights(list(weights.items()))
    optimizer.state = tree_unflatten(list(moments.items()))
    mx.eval(model.state, optimizer.state)
    rates = tuple(schedule["base_rates"])
    kernels = {depth: build_update(model, optimizer, depth, rates) for depth in (1, 2, 3)}
    begin_capture = next(index for index in range(start + 40, start + 60)
                         if scheduled_depth(index, True, schedule["standard_updates"]) == args.depth)
    end = begin_capture + 1 if trace is not None else start + 40
    if end * targets >= sum(part.manifest["splits"]["train"]["tokens"] for part in parts):
        raise ValueError("insufficient verified tokens for the replay window")
    mx.reset_peak_memory()
    samples = []
    validation = None
    with open_tokens(parts) as tokens:
        for index in range(start, end):
            depth = scheduled_depth(index, True, schedule["standard_updates"])
            read_start = time.monotonic()
            batches = [read_batch(tokens, index * targets + offset * micro_targets, context, batch)
                       for offset in range(accumulation)]
            data_seconds = time.monotonic() - read_start
            lr_fraction = min(1.0, (index + 1) / schedule["warmup_updates"])
            capture = trace is not None and index == begin_capture
            if capture:
                trace.parent.mkdir(mode=0o700, exist_ok=True)
                mx.metal.start_capture(str(trace))
            try:
                loss, norm, seconds, details = kernels[depth](batches, lr_fraction)
            finally:
                if capture:
                    mx.metal.stop_capture()
            samples.append({"update": index + 1, "depth": depth, "cursor": index * targets, "lr_fraction": lr_fraction,
                            "loss": loss, "gradient_norm": norm, "seconds": seconds, "data_seconds": data_seconds,
                            "captured": capture, **details})
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB:
                raise RuntimeError(f"profile stopped after update {index + 1}: {reason or 'MLX peak allocation'}")
            if index + 1 == start + 40:
                validation = evaluate_language(model, parts[0].path, context=context, depth=2, documents=72)
    if trace is not None and not trace.exists():
        raise RuntimeError("Metal capture did not produce a trace")
    warm = [sample for sample in samples[20:40] if not sample["captured"]]
    return {"checkpoint_update": start, "checkpoint_sha256": hashlib.sha256((generation / "complete.json").read_bytes()).hexdigest(),
            "projection_mode": args.projection_mode, "context": context, "accumulation": accumulation,
            "batch_size": batch, "dataset_prefix_sha256": [part.digest for part in parts],
            "tokenizer_sha256": state["tokenizer_sha256"], "mlx": mx.__version__,
            "targets_per_update": targets, "mlx_peak_bytes": mx.get_peak_memory(), "trace": str(trace) if trace else None,
            "validation_after_update": start + 40, "validation_at_standard_depth": validation,
            "median_warm_update_seconds": statistics.median(item["seconds"] for item in warm),
            "warm_useful_targets_per_second": len(warm) * targets / sum(item["seconds"] + item["data_seconds"] for item in warm),
            "updates": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="one verified rolling or pinned checkpoint")
    parser.add_argument("--trace", help="optional new trace name under local campaign profiles")
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--projection-mode", choices=("reference", "packed-swiglu"), default="reference",
                        help="opt in to one fused-projection experiment for the disposable replay")
    args = parser.parse_args()
    trace = None
    if args.trace:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.trace):
            parser.error("use a simple trace name")
        if os.environ.get("MTL_CAPTURE_ENABLED") != "1":
            parser.error("start this command with MTL_CAPTURE_ENABLED=1 to capture a trace")
        trace = artifact_home() / "profiles" / f"{args.trace}.gputrace"
        if trace.exists():
            parser.error("the trace already exists")
    try:
        with compute_session("broad-profiling"):
            report = replay(args, trace)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"profile stopped: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
