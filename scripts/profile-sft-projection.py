#!/usr/bin/env python3
"""Benchmark the tied SFT projection on one staged 8K training example."""

import argparse
import json
import statistics
import time
from pathlib import Path

from cahokia.campaign import artifact_home, compute_session


def profile(generation, dataset, *, depth, repeats):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from cahokia.config import ModelConfig
    from cahokia.data.chat import control_ids
    from cahokia.data.fineweb import sha256_file
    from cahokia.data.tokenizer import load_tokenizer
    from cahokia.model import Cahokia
    from cahokia.runtime.resources import ResourceGuard
    from cahokia.training.checkpoint import verify_generation
    from cahokia.training.instructions import microbatch, open_instructions

    home = artifact_home()
    guard = ResourceGuard(home)
    _, reason = guard.sample()
    if not mx.metal.is_available() or reason:
        raise RuntimeError(f"Metal admission failed: {reason or 'Metal unavailable'}")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024**3)
    tokenizer_path = home / "data" / "broad-v1" / "tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    examples, manifest = open_instructions(dataset, tokenizer_path)
    control = control_ids(tokenizer)
    example = next((row for row in examples if row.bucket == 8192 and control["tool_result"] in row.ids), None)
    if example is None:
        raise ValueError("stage an actual 8K assisted instruction before profiling")
    x, y, mask, count = microbatch(example, 8192)
    indices = [index for index, selected in enumerate(example.assistant[1:]) if selected]
    if count != len(indices) or not count or indices[-1] != len(example.ids) - 2:
        raise ValueError("shifted assistant targets must include the final end-turn token")
    left, right = example.ids.index(control["tool_result"]), example.ids.index(control["end_result"])
    if any(left - 1 <= index < right for index in indices):
        raise ValueError("external tool results overlap assistant targets")
    positions = mx.array(indices, dtype=mx.int32)
    selected_targets = mx.take(y, positions, axis=1)

    state = verify_generation(generation)
    if state["phase"] not in {"broad-pretraining", "context-continuation", "common-sft"}:
        raise ValueError("use a compatible base or common instruction checkpoint")
    if state["tokenizer_sha256"] != manifest["tokenizer_sha256"]:
        raise ValueError("instruction and checkpoint vocabularies differ")
    model = Cahokia(ModelConfig(**state["model"]))
    model.load_weights(str(generation / "model.safetensors"))
    mx.eval(model.state, x, y, mask, positions, selected_targets)

    def dense():
        logits = model(x, depth)
        loss = mx.fast.cross_entropy(logits, y)
        return mx.sum(mx.where(mask, loss, 0.0)) / count

    def gathered():
        states = model.hidden(x, depth)
        logits = model.logits(mx.take(states, positions, axis=1))
        return mx.sum(mx.fast.cross_entropy(logits, selected_targets)) / count

    kernels = {
        mode: mx.compile(nn.value_and_grad(model, loss), inputs=model.state)
        for mode, loss in (("dense", dense), ("gathered", gathered))
    }

    def observed(kernel):
        start = time.monotonic()
        value, gradients = kernel()
        mx.eval(value, gradients)
        seconds = time.monotonic() - start
        peak = mx.get_peak_memory()
        system, reason = guard.sample(mx.get_active_memory())
        if reason or peak > 11 * 1024**3:
            raise RuntimeError(reason or "SFT peak allocation exceeds the training boundary")
        return value, gradients, seconds, peak, system

    warmup = {}
    for mode, kernel in kernels.items():
        mx.reset_peak_memory()
        value, gradient, seconds, peak, _ = observed(kernel)
        warmup[mode] = {"seconds": seconds, "peak_mlx_bytes": peak}
        del value, gradient
        mx.clear_cache()

    timings = {"dense": [], "gathered": []}
    for iteration in range(repeats):
        order = tuple(kernels) if iteration % 2 == 0 else tuple(reversed(kernels))
        for mode in order:
            mx.reset_peak_memory()
            value, gradient, seconds, peak, system = observed(kernels[mode])
            timings[mode].append({"seconds": seconds, "peak_mlx_bytes": peak, "system": system})
            del value, gradient

    def gradient_difference(first, second):
        pairs = [(left.astype(mx.float32), right.astype(mx.float32))
                 for (_, left), (_, right) in zip(tree_flatten(first), tree_flatten(second), strict=True)]
        squared = mx.sum(mx.stack([mx.sum((a - b) ** 2) for a, b in pairs]))
        scale = mx.sum(mx.stack([mx.sum(a ** 2) for a, _ in pairs]))
        maximum = mx.max(mx.stack([mx.max(mx.abs(a - b)) for a, b in pairs]))
        mx.eval(squared, scale, maximum)
        return {"relative_l2": mx.sqrt(squared / mx.maximum(scale, 1e-30)).item(), "max_abs": maximum.item()}

    dense_value, dense_grad, _, _, _ = observed(kernels["dense"])
    gathered_value, gathered_grad, _, _, _ = observed(kernels["gathered"])
    loss = {"dense": dense_value.item(), "gathered": gathered_value.item()}
    metrics = {"all_parameters": gradient_difference(dense_grad, gathered_grad)}
    dense_embedding, gathered_embedding = dense_grad["embedding"], gathered_grad["embedding"]
    del dense_grad, gathered_grad
    states = mx.stop_gradient(model.hidden(x, depth))
    mx.eval(states)

    def output_embedding_loss(embedding, use_gather):
        inputs = mx.take(states, positions, axis=1) if use_gather else states
        logits = inputs @ embedding.astype(inputs.dtype).T
        losses = mx.fast.cross_entropy(logits, selected_targets if use_gather else y)
        return mx.sum(losses if use_gather else mx.where(mask, losses, 0.0)) / count

    outputs = []
    for use_gather in (False, True):
        value, output = mx.value_and_grad(lambda weight: output_embedding_loss(weight, use_gather))(model.embedding)
        mx.eval(value, output)
        outputs.append(output)
    metrics["tied_output_embedding"] = gradient_difference(outputs[0], outputs[1])
    metrics["input_embedding_contribution"] = gradient_difference(
        dense_embedding - outputs[0], gathered_embedding - outputs[1])
    return {
        "checkpoint_update": state["update"], "checkpoint_sha256": sha256_file(generation / "complete.json"),
        "manifest_sha256": sha256_file(dataset / "manifest.json"),
        "family": example.family, "depth": depth, "context": 8192, "input_tokens": len(example.ids) - 1,
        "assistant_targets": count, "loss": loss, "gradient_difference": metrics, "cold_passes": warmup,
        "median_seconds": {mode: statistics.median(row["seconds"] for row in group) for mode, group in timings.items()},
        "timings": timings, "mlx": mx.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--instructions", type=Path, default=artifact_home() / "data" / "instructions-v3")
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--repeats", type=int, choices=range(2, 9), default=4)
    args = parser.parse_args()
    with compute_session("sft-projection-qualification"):
        print(json.dumps(profile(args.checkpoint, args.instructions, depth=args.depth, repeats=args.repeats), indent=2))


if __name__ == "__main__":
    main()
