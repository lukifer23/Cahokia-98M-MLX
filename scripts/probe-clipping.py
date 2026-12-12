"""One-step matched interventions on saved hybrid states. No checkpoint writes."""
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from cahokia.campaign import artifact_home, compute_session
from cahokia.data.fineweb import sha256_file
from cahokia.data.stream import open_tokens, read_parts, validate_checkpoint_prefix
from cahokia.model import Cahokia
from cahokia.optim import is_internal_matrix, optimizer_for
from cahokia.runtime.report import json_lines
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.training import build_update, read_batch, scheduled_depth
from cahokia.training.checkpoint import verify_generation


def group(name):
    if name == "embedding":
        return "embedding"
    if is_internal_matrix(name, None):
        return "shared" if name.startswith(("blocks.5.", "blocks.6.")) else "other_matrices"
    return "gates" if name.endswith(".gate") else "scales"


def compare(old, clipped, uncapped):
    totals = defaultdict(list)
    for name, weight in old.items():
        a, b = clipped[name] - weight, uncapped[name] - weight
        totals[group(name)].append(mx.stack([mx.sum(x) for x in (weight * weight, a * a, b * b, a * b,
                                                                   (a - b) ** 2)]))
    result = {}
    for key, rows in totals.items():
        w, a, b, dot, diff = mx.sum(mx.stack(rows), axis=0).tolist()
        result[key] = dict(weight_norm=math.sqrt(w), step_over_weight=math.sqrt(a / w),
                           clipped_over_uncapped=math.sqrt(a / b), cosine=dot / math.sqrt(a * b),
                           relative_difference=math.sqrt(diff / b))
    return result


def replay(path, parts, tokens, original):
    state = verify_generation(path)
    update = state["update"]
    validate_checkpoint_prefix(state, parts, 4096)
    depth = scheduled_depth(update, True, 250)
    if (state["recipe"], state["ns_steps"], state["context"], state["accumulation"],
            original["cursor"], original["depth"], original["lr_fraction"]) != (
            "hybrid", 3, 1024, 4, update * 4096, depth, 1):
        raise ValueError("not a matching broad hybrid update")
    batches = [read_batch(tokens, update * 4096 + j * 1024, 1024) for j in range(4)]
    model = Cahokia()
    optimizer = optimizer_for(model, "hybrid", ns_steps=3)
    weights = mx.load(str(path / "model.safetensors"))
    moments = mx.load(str(path / "optimizer.safetensors"))
    rates = state["schedule"]["base_rates"]
    for values, template in ((weights, model.trainable_parameters()), (moments, optimizer.state)):
        if {k: (v.shape, v.dtype) for k, v in values.items()} != {
                k: (v.shape, v.dtype) for k, v in tree_flatten(template)}:
            raise ValueError("tensor schema mismatch")
    mx.eval(weights, moments)
    model.load_weights(list(weights.items()))
    optimizer.state = tree_unflatten(list(moments.items()))
    actual = build_update(model, optimizer, depth, rates)
    loss, norm, _, profile = actual(batches, 1.)
    if max(abs(loss - original["loss"]), abs(norm - original["gradient_norm"])) > 1e-6:
        raise ValueError("replay differs from logged signal")
    clipped = dict(tree_flatten(model.trainable_parameters()))
    model.load_weights(list(weights.items()))
    optimizer.state = tree_unflatten(list(moments.items()))

    def objective(x, y):
        return mx.mean(mx.fast.cross_entropy(model(x, depth), y))

    gradient = mx.compile(nn.value_and_grad(model, objective), inputs=model.state, outputs=model.state)
    grad = None
    for batch in batches:
        value, current = gradient(*batch)
        grad = current if grad is None else tree_map(mx.add, grad, current)
        mx.eval(value, grad)
    grad = tree_map(lambda x: x / 4, grad)
    # First require the independent gradient path to reproduce the production step.
    outputs = []
    for factor in (profile["clip_scale"], 1.):
        model.load_weights(list(weights.items()))
        optimizer.state = tree_unflatten(list(moments.items()))
        # MultiOptimizer.state replaces the inner dicts, so bind compilation
        # to the restored objects separately on each arm.
        states = [model.state, optimizer.state]

        def apply(g, fraction, multiplier):
            for opt, rate in zip(optimizer.optimizers, rates, strict=True):
                opt.learning_rate = fraction * rate
            optimizer.update(model, tree_map(lambda x: x * multiplier, g))

        step = mx.compile(apply, inputs=states, outputs=states)
        step(grad, mx.array(1.), mx.array(factor))
        mx.eval(model.state, optimizer.state)
        outputs.append(dict(tree_flatten(model.trainable_parameters())))
    control = compare(weights, clipped, outputs[0])
    if max(r["relative_difference"] for r in control.values()) > 1e-5:
        raise ValueError(f"independent step differs from production: {control}")
    return dict(checkpoint_sha256=sha256_file(path / "complete.json"), update=update + 1, loss=loss,
                depth=depth, gradient_norm=norm, multiplier=profile["clip_scale"],
                control_max_relative_difference=max(r["relative_difference"] for r in control.values()),
                groups=compare(weights, clipped, outputs[1]))


def main(allowance):
    home = artifact_home()
    start = time.monotonic()
    guard = ResourceGuard(home, interval=0)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    mx.reset_peak_memory()
    parts = read_parts(home / "data/broad-v1")
    paths = [home / "milestones/broad-first" / name for name in ("day-one", "pre-update-86267")]
    # This optional rolling generation expires after the next publication.
    paths.extend(sorted((home / "checkpoints/managed-broad-first").glob("u000000088601-*")))
    results = []
    with open_tokens(parts) as tokens:
        for path in paths:
            _, reason = guard.sample(mx.get_active_memory())
            if reason or time.monotonic() - start > allowance - 20:
                raise RuntimeError(reason or "probe time limit")
            update = json.loads((path / "state.json").read_text())["update"]
            matches = []
            for log in (home / "runs/managed/broad-first").glob("*.jsonl"):
                events = json_lines(log)
                if next(events)["start_update"] == update:
                    matches.append(next(row for row in events if "gradient_norm" in row))
            if len(matches) != 1:
                raise ValueError("ambiguous first step")
            results.append(replay(path, parts, tokens, matches[0]))
            if mx.get_peak_memory() > 11 * GIB:
                raise RuntimeError("probe memory limit")
    print(json.dumps(dict(probe_sha256=sha256_file(Path(__file__)), results=results,
                          elapsed_seconds=time.monotonic() - start, peak_bytes=mx.get_peak_memory()),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    with compute_session("clipping-replay") as remaining:
        main(min(remaining, 120))
