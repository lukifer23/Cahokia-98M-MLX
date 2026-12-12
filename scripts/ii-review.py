"""Read-only checkpoint review of the actual managed Cahokia II model on Metal."""

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from cahokia.campaign import artifact_home, compute_session, utc_now
from cahokia.compute.program import DIGEST, ProgramEngine
from cahokia.data.context import II_SIZES, ii_windows
from cahokia.data.stream import open_tokens, read_parts
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.depth_review import PROTOCOL, file_digest, freeze_panel
from cahokia.eval.ii import evaluate_events
from cahokia.eval.language import mixture_nll, score_documents, summarize_language
from cahokia.model.ii import CahokiaII
from cahokia.optim import optimizer_for
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.runtime.supervisor import status
from cahokia.training import read_batch
from cahokia.training.checkpoint import GENERATION, verify_generation
from cahokia.training.ii import RUN, state_digest, validate_cursor
from cahokia.training.long_document import ContinuationConfig, document_objective, validate_document_path


def context_profile(model, parts, maximum, depth, guard, emit):
    windows = ii_windows(parts, maximum)
    # A training-only single document. Keep the same starting position across lengths.
    start = windows[maximum].at(0)
    loss = document_objective(model, depth)
    gradient = mx.compile(nn.value_and_grad(model, loss), inputs=model.state, outputs=model.state)
    with open_tokens(parts) as tokens:
        for length in II_SIZES:
            if length > maximum:
                break
            x, y = read_batch(tokens, start, length)
            if mx.any(x[:, 1:] == 0).item():
                raise ArithmeticError("cross-document measurement")
            if length == 1024:
                relative = validate_document_path(model, x, depth)
                emit({"depth": depth, "document_path_relative_rms": relative})
            mx.eval(x, y)
            mx.clear_cache()
            mx.reset_peak_memory()
            start_time = time.monotonic()
            value, gradients = gradient(x, y)
            norm = mx.sqrt(sum(mx.sum(leaf.astype(mx.float32)**2) for _, leaf in tree_flatten(gradients)))
            mx.eval(value, norm)
            duration = time.monotonic() - start_time
            if not math.isfinite(value.item()) or not 0 < norm.item() < math.inf:
                raise ArithmeticError("invalid document loss or gradient")
            peak = mx.get_peak_memory()
            sample, reason = guard.sample(mx.get_active_memory())
            emit({"depth": depth, "length": length, "nll": value.item(), "gradient_norm": norm.item(),
                  "forward_backward_seconds": duration, "peak_bytes": peak, "system": sample})
            del gradients, norm, value
            if reason or peak > 11 * GIB:
                raise RuntimeError(reason or "long-document memory threshold")


def review(args, emit):
    home = artifact_home()
    if status(RUN)["worker_lock_held"] or not mx.metal.is_available():
        raise RuntimeError("review needs exclusive access to the local Metal device")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    guard = ResourceGuard(home, interval=0, power_telemetry_only=True)
    _, reason = guard.sample()
    if reason:
        raise RuntimeError(reason)
    dataset = home / "data" / "broad-v1"
    root = home / "checkpoints" / ("managed-" + RUN)
    if args.pin:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.pin):
            raise ValueError("invalid milestone name")
        base = home / "milestones" / RUN / args.pin
    else:
        latest = (root / "latest").read_text().strip()
        if not GENERATION.fullmatch(latest):
            raise ValueError("invalid generation path")
        base = root / latest
    state = verify_generation(base)
    if state["phase"] not in ("ii-broad", "ii-context") or state["module_sha256"] != DIGEST:
        raise ValueError("incompatible checkpoint")
    if state["phase"] == "ii-broad":
        validate_cursor(state)
    parts = read_parts(dataset)
    if state["dataset_prefix_sha256"] != [p.digest for p in parts]:
        raise ValueError("registered corpus changed")
    config = ContinuationConfig(**{**state["model"], "context_limit": max(state["model"]["context_limit"],
                                                                          args.maximum or 0)})
    model = CahokiaII(config)
    optimizer = optimizer_for(model, "hybrid", state["ns_steps"])
    model.load_weights(str(base / "model.safetensors"))
    moments = mx.load(str(base / "optimizer.safetensors"))
    optimizer.state = tree_unflatten(list(moments.items()))
    if state_digest(model, optimizer) != state["state_digest"]:
        raise ArithmeticError("restored tensor digest differs")
    emit({"update": state["update"], "targets": state["targets_seen"], "checkpoint": file_digest(base / "complete.json"),
          "source": state["source_commit"], "state": state["state_digest"],
          "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
          "evaluation_source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
          "review_sha256": file_digest(Path(__file__)), "utc": utc_now()})
    if args.language:
        panel, documents = freeze_panel(dataset, home / "private" / "language-depth" / f"{PROTOCOL}.json")
        rows = list(documents[key] for key in panel["full"])
        for depth in args.depth:
            scored = list(score_documents(model, dataset, context=1024, depth=depth, documents=rows, check_loss=True))
            error = max(abs(x["reference_loss_nats"] - x["loss_nats"]) / x["targets"] for x in scored)
            if error > 1e-4:
                raise ArithmeticError("independent scoring disagreement")
            metrics = summarize_language(scored)
            subset = summarize_language([r for key, r in zip(panel["full"], scored, strict=True) if key in panel["subset"]])
            emit({"language": metrics, "depth": depth, "subset": subset, "mixture_nll": mixture_nll(metrics),
                  "panel": panel["fingerprint"], "max_reference_delta": error})
    if args.events:
        engine = ProgramEngine()
        tokenizer = load_tokenizer(dataset / "tokenizer.json")
        for depth in args.depth:
            emit({"events": evaluate_events(model, tokenizer, engine, depth=depth, count=args.events), "depth": depth})
    if args.maximum:
        for depth in args.depth:
            context_profile(model, parts, args.maximum, depth, guard, emit)
    if state_digest(model, optimizer) != state["state_digest"]:
        raise ArithmeticError("review changed the live state")
    emit({"unchanged": True, "utc": utc_now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", help="review a retained milestone instead of the latest generation")
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), nargs="+", default=[2])
    parser.add_argument("--maximum", type=int, choices=II_SIZES)
    parser.add_argument("--events", type=int, default=0)
    parser.add_argument("--language", action="store_true")
    args = parser.parse_args()
    if not (args.maximum or args.language or args.events > 0) or args.events < 0:
        parser.error("select a review")
    with compute_session("ii-checkpoint-review"):
        directory = artifact_home() / "runs" / "ii-reviews"
        directory.mkdir(exist_ok=True)
        with (directory / f"{time.time_ns()}-{os.getpid()}.jsonl").open("x", buffering=1) as log:
            def emit(row):
                line = json.dumps(row, allow_nan=False)
                print(line, file=log)
                print(line, flush=True)
            review(args, emit)


if __name__ == "__main__":
    main()
