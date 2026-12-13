"""Read-only checkpoint review of the actual managed Cahokia II model on Metal."""

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from cahokia.campaign import artifact_home, compute_session, utc_now
from cahokia.compute.program import DIGEST, ProgramEngine
from cahokia.data.context import II_SIZES, ii_windows
from cahokia.data.stream import ii_registration, open_tokens, read_parts
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.depth_review import PROTOCOL, compare_depths, file_digest, freeze_panel
from cahokia.eval.language import mixture_nll, score_documents, summarize_language
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.runtime.supervisor import status


def context_profile(model, parts, maximum, depth, guard, emit, check):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from cahokia.training import read_batch
    from cahokia.training.long_document import document_objective, validate_document_path

    windows = ii_windows(parts, maximum)
    # A training-only single document. Keep the same starting position across lengths.
    start = windows[maximum].at(0)
    loss = document_objective(model, depth)
    gradient = mx.compile(nn.value_and_grad(model, loss), inputs=model.state, outputs=model.state)
    with open_tokens(parts) as tokens:
        for length in II_SIZES:
            if length > maximum:
                break
            check()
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


def check_curriculum(model, state, base, tokenizer, engine, depths, emit, check):
    """Read the next canonical and writer-return batches at their actual parent, without stepping."""
    from cahokia.data.events import BATCH, batch
    from cahokia.data.ii_mix import START, mixed_batch
    from cahokia.eval.ii_recurrence import event_losses
    from cahokia.runtime.ii_transition import DIGEST, MANIFEST, successor
    from cahokia.training.ii import predicted_returns

    if file_digest(base / "complete.json") != MANIFEST or state["state_digest"] != DIGEST:
        raise ValueError("curriculum qualification requires the day-one parent")
    successor(state, Path(__file__).resolve().parents[1] / "src/cahokia")
    for offset in (START, START + BATCH):
        group = mixed_batch(offset, tokenizer, engine)
        original = batch(tokenizer, engine, group.cases)
        predicted = bool((offset // BATCH) % 2)
        for depth in depths:
            inputs = predicted_returns(model, depth, original, group.cases, engine) if predicted else original
            losses = event_losses(model, depth, inputs)
            emit({"curriculum": dict(cursor=offset, predicted=predicted, depth=depth, longest=group.longest,
                                     calls=sum(bool(c.program) for c in group.cases), **losses)})
            check()


def review(args, emit, deadline):
    # Import MLX only under the campaign lock. Even --help must work during training.
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from cahokia.eval.ii import evaluate_events
    from cahokia.model.ii import CahokiaII
    from cahokia.optim import optimizer_for
    from cahokia.runtime.ii22 import check_sources
    from cahokia.training.checkpoint import GENERATION, verify_generation
    from cahokia.training.ii import RUN, state_digest, validate_cursor
    from cahokia.training.long_document import ContinuationConfig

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
    if args.verify_outgoing and args.events and args.events != state.get("event_examples"):
        raise ValueError("outgoing protocol requires the checkpoint event count")
    if state["phase"] not in ("ii-broad", "ii-context") or state["module_sha256"] != DIGEST:
        raise ValueError("incompatible checkpoint")
    if state["phase"] == "ii-broad":
        validate_cursor(state)
    root_source = Path(__file__).resolve().parents[1] / "src/cahokia"
    if state["phase"] == "ii-broad":
        check_sources(base, state, root_source)
    else:
        bound = {**state["base_sources"], **state["context_sources"]}
        if not bound or any(file_digest(root_source / k) != digest for k, digest in bound.items()):
            raise ValueError("checkpoint-bound source changed")
    parts = read_parts(dataset)
    if state["tokenizer_sha256"] != file_digest(dataset / "tokenizer.json") or state["mlx"] != mx.__version__:
        raise ValueError("tokenizer or MLX revision changed")
    if state["phase"] == "ii-broad":
        ii_registration(state, parts)
    elif state["dataset_prefix_sha256"] != [p.digest for p in parts]:
        raise ValueError("registered corpus changed")
    config = ContinuationConfig(**{**state["model"], "context_limit": max(state["model"]["context_limit"],
                                                                          args.maximum or 0)})
    model = CahokiaII(config)
    if state.get("delta_size")==16:
        model.set_delta_size(16)
    optimizer = optimizer_for(model, "hybrid", state["ns_steps"])
    model.load_weights(str(base / "model.safetensors"))
    moments = mx.load(str(base / "optimizer.safetensors"))
    optimizer.state = tree_unflatten(list(moments.items()))
    if state_digest(model, optimizer) != state["state_digest"]:
        raise ArithmeticError("restored tensor digest differs")
    emit({"update": state["update"], "targets": state["targets_seen"], "checkpoint": file_digest(base / "complete.json"),
          "representation": state.get("representation", "twos"),
          "pin": args.pin, "mlx": mx.__version__, "tokenizer": state["tokenizer_sha256"],
          "delta_sha256": file_digest(root_source / "model/delta.py"),
          "source": state["source_commit"], "state": state["state_digest"],
          "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
          "evaluation_source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
          "review_sha256": file_digest(Path(__file__)), "utc": utc_now()})
    last_check = time.monotonic()

    def check():
        nonlocal last_check
        if time.monotonic() >= deadline:
            raise RuntimeError("insufficient campaign time for further scoring")
        if mx.get_peak_memory() > 11 * GIB:
            raise RuntimeError("review exceeded peak memory allowance")
        if time.monotonic() - last_check > 10:
            _, reason = guard.sample(mx.get_active_memory())
            if reason:
                raise RuntimeError(reason)
            last_check = time.monotonic()

    check()
    standard_events = None
    if args.language or args.messages:
        panel, documents = freeze_panel(dataset, home / "private" / "language-depth" / f"{PROTOCOL}.json")
    if args.language:
        paired = {}
        rows = list(documents[key] for key in panel["full"])
        for depth in args.depth:
            scored = []
            for doc in score_documents(model, dataset, context=1024, depth=depth, documents=rows, check_loss=True):
                scored.append(doc)
                check()
            error = max(abs(x["reference_loss_nats"] - x["loss_nats"]) / x["targets"] for x in scored)
            if error > 1e-4:
                raise ArithmeticError("independent scoring disagreement")
            metrics = summarize_language(scored)
            paired[depth] = [dict(document_id=k, **r) for k, r in zip(panel["full"], scored, strict=True)]
            subset = summarize_language([r for key, r in zip(panel["full"], scored, strict=True) if key in panel["subset"]])
            emit({"language": metrics, "depth": depth, "subset": subset, "mixture_nll": mixture_nll(metrics),
                  "panel": panel["fingerprint"], "max_reference_delta": error, "documents": paired[depth]})
            if depth == 2:
                standard_language = metrics
            check()
        if len(paired) == 3:
            emit({"paired_depth": compare_depths(paired)})
    if args.readout or args.events or any(getattr(args, key) for key in EVENT_REVIEWS):
        from cahokia.compute.decimal import DecimalEngine, VERSION as decimal
        engine = DecimalEngine() if state.get("representation") == decimal else ProgramEngine()
        tokenizer = load_tokenizer(dataset / "tokenizer.json")
    if args.readout:
        from cahokia.eval.ii_readout import measure
        from cahokia.eval.ii_readout_panel import PIN
        if (file_digest(base / "complete.json") != PIN or state["update"] != 76804
                or state["representation"] != decimal or subprocess.check_output(["git", "status", "--porcelain"])):
            raise ValueError("requires clean ii-2h readout")
        measure(model, optimizer, tokenizer, engine, check, emit, args.readout)
    if args.curriculum:
        check_curriculum(model, state, base, tokenizer, engine, args.depth, emit, check)
    if args.events:
        for depth in args.depth:
            events = evaluate_events(model, tokenizer, engine, depth=depth, count=args.events)
            emit({"events": events, "depth": depth})
            if depth == 2:
                standard_events = events
            check()
    if args.verify_outgoing:
        from cahokia.eval.ii_diagnostics import verify_outgoing
        from cahokia.runtime.report import summarize
        emit({"outgoing_parity": verify_outgoing(summarize(RUN), state, standard_language, standard_events)})
    if args.diagnostics:
        from cahokia.eval.ii_diagnostics import diagnose, transitions
        from cahokia.eval.ii_recurrence import recurrence
        previous = None
        for depth in args.depth:
            result = diagnose(model, tokenizer, engine, depth, check)
            if previous is not None:
                emit({"depth_transition": transitions(previous["cases"], result["cases"]),
                      "from_depth": previous["depth"], "to_depth": depth})
            emit({"diagnostics": result})
            emit({"recurrence": recurrence(model, tokenizer, engine, depth, check)})
            check()
            previous = result
    if args.temporal:
        from cahokia.eval.temporal import evaluate
        for depth in args.depth:
            emit({"temporal": evaluate(model, tokenizer, engine, depth, check)})
    if args.transfer:
        from cahokia.eval.ii_transfer import evaluate as transfer
        for depth in args.depth:
            emit({"transfer": transfer(model, tokenizer, engine, depth, check)})
    if args.probes:
        from cahokia.eval.ii_probes import evaluate as probes
        for depth in args.depth:
            emit({"probes": probes(model, tokenizer, engine, depth, check)})
    if args.messages:
        from cahokia.eval.ii_message import evaluate as messages
        for depth in args.depth:
            emit({"messages": messages(model, dataset, panel, documents, tokenizer, engine, depth, check)})
    if args.crossed or args.signal or args.resolution:
        from cahokia.eval import ii_crossed, ii_signal
        for key, measure in (("crossed", ii_crossed.evaluate), ("signal", ii_signal.objective_signal),
                             ("resolution", ii_signal.resolution)):
            if getattr(args, key):
                for depth in args.depth:
                    check()
                    emit({key: measure(model, tokenizer, engine, depth, check)})
                    check()
    if args.places:
        from cahokia.eval.ii_places import score
        for depth in args.depth:
            emit({"places": score(model, tokenizer, engine, depth, check)})
    if args.execution:
        from cahokia.eval.ii_signal import execution_profile
        for depth in args.depth:
            emit({"execution_profile": execution_profile(model, tokenizer, engine, depth, check)})
    if args.supplement:
        from cahokia.eval import ii_supplement, ii_support
        target = home / "milestones" / RUN / "ii-2h"
        endpoint = verify_generation(target)
        validate_cursor(endpoint)
        check_sources(target, endpoint, root_source)
        if (endpoint["refinement_window"] != "c" or endpoint["tokenizer_sha256"] != state["tokenizer_sha256"]
                or endpoint["dataset_prefix_sha256"] != state["dataset_prefix_sha256"]):
            raise ValueError("unexpected two-hour support identity")
        support = ii_support.reconstruct(tokenizer, endpoint["next_event_cursor"], check)
        emit({"supplement": ii_supplement.measure(model, tokenizer, engine, state, check, support)})
    if args.numerics:
        from cahokia.eval.ii_numerics import numerics
        for depth in args.depth:
            emit({"numerics": numerics(model, parts, tokenizer, engine, depth, check)})
    if args.maximum:
        for depth in args.depth:
            context_profile(model, parts, args.maximum, depth, guard, emit, check)
    if state_digest(model, optimizer) != state["state_digest"]:
        raise ArithmeticError("review changed the live state")
    emit({"unchanged": True, "utc": utc_now()})


EVENT_REVIEWS = ("curriculum", "diagnostics", "temporal", "transfer", "numerics", "probes", "messages",
                 "crossed", "signal", "resolution", "places", "execution")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", help="review a retained milestone instead of the latest generation")
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), nargs="+")
    parser.add_argument("--maximum", type=int, choices=II_SIZES)
    parser.add_argument("--events", type=int, default=0)
    parser.add_argument("--language", action="store_true")
    parser.add_argument("--verify-outgoing", action="store_true", help="require a matching timed Standard exit")
    parser.add_argument("--diagnostics", action="store_true", help="separate autonomous and supplied-return conditions")
    parser.add_argument("--temporal", action="store_true", help="score matched development scenarios")
    parser.add_argument("--transfer", action="store_true", help="score matched program edits and implicit constants")
    parser.add_argument("--probes", action="store_true", help="frozen binding and in-range numerical controls")
    parser.add_argument("--messages", action="store_true", help="compare native, zero and channel-permuted messages")
    parser.add_argument("--crossed", action="store_true", help="clock availability, operand range and return controls")
    parser.add_argument("--places", action="store_true", help="new decompositions and return transport")
    parser.add_argument("--signal", action="store_true", help="matched development gradients without an update")
    parser.add_argument("--resolution", action="store_true", help="one-second differences through the native forward")
    parser.add_argument("--curriculum", action="store_true", help="differentiate two mixed batches on broad-24h")
    parser.add_argument("--execution", action="store_true", help="profile supplied marker and counterfactual returns")
    parser.add_argument("--supplement", action="store_true", help="Standard action and numerical audit at II.1 review")
    parser.add_argument("--numerics", action="store_true", help="compare gradients, resets and cached tool positions")
    parser.add_argument("--readout", choices=("gain", "gradients", "cache", "stability", "candidate", "timing", "polarity"), help="isolated, time-limited II.2 diagnostic")
    args = parser.parse_args(argv)
    if args.readout and (args.pin != "ii-2h" or args.depth or args.maximum or args.events or args.language
                         or any(getattr(args, k) for k in EVENT_REVIEWS)):
        parser.error("--readout requires only --pin ii-2h")
    full = bool(args.readout) or any(getattr(args, key) for key in EVENT_REVIEWS)
    if args.depth is None:
        args.depth = [1, 2, 3] if full else [2]
    if args.supplement and (args.depth != [2] or args.pin not in ("ii-pre-refinement", "ii-2h")
                            or not args.execution or not args.language or args.events != 32):
        parser.error("--supplement requires the parent or ii-2h, --depth 2 --language --events 32 --execution")
    if args.curriculum and args.pin != "broad-24h":
        parser.error("--curriculum requires --pin broad-24h")
    if args.pin is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.pin):
        parser.error("invalid milestone name")
    if args.verify_outgoing and (not args.language or 2 not in args.depth):
        parser.error("--verify-outgoing requires --language including Standard")
    if (not (args.maximum or args.language or args.events > 0 or full)
            or args.events < 0 or args.depth != sorted(set(args.depth))):
        parser.error("select a review")
    return args


def main():
    args = parse_args()
    phase = "ii22-diagnostic" if args.readout else "ii-checkpoint-review"
    receipt = {}
    with compute_session(phase, receipt=receipt) as remaining:
        started = time.monotonic()
        if args.readout:
            from cahokia.campaign import previous_phase_seconds
            remaining = min(remaining, 1800-previous_phase_seconds(phase))
            if remaining < 150:
                raise RuntimeError("insufficient II.2 review allowance")
        deadline = started + remaining - 60
        directory = artifact_home() / "runs" / "ii-reviews"
        directory.mkdir(exist_ok=True)
        with (directory / f"{time.time_ns()}-{os.getpid()}.jsonl").open("x", buffering=1) as log:
            def emit(row):
                line = json.dumps(row, allow_nan=False)
                print(line, file=log)
                # Keep raw generated answers and decoded programs in the local receipt only.
                if "readout" in row:
                    return
                private = next((key for key in ("diagnostics", "transfer", "places", "supplement") if key in row), None)
                if private:
                    print(json.dumps({"recorded": private, "depth": row[private]["depth"]}), flush=True)
                else:
                    print(line, flush=True)
            if args.readout:
                emit(dict(readout_session=receipt, mode=args.readout))
            review(args, emit, deadline)


if __name__ == "__main__":
    main()
