"""Exercise the real graphs without fitting a pilot. Production owns every optimizer step."""

from dataclasses import replace
import gc
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.iii.config import DOC, fingerprint
from . import instruction
from .retention import retain
from .campaign import session, home, GIB, put
from .checkpoint import exact
from .corpus import Corpus, verify_corpus, work, NATURAL
from .inference import Runtime, Options
from .language import measure
from .material import verify_material, event_batch
from .model import Assembly
from .optimize import Hybrid, validate
from .schedule import Work, Cursor, bucket, event_depth
from .training import device, memory, prepare, Stepper


def long_example(corpus, start=80):
    for i in range(start, corpus.receipt["order"]["batches"]):
        name, offset, depth = work(i)
        k = offset * NATURAL
        if (
            depth == 3
            and k >= NATURAL
            and not (corpus.pages[name][k - NATURAL : k + 1024] == DOC).any()
        ):
            return i
    raise ValueError("no eligible long document")


def profile(owner):
    def tick():
        if owner.tick(memory(), training=True):
            raise InterruptedError(owner.pause)

    host = device()
    corpus = Corpus(verify_corpus(tick))
    material = verify_material(tick, corpus.receipt["identity"])
    schedule = instruction.plan(corpus, tick)
    retained = retain(corpus.tokenizer, material, tick)
    print("retention reservation", retained["identity"], flush=True)
    model = Assembly()
    opt = Hybrid(model)
    mx.eval(model.state, opt.state)
    before = dict(tree_flatten(model.trainable_parameters()))
    base = dict(tree_flatten(opt.state))
    stepper = Stepper(model, opt)
    out = []

    def sample(item, examples=None):
        mx.reset_peak_memory()
        data = prepare(corpus, item, examples=examples)
        start = time.monotonic()
        g, n, record = stepper.gradients(data, tick)
        elapsed = time.monotonic() - start
        peak = memory()
        record.update(
            stream=item.stream,
            depth=item.depth,
            index=item.index,
            context=item.context,
            prefix=item.prefix,
            work=data.identity,
            seconds=elapsed,
            peak=peak,
        )
        out.append(record)
        print(
            item,
            "gradient",
            record["preclip"],
            "seconds",
            round(elapsed, 3),
            "peak",
            peak,
            flush=True,
        )
        assert n.item() > 0
        if item.stream == "text":
            assert "decoder" not in record["gradients"]
        if item.stream == "event":
            assert (
                record["gradients"]["answer.gain"] > 0 and record["gradients"]["answer.output"] == 0
            )
            assert all(
                record["gradients"][key] > 0
                for key in ("binding", "reader", "decoder", "memory", "action", "answer.route")
            )
        del g, n
        tick()
        return record

    text_index = long_example(corpus)
    capacity = 1024
    for length in (1024, 2048, 4096, 8192):
        if length >= 4096:
            gc.collect()
            mx.clear_cache()
            tick()
            # A measured warning is sufficient reason not to schedule a larger backward pass.
            if out[-1]["peak"] >= 6 * GIB or owner.resources.last.memory_free_percent < 35:
                break
        text = Work("text", 3, text_index, 3, length)
        row = sample(text)
        if row["peak"] > 8 * GIB:
            break
        capacity = length
        if length in (1024, 2048):
            sample(text)
    gc.collect()
    mx.clear_cache()
    for phase, length in ((0, 128), (1, 256), (2, 512), (3, 1024)):
        index = next(
            i
            for i in range(material["events"][phase])
            if bucket(phase, i) == length
            and event_depth(phase, i) == (1 if phase == 0 else 3)
            and any(r.program for r in event_batch(phase, i))
        )
        item = Work("event", phase, index, event_depth(phase, index), length)
        sample(item)
        if length in (128, 256):
            sample(item)
        if phase == 1:
            extra = sample(replace(item, prefix=True))
            assert extra["counts"]["prefix_action"] >= extra["counts"]["calls"]
    # A real eighth label must participate in loss and backward propagation.
    if not any(x["counts"].get("eighth", 0) > 0 for x in out):
        i = next(
            i
            for i in range(material["events"][0])
            if any(len(r.program) == 8 for r in event_batch(0, i))
        )
        sample(Work("event", 0, i, event_depth(0, i), bucket(0, i)))
    i = next(i for i, (_, context, n) in enumerate(schedule["units"]) if context == 1024 and n == 2)
    sample(Work("instruction", 5, i, 3, 1024), instruction.batch(schedule, i))
    exact(before, dict(tree_flatten(model.trainable_parameters())))
    exact(base, dict(tree_flatten(opt.state)))
    validate(opt, Cursor().clocks)

    runtime = Runtime(model, corpus.tokenizer, tick=tick)
    examples = event_batch(0, 0)
    calls = [r for r in examples if r.program]
    if not calls:
        raise ValueError("missing initial writer labels")
    # These are plumbing tests on ordinary training inputs at initialization.
    # No calibration or evaluation panels enter this procedure.
    q = [r.request for r in calls[:2]]
    opts = Options(max_new=3)
    forced = runtime.generate(q, opts, mode="marker", teachers=[r.program for r in calls[:2]])
    for r in forced:
        assert r.called and r.program and r.execution is not None and r.diagnostics
    for modified in (
        opts,
        replace(opts, depth=1, comparison=False),
        replace(opts, depth=3, temporal=False, carry=False),
    ):
        reply = runtime.generate(q, modified)
        assert all(r.tokens and r.called == bool(r.program) for r in reply)
    from collections import Counter
    from .assessment import assess, calibrate
    from .material import build_world
    from .worlds import FAMILIES

    def training_inputs(tag):
        result = []
        for i, family in enumerate(FAMILIES):
            cases, _ = build_world(
                corpus.tokenizer,
                runtime.engine,
                "train",
                (tag, i),
                family,
                2,
                256,
                set(),
                Counter(),
            )
            result.extend((i, j, c) for j, c in enumerate(cases))
        return result

    policy = calibrate(runtime, training_inputs("engineering-calibration"))
    metrics, traces = assess(
        runtime, training_inputs("engineering-pipeline"), policy, controls=True, maximum=3
    )
    assert metrics["reader"]["verified"]["faithful"]["total"] > 0
    assert all(r["source"] == "auto" for r in traces["autonomous"])
    print("same-request scoring and controls exercised on training templates", flush=True)
    initial = measure(model, corpus, tick)
    result = dict(
        host=host,
        material=material["identity"],
        corpus=corpus.receipt["identity"],
        instruction=schedule["identity"],
        familiar=retained["identity"],
        revision=owner.rev,
        capacity=capacity,
        inventory=model.config.model.summary(),
        gradients=out,
        initial=initial,
        clocks=Cursor().clocks,
        peak=owner.peak,
    )
    put(home() / "engineering.json", dict(result, identity=fingerprint(result)))
    owner.show(state="graphs verified", capacity=capacity, tests=len(out), peak_bytes=owner.peak)
    print("native graph checks passed", capacity, owner.peak, initial["bpb"], flush=True)


if __name__ == "__main__":
    with session("graph-qualification", reserve=32 * 3600, seconds=3600) as session_owner:
        profile(session_owner)
