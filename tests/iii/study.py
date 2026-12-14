"""Recount only public generated panels. Can also run against the original III checkout."""

import argparse
from collections import Counter
import json
from time import monotonic

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.program import INITIAL
from cahokia.iii.batch import event_batch, operands
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.protocol import panel, metadata, Review, VERSION
from tests.iii.support import tokenizer


def resolved(engine, event):
    """Use the actual Wasmtime trace, independently of the admission classifier."""
    if not event.program:
        return ()
    xs = operands(event)
    output = engine.run(event.program, xs)
    if output.status != "ok" or str(output.value) != event.answer:
        raise ArithmeticError("execution changed")
    regs = list(xs) + [None] * (32 - len(xs)) + list(INITIAL)
    values = []
    for i, ((code, a, b), result) in enumerate(zip(event.program, output.trace, strict=True)):
        if code != 1:
            values.append((code, regs[a], regs[b]))
        regs[32 + i] = result
    return values


def unordered(keys):
    return {tuple(sorted((a, b))) for _, a, b in keys}


def census(config, tokens, stage, batches):
    if type(batches) is not int or not 1 <= batches <= 1024:
        raise ValueError("bounded public census only")
    engine = DecimalEngine()
    counts = Counter()
    seen = set()
    visible = Counter()
    lengths = Counter()
    peak_retries = 0
    end = []
    for i in range(batches):
        batch = event_batch(config, tokens, engine, stage, i)
        counts.update(batch.exposure())
        peak_retries = max(peak_retries, sum(batch.retries.values()))
        end.append(batch.identity)
        for row in batch.examples:
            event = row.event
            if event.family in ("echo", "copy"):
                lengths[f"{event.family}/{len(event.answer.lstrip('-'))}"] += 1
            if event.required:
                visible[event.family] += 1
            seen.update(resolved(engine, event))
    retried = sum(v for k, v in counts.items() if k.startswith("replaced/"))
    accepted = counts["rows"] // 4
    work = dict(
        stage=stage,
        batches=batches,
        identity=fingerprint(end),
        exposure={
            k: counts[k]
            for k in ("rows", "assistant", "returns", "routing", "calls", "places", "fields")
        },
        positive_calls_by_family=visible,
        widths=lengths,
        accepted=accepted,
        rejected=retried,
        yield_fraction=accepted / (accepted + retried),
        max_rejected_in_one_batch=peak_retries,
        operations=len(seen),
    )
    held = {}
    for split in ("development", "transfer"):
        tests = panel(config, tokens, engine, Review(split=split))
        action = [s for s in tests if s.family == "action"]
        keys = [
            set(resolved(engine, e)[0] for s in action for e in s.events if e.member in members)
            for members in (("use0",), ("use0", "use1"))
        ]
        out = dict(
            roots=len(tests),
            presentations=sum(len(s.requests) for s in tests),
            ordered=fingerprint([metadata(s) for s in tests]),
            action_pairs=len(unordered(keys[0])),
            pair_collisions=len(unordered(keys[0]) & unordered(seen)),
            primary_operation_collisions=len(keys[0] & seen),
            operation_collisions=len(keys[1] & seen),
        )
        # Equal numerical outputs do not identify the selected action or opcode.
        out["equal_answers"] = {}
        for family, left, right in (
            ("action", "get0", "use0"),
            ("edit", "base", "edit"),
            ("register", "base", "edit"),
            ("time", "before", "after"),
            ("integrated", "before", "after"),
        ):
            groups = [{e.member: e.answer for e in p.events} for p in tests if p.family == family]
            out["equal_answers"][family] = sum(g[left] == g[right] for g in groups)
        for family in ("echo", "copy"):
            rows = [s.events[s.requests[0][0]] for s in tests if s.family == family]
            out[family] = dict(
                widths=Counter(len(r.answer.lstrip("-")) for r in rows),
                cross=Counter(
                    f"{int(int(r.answer)<0)}/{int(70000<=abs(int(r.answer))<80000)}" for r in rows
                ),
            )
        held[split] = out
    return dict(protocol=VERSION, training=work, panels=held)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--stage", type=int, choices=range(4), required=True)
    args.add_argument("--batches", type=int, default=16)
    opts = args.parse_args()
    start = monotonic()
    data = census(Config.load(), tokenizer(), opts.stage, opts.batches)
    print(json.dumps(dict(data, seconds=monotonic() - start), sort_keys=True, indent=2))
