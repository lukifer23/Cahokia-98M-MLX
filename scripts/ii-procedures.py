"""CPU-only aggregate audit. No checkpoint reads, MLX imports or reserved examples."""

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.integers import VERSION, strict_literals
from cahokia.compute.program import ProgramEngine, literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import SCHEMA, event
from cahokia.data.procedural import VERSION as CANDIDATE, example
from cahokia.data.tokenizer import encode_text, load_tokenizer
from cahokia.eval.temporal import identity, shortcuts


def support(values):
    return max(Counter(values).values(), default=0)


def group_summary(rows):
    tapes = [case.program for case, _ in rows if case.program]
    values = [int(c.answer) for c, _ in rows if c.answer.lstrip("-").isdigit()]
    return {
        "examples": len(rows), "calls": len(tapes), "distinct_programs": len(set(tapes)),
        "modal_tape_matches": support(tapes),
        "modal_op_sequence": support([tuple(op for op, _, _ in tape) for tape in tapes]),
        "modal_first_source": support([tape[0][1] for tape in tapes]),
        "modal_answer": support([case.answer for case, _ in rows]),
        "answer_in_prompt": sum(c.answer in map(str, strict_literals(c.text)) for c, _ in rows),
        "negative": sum(x < 0 for x in values), "zero": values.count(0),
        "max_length": max(n for _, n in rows),
        "median_length": statistics.median(n for _, n in rows),
        "program_length": dict(sorted(Counter(map(len, tapes)).items())),
    }


def audit(split, count, tokenizer, engine):
    groups = defaultdict(list)
    rows = []
    prompts, unique = set(), set()
    fingerprint = hashlib.sha256()
    matched = rejected = 0
    for i in range(count):
        if split == "candidate":
            generated = example(i, tokenizer, engine)
            case, length = generated.case, generated.length
            if i % 2:
                prior = rows[-1][0]
                rejected += generated.rejected
                if case.family in ("validity", "dispatch"):
                    if (case.text != prior.text or case.clock.elapsed == prior.clock.elapsed
                            or case.clock.utc != prior.clock.utc or case.clock.event != prior.clock.event):
                        raise ArithmeticError("unmatched candidate temporal pair")
                    matched += 1
        else:
            case = event(split, i)
            length = len(user_prompt_ids(tokenizer, case.text)) + int(bool(case.program)) + len(
                encode_text(tokenizer, case.answer))
        inputs = strict_literals(case.text)
        if inputs != literals(case.text) or length > 128:
            raise ValueError(f"operand or row mismatch at {split}/{i}")
        if case.program:
            result = engine.run(case.program, inputs)
            if result.status != "ok" or str(result.value) != case.answer:
                raise ArithmeticError(f"invalid execution at {split}/{i}")
        prompts.add(case.text)
        unique.add(case)
        fingerprint.update(json.dumps(asdict(case), sort_keys=True, separators=(",", ":")).encode())
        rows.append((case, length))
        groups[case.family].append(rows[-1])

    train, test = rows[:count//2], rows[count//2:]
    report = {
        "sha256": fingerprint.hexdigest(), "count": count, "distinct_prompts": len(prompts),
        "duplicate_events": count - len(unique), "rejected_pairs": rejected, "temporal_pairs": matched,
        "families": {k: group_summary(v) for k, v in sorted(groups.items())},
        "call_shortcut_test_n": len(test),
    }
    # Fit majority call flags only on the first half. Never condition a classifier
    # on answer length, tape length, availability of a target, or the evaluation label.
    for kind in ("majority", "family", "length", "literals"):
        def feature(case):
            if kind == "family":
                return case.family
            if kind == "length":
                return len(user_prompt_ids(tokenizer, case.text))
            if kind == "literals":
                return len(strict_literals(case.text))
            return None
        votes = Counter()
        for c, _ in train:
            votes[feature(c)] += 1 if c.program else -1
        report[f"{kind}_call_hits"] = sum((votes[feature(c)] > 0) == bool(c.program) for c, _ in test)
    if split != "candidate":
        clocks, expiry = (groups[k] for k in ("clock", "expired"))
        report["clock_availability_hits"] = sum(
            c.answer == ("unknown" if c.clock.elapsed is None else "yes") for c, _ in clocks[:4])
        report["clock_threshold_hits"] = sum(c.answer == (
            "unknown" if c.clock.elapsed is None else "yes" if strict_literals(c.text)[0] >= 300 else "no"
        ) for c, _ in clocks)
        report["expiry_threshold_hits"] = sum(c.program[0][1] == (
            1 if strict_literals(c.text)[0] >= 300 else 2) for c, _ in expiry)
        report["binding_last_literal_hits"] = sum(
            str(strict_literals(c.text)[-1]) == c.answer for c, _ in groups["binding"])
    return report, prompts


def mixture_audit(count, tokenizer, engine):
    """Qualify an absolute interval of the proposed continuation. No exposure is credited."""
    from cahokia.data.events import BATCH
    from cahokia.data.ii_mix import START, VERSION, mixed_batch
    from cahokia.eval import ii_transfer, temporal

    if count < 1:
        raise ValueError("expected positive batch count")
    panels = [event("development", i) for i in range(8192)]
    panels.extend(c for scenario in temporal.scenarios() for c in scenario.variants.values())
    panels.extend(c for group in ii_transfer.scenarios() for c in group.values())
    development = {tuple(user_prompt_ids(tokenizer, c.text)) for c in panels}
    used, prompts, programs, opcodes = set(), set(), set(), set()
    fingerprint = hashlib.sha256()
    attempts = calls = longest = 0
    buckets = defaultdict(Counter)
    for i in range(count):
        group = mixed_batch(START + BATCH*i, tokenizer, engine)
        attempts += group.rejected_pairs
        longest = max(longest, group.longest)
        for j, case in enumerate(group.cases):
            ids = tuple(user_prompt_ids(tokenizer, case.text))
            if ids in development:
                raise ValueError("training prompt matches a development prompt")
            values = strict_literals(case.text)
            label = ("retained" if j < 8 else "crossed" if j < 12 else "paired")
            bucket = buckets[label]
            bucket["rows"] += 1
            bucket["calls"] += int(bool(case.program))
            if case.program:
                result = engine.run(case.program, values)
                if result.status != "ok" or str(result.value) != case.answer:
                    raise ArithmeticError("procedural reference mismatch")
                calls += 1
                programs.add(case.program)
                opcodes.add(tuple(p[0] for p in case.program))
            prompts.add(ids)
            used.add((ids, tuple(case.clock.features())))
            fingerprint.update(json.dumps([asdict(case), ids, encode_text(tokenizer, case.answer)],
                                          sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    return dict(version=VERSION, start=START, batches=count, examples=count*BATCH,
                distinct_prompts=len(prompts), distinct_inputs=len(used), development_prompts=len(development),
                overlap=0, verified_calls=calls, programs=len(programs), opcode_sequences=len(opcodes),
                rejected_candidate_pairs=attempts, longest=longest, groups=buckets, sha256=fingerprint.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--mixed-batches", type=int, help="audit continuation batches from the day-one boundary")
    selection.add_argument("--refinement", type=int, help="audit II.1 from the absolute intervention boundary")
    selection.add_argument("--availability", action="store_true", help="offline unregistered candidate only")
    args = parser.parse_args()
    path = artifact_home() / "data/broad-v1/tokenizer.json"
    tokenizer, engine = load_tokenizer(path), ProgramEngine()
    if args.availability or args.refinement is not None:
        from cahokia.eval import ii_candidate, ii_crossed, ii_probes, ii_transfer, temporal
        from cahokia.eval.ii_diagnostics import result_probes
        panels = [event("development", i) for i in range(8192)]
        panels.extend(c for group in temporal.scenarios() for c in group.variants.values())
        panels.extend(c for group in ii_transfer.scenarios() for c in group.values())
        panels.extend(result_probes())
        for factory in (ii_probes.bindings, ii_crossed.rotations):
            panels.extend(c for _, c in factory())
        panels.extend(c for _, _, group in ii_probes.numbers() for c in group)
        for factory in (ii_crossed.crossed, ii_crossed.contrasts, ii_crossed.development_batches):
            panels.extend(c for _, group in factory() for c in group)
        if args.refinement is not None:
            from cahokia.eval.ii_places import transfer
            panels.extend(c for _, pair in transfer() for c in pair)
        forbidden = {tuple(user_prompt_ids(tokenizer, c.text)) for c in panels}
        if args.refinement is not None:
            from cahokia.eval.ii_places_audit import audit as refined_audit
            results = refined_audit(tokenizer, forbidden, args.refinement)
        else:
            results = ii_candidate.audit(tokenizer, engine, forbidden)
        results["tokenizer"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif args.mixed_batches is not None:
        results = mixture_audit(args.mixed_batches, tokenizer, engine)
        results["tokenizer"] = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        results = {"tokenizer": hashlib.sha256(path.read_bytes()).hexdigest(), "parser": VERSION,
                   "original": SCHEMA, "proposal": CANDIDATE, "temporal": identity(tokenizer, engine),
                   "baselines": shortcuts()}
        seen = set()
        for split in ("train", "development", "candidate"):
            results[split], prompts = audit(split, 8192, tokenizer, engine)
            results[split]["prompt_overlap_with_prior_splits"] = len(prompts & seen)
            seen.update(prompts)
    output = json.dumps(results, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
