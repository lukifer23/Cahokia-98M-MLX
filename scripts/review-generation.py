"""Export greedy performance on two complete development panels without response text or case IDs."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from cahokia.config import DEPTHS
from cahokia.eval.analysis import load_results
from cahokia.eval.challenge import ANSWER_BUDGET, V2_PROTOCOL, V2_VARIANTS
from cahokia.eval.depth_review import file_digest
from cahokia.eval.panel import ANSWER_GENERATION_BUDGET


def read_development(path):
    header, records = load_results(path)
    expected = dict(split="development", context_filter=0, case_limit=None, expected_prompts=96,
                    tool_condition="off", max_new_tokens=ANSWER_GENERATION_BUDGET, decoding="greedy")
    if any(header[k] != v for k, v in expected.items()) or any(context for _, context, _ in records):
        raise ValueError("expected complete unaided short development panel")
    return header["panel_sha256"], header, records


def read_edit(path):
    with path.open() as source:
        header = json.loads(next(source))
        lines = [json.loads(line) for line in source]
    if header["protocol"] != V2_PROTOCOL or lines.pop()["record"] != "summary":
        raise ValueError("expected completed v2 development challenge")
    rows = [r for r in lines if r["record"] == "answer"]
    records = {(r["pair"], r["variant"], r["depth"]): r for r in rows}
    pairs = {r["pair"] for r in rows}
    expected = {(p, v, d) for p in pairs for v in V2_VARIANTS for d in DEPTHS}
    if len(pairs) != 24 or len(rows) != len(expected) or set(records) != expected:
        raise ValueError("incomplete v2 coverage")
    return header["manifest_sha256"], header, records


def measurements(records, depth, budget):
    group = [r for (_, _, d), r in records.items() if d == depth]
    if len(group) != 96 or any(r["tool_calls"] or r["external_result_tokens"] or
                               not 1 <= r["generated_tokens"] <= budget for r in group):
        raise ValueError("inconsistent generation conditions")
    counts = {k: sum(int(r["scores"][k]) for r in group) for k in ("format", "decision", "evidence", "exact")}
    repeats = [r["repeated_token_trigram_fraction"] for r in group]
    decode_time = sum(r["latency_seconds"] - r["first_token_seconds"] for r in group if r["generated_tokens"] > 1)
    total = sum(r["latency_seconds"] for r in group)
    prefill = sum(r["prefill_seconds"] for r in group)
    if not all(math.isfinite(v) and v > 0 for v in (total, prefill)):
        raise ValueError("invalid latency")
    return dict(depth=depth, prompts=len(group), **counts, terminated=sum(r["terminated"] for r in group),
                mean_repeat_fraction=statistics.mean(repeats) if None not in repeats else None,
                total_seconds=total, seconds_per_exact=total / counts["exact"] if counts["exact"] else None,
                median_first_token_ms=1000 * statistics.median(r["first_token_seconds"] for r in group),
                prefill_tokens_per_second=sum(r["prompt_tokens"] for r in group) / prefill,
                decode_tokens_per_second=sum(r["generated_tokens"] - 1 for r in group) / decode_time
                if decode_time else None, peak_mlx_bytes=max(r["mlx_peak_bytes"] for r in group))


def export(paths, reader, name, budget):
    result = []
    previous = 0
    for path in paths:
        digest, header, records = reader(path)
        identity = digest, {k: r["prompt_tokens"] for k, r in records.items()}
        if previous and reference != identity:
            raise ValueError("different panel, prompts or coverage")
        reference = identity
        if header["checkpoint_update"] <= previous:
            raise ValueError("expected chronological comparisons")
        previous = header["checkpoint_update"]
        receipt = file_digest(path)
        for depth in DEPTHS:
            result.append(dict(panel=name, update=previous, **measurements(records, depth, budget),
                               checkpoint=header["checkpoint_sha256"], manifest=digest, receipt_sha256=receipt))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edits", type=Path, nargs=2, required=True)
    parser.add_argument("--development", type=Path, nargs=2)
    args = parser.parse_args()
    data = export(args.edits, read_edit, V2_PROTOCOL, ANSWER_BUDGET)
    if args.development:
        short = export(args.development, read_development, "short-development", ANSWER_GENERATION_BUDGET)
        if [r["checkpoint"] for r in data] != [r["checkpoint"] for r in short]:
            raise ValueError("cross-panel checkpoint mismatch")
        data.extend(short)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
