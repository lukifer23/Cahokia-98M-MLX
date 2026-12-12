"""Paired scenario-level estimates from complete v2 development receipts only."""
import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from cahokia.config import DEPTHS
from cahokia.eval.challenge import V2_PROTOCOL, V2_VARIANTS, VARIANTS

DECK = "b730899ab564d895b718b0beec7d9720df030eeca0177f99f75eba5232fc71ff"
SCENARIOS = [f"{domain}-{index:02d}" for domain in ("auction", "inventory") for index in range(12)]


def measures(margins):
    a = margins["original"]
    b = margins["relevant_edit"]
    c = margins["irrelevant_edit"]
    if not all(math.isfinite(v) for v in margins.values()):
        raise ValueError("nonfinite log odds")
    return dict(relevant_minus_irrelevant=b - c, relevant_shift=b - a, irrelevant_shift=c - a,
                correct_flip=int(a < 0 < b), reverse_flip=int(a > 0 > b), relevant_tie=int(a == 0 or b == 0),
                irrelevant_stable_correct=int(a < 0 and c < 0), irrelevant_flip=int(a * c < 0),
                original_correct=int(a < 0), edited_correct=int(b > 0), irrelevant_correct=int(c < 0))


def observations(primary, probe):
    with primary.open() as source:
        header = json.loads(next(source))
        body = [json.loads(line) for line in source]
    extra = json.loads(probe.read_text())
    if (header["protocol"] != V2_PROTOCOL or extra["header"]["protocol"] != "bare-decision-v1"
            or header["manifest_sha256"] != DECK or header["candidate_protocol"] != "canonical-complete-answer-logprob-v1"
            or any(header[k] != extra["header"][k] for k in ("manifest_sha256", "checkpoint_sha256", "checkpoint_update"))
            or body.pop()["record"] != "summary"):
        raise ValueError("mismatched v2 evaluations")
    events = {(r["record"], r["depth"], r["pair"], r["variant"]): r for r in body}
    if len(events) != len(body) or len(events) != len(DEPTHS) * len(SCENARIOS) * 7:
        raise ValueError("incomplete or duplicate v2 events")
    result = {}
    for depth in DEPTHS:
        groups = {}
        for pair in SCENARIOS:
            candidates = {v: events["candidate", depth, pair, v] for v in VARIANTS}
            answers = {v: events["answer", depth, pair, v] for v in V2_VARIANTS}
            full = {v: row["edited_log_odds"] for v, row in candidates.items()}
            bare = extra["margins"][str(depth)][pair]
            metrics = {f"{mode}_{key}": number for mode, margins in (("full", full), ("bare", bare))
                       for key, number in measures(margins).items()}
            metrics["bare_entity_shift"] = bare["entity_swap"] - bare["original"]
            metrics["bare_entity_correct_flip"] = int(bare["original"] < 0 < bare["entity_swap"])
            for variant, item in candidates.items():
                nll = item["nll"]
                if nll["original"]["loss_nats"] - nll["relevant_edit"]["loss_nats"] != full[variant]:
                    raise ValueError("candidate score mismatch")
                gold = nll["relevant_edit" if variant == "relevant_edit" else "original"]
                metrics[f"{variant}_gold_sequence_nll"] = gold["loss_nats"]
                metrics[f"{variant}_gold_nats_per_target"] = gold["nats_per_target"]
                metrics[f"{variant}_gold_targets"] = gold["targets"]
            for variant, row in answers.items():
                for key in ("format", "decision", "evidence", "exact"):
                    metrics[f"{variant}_{key}"] = int(row["scores"][key])
            for key in ("terminated", "latency_seconds", "first_token_seconds", "generated_tokens"):
                metrics[key] = statistics.mean(float(row[key]) for row in answers.values())
            repeated = [row["repeated_token_trigram_fraction"] for row in answers.values()]
            if None not in repeated:
                metrics["repeat_fraction"] = statistics.mean(repeated)
            groups[pair] = metrics
        result[depth] = groups
    return dict(header, probe_sha256=extra["header"]["evaluator_sha256"],
                label_lengths=extra["header"]["label_lengths"]), result


def write_table(results):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("contrast", "depth", "metric", "mean", "low", "high"))
    for label in ("day_one", "followup", "change"):
        for depth, metrics in results[label].items():
            for name, estimate in metrics.items():
                writer.writerow((label, depth, name, estimate["mean"], *estimate["interval"]))


def estimate(values, draws):
    means = sorted(sum(values[i] for i in sample) / len(values) for sample in draws)
    return dict(mean=statistics.mean(values), interval=[means[int(q * (len(means)-1))] for q in (.025, .975)])


def contrast(groups, baseline, draws):
    keys = set.intersection(*(set(r) for r in groups.values()))
    if baseline:
        keys.intersection_update(*(set(r) for r in baseline.values()))
    result = {}
    for key in sorted(keys):
        values = [groups[p][key] - (baseline[p][key] if baseline else 0.) for p in SCENARIOS]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("nonfinite scenario metric")
        result[key] = estimate(values, draws)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day_one", type=Path, nargs=2, metavar=("PRIMARY", "PROBE"))
    parser.add_argument("later", type=Path, nargs=2, metavar=("PRIMARY", "PROBE"))
    parser.add_argument("--csv", action="store_true", help="emit aggregate estimates as a tidy table")
    args = parser.parse_args()
    earlier, a = observations(*args.day_one)
    later, b = observations(*args.later)
    if earlier["checkpoint_update"] != 65292 or later["checkpoint_update"] <= 65292:
        raise ValueError("expected day one and a later checkpoint")
    if any(earlier[key] != later[key] for key in ("probe_sha256", "label_lengths")):
        raise ValueError("decision scoring protocol differs between checkpoints")
    rng = random.Random(819271)
    draws = [rng.choices(range(12), k=12) + rng.choices(range(12, 24), k=12) for _ in range(4000)]
    out = {"earlier": earlier, "later": later, "units": 24}
    for label, groups in (("day_one", a), ("followup", b)):
        out[label] = {str(d): contrast(groups[d], None, draws) for d in DEPTHS}
        for d in (2, 3):
            out[label][f"{d}_minus_{d-1}"] = contrast(groups[d], groups[d-1], draws)
    out["change"] = {d: contrast(b[d], a[d], draws) for d in DEPTHS}
    if args.csv:
        write_table(out)
    else:
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
