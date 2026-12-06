"""Paired, family-level summaries for complete evaluation receipts."""

import json
import math
import statistics
from collections import Counter, defaultdict

from cahokia.config import DEPTHS


def interval(wins, n):
    if not 0 <= wins <= n or n <= 0:
        raise ValueError("invalid accuracy counts")
    z = 1.959963984540054
    fraction = wins / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (fraction + z2 / (2 * n)) / denominator
    margin = z * math.sqrt(fraction * (1 - fraction) / n + z2 / (4 * n * n)) / denominator
    return {"correct": wins, "n": n, "accuracy": fraction,
            "wilson_95": [max(0.0, centre - margin), min(1.0, centre + margin)]}


def outcomes(fast, standard, deep):
    if fast and standard and deep:
        return "correct_all"
    if not fast and not standard and not deep:
        return "wrong_all"
    return "harmed_by_depth" if fast else "repaired_by_depth"


def load_results(path):
    records = {}
    with path.open() as handle:
        header = json.loads(handle.readline())
        for line in handle:
            row = json.loads(line)
            key = (row["case"], row["context"], row["depth"])
            if key in records or row["depth"] not in DEPTHS:
                raise ValueError("duplicate or out-of-range evaluation row")
            if type(row["scores"]["exact"]) is not bool:
                raise ValueError("evaluation score must be Boolean")
            records[key] = row
    if not records:
        raise ValueError("evaluation report has no observations")
    grouped = defaultdict(set)
    for case, context, depth in records:
        grouped[case, context].add(depth)
    if any(depths != set(DEPTHS) for depths in grouped.values()):
        raise ValueError("evaluation report ended with unpaired depths")
    manifest = header.get("expected_prompts")
    if manifest is not None and len(grouped) != manifest:
        raise ValueError("evaluation report is incomplete")
    return header, records


def summarize(path, *, paired_against=None):
    header, records = load_results(path)
    scores = defaultdict(list)
    context_pairs = defaultdict(dict)
    category_counts = defaultdict(Counter)
    examples = {}
    for (_, _, depth), row in records.items():
        family, context, case = row["family"], row["context"], row["case"]
        scores[family, context, depth].append(row)
        context_pairs[family, case, depth][context] = row["scores"]["exact"]
        if depth == 1:
            sibling = [records[case, context, item]["scores"]["exact"] for item in DEPTHS]
            category = outcomes(*sibling)
            category_counts[family, context][category] += 1
            examples.setdefault(category, {"case": case, "family": family, "context": context})
    families = {}
    for (family, context, depth), rows in sorted(scores.items()):
        key = f"{family}/{context or 'short'}/depth{depth}"
        calls = [event for row in rows for event in row.get("tool_calls", ())]
        families[key] = {
            "exact": interval(sum(row["scores"]["exact"] for row in rows), len(rows)),
            "component_correct": {name: sum(row["scores"][name] for row in rows) for name in rows[0]["scores"]},
            "median_latency_seconds": statistics.median(row["latency_seconds"] for row in rows),
            "median_first_token_seconds": statistics.median(row["first_token_seconds"] for row in rows)
            if all("first_token_seconds" in row for row in rows) else None,
            "median_prefill_seconds": statistics.median(row["prefill_seconds"] for row in rows)
            if all("prefill_seconds" in row for row in rows) else None,
            "median_generated_tokens": statistics.median(row["generated_tokens"] for row in rows),
            "peak_mlx_bytes": max(row["mlx_peak_bytes"] for row in rows),
            "responses_with_tool_events": sum(bool(row.get("tool_calls")) for row in rows),
            "verified_numeric_results": sum(
                json.loads(event.get("verified_result", event.get("result")) or "{}").get("value") is not None
                for event in calls
            ),
            "bridged_results": sum("bridge_position" in event for event in calls),
        }
    context_quality = {}
    for depth in DEPTHS:
        pairs = [values for (_, _, d), values in context_pairs.items() if d == depth and 0 in values and 8192 in values]
        if pairs:
            short = sum(values[0] for values in pairs)
            long = sum(values[8192] for values in pairs)
            retention = long / short if short else None
            context_quality[str(depth)] = {
                "short": interval(short, len(pairs)), "8192": interval(long, len(pairs)),
                "retention": retention, "meets_point_threshold": long / len(pairs) >= 0.70 and
                retention is not None and retention >= 0.85,
            }
    summary = {
        "metadata": header, "observations": len(records), "families": families,
        "paired_depth_counts": {f"{family}/{context or 'short'}": counts
                                for (family, context), counts in category_counts.items()},
        "paired_example_ids": examples, "paired_context_8192": context_quality,
    }
    if paired_against is not None:
        other, baseline = load_results(paired_against)
        fields = ("checkpoint_sha256", "panel_sha256", "split", "context_filter", "case_limit",
                  "chat_template_sha256", "decoding", "max_new_tokens")
        modules = [item.get("tool_module_sha256") for item in (header, other)]
        conditions = [item.get("tool_condition", "tokens" if module else "off")
                      for item, module in zip((header, other), modules, strict=True)]
        if (any(header.get(key) != other.get(key) for key in fields) or records.keys() != baseline.keys()
                or conditions[0] == conditions[1] or (all(modules) and modules[0] != modules[1])):
            raise ValueError("tool comparison requires matched settings and distinct conditions")
        if "off" in conditions:
            off = conditions.index("off")
            comparison, control = (baseline, records) if off == 0 else (records, baseline)
            compared, against = conditions[1 - off], "off"
        else:
            comparison, control = records, baseline
            compared, against = conditions
        changes = defaultdict(Counter)
        for key, answer in comparison.items():
            before = control[key]["scores"]["exact"]
            after = answer["scores"]["exact"]
            category = ("helped" if not before and after else "hurt" if before and not after
                        else "correct_both" if before else "wrong_both")
            changes[f"{answer['family']}/{answer['context'] or 'short'}/depth{answer['depth']}"][category] += 1
        summary["paired_tool_counts"] = changes
        summary["paired_tool_conditions"] = {"comparison": compared, "baseline": against}
    return summary
