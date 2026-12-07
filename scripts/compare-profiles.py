#!/usr/bin/env python3
"""Compare warm replay receipts only when checkpoint, corpus and update identities match."""

import argparse
import json
import math
from pathlib import Path

IDENTITY = (
    "checkpoint_sha256", "checkpoint_update", "dataset_prefix_sha256", "tokenizer_sha256",
    "context", "accumulation", "batch_size", "targets_per_update", "mlx", "validation_after_update",
)
STEP = ("update", "depth", "cursor", "lr_fraction")


def compare(baseline, candidate):
    for key in IDENTITY:
        if baseline[key] != candidate[key]:
            raise ValueError(f"unmatched replay identity: {key}")
    if baseline["projection_mode"] != "reference" or candidate["projection_mode"] != "packed-swiglu":
        raise ValueError("select a reference receipt followed by a packed-SwiGLU receipt")
    left, right = baseline["updates"][:40], candidate["updates"][:40]
    if len(left) != 40 or len(right) != 40:
        raise ValueError("both receipts must contain the warmup and the measured depth cycle")
    depths = {1: [], 2: [], 3: []}
    for a, b in zip(left, right, strict=True):
        if any(a[key] != b[key] for key in STEP) or a["captured"] or b["captured"]:
            raise ValueError("replayed updates or capture settings differ")
        if not all(math.isfinite(row[key]) for row in (a, b)
                   for key in ("seconds", "data_seconds", "loss", "gradient_norm")):
            raise ValueError("non-finite replay measurement")
    for a, b in zip(left[20:], right[20:], strict=True):
        depths[a["depth"]].append((a, b))
    if [len(depths[index]) for index in (1, 2, 3)] != [3, 14, 3]:
        raise ValueError("measured window is not a complete broad depth cycle")

    def rates(steps):
        targets = len(steps) * baseline["targets_per_update"]
        rates = [targets / math.fsum(item[side]["seconds"] + item[side]["data_seconds"] for item in steps)
                 for side in (0, 1)]
        return {"reference_targets_per_second": rates[0], "packed_targets_per_second": rates[1],
                "throughput_change_fraction": rates[1] / rates[0] - 1}

    a, b = (item["validation_at_standard_depth"] for item in (baseline, candidate))
    if any(a[key] != b[key] for key in ("documents", "targets", "utf8_bytes")):
        raise ValueError("held-out target inventory differs")
    return {"checkpoint_update": baseline["checkpoint_update"], "warm_cycle": rates(list(zip(left[20:], right[20:], strict=True))),
            "by_depth": {depth: rates(rows) for depth, rows in depths.items()},
            "max_absolute_training_loss_delta": max(abs(a["loss"] - b["loss"]) for a, b in zip(left, right, strict=True)),
            "max_absolute_gradient_norm_delta": max(abs(a["gradient_norm"] - b["gradient_norm"])
                                                    for a, b in zip(left, right, strict=True)),
            "standard_holdout_bits_per_byte_delta": b["bits_per_original_byte"] - a["bits_per_original_byte"],
            "peak_memory_bytes_delta": candidate["mlx_peak_bytes"] - baseline["mlx_peak_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("packed", type=Path)
    args = parser.parse_args()
    try:
        report = compare(json.loads(args.reference.read_text()), json.loads(args.packed.read_text()))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"profile comparison stopped: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
