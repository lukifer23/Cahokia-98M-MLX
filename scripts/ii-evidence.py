"""Publish a bounded numeric snapshot of the initial uninterrupted Cahokia II trajectory."""

import argparse
import csv
import json
import math
import re
import struct
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.runtime.report import json_lines
from cahokia.runtime.supervisor import run_path

COLUMNS = ("update", "stream", "depth", "context", "useful_targets", "program_fields", "predicted_programs",
           "loss", "gradient_norm", "clip_scale", "lr_fraction", "update_seconds", "forward_backward_seconds",
           "gradient_norm_seconds", "optimizer_seconds", "data_seconds", "peak_bytes")


def collect(last):
    rows, checkpoints, starts, evaluations = [], [], [], []
    origin = None
    for file in sorted(run_path("cahokia-ii").glob("*.jsonl")):
        records = json_lines(file)
        header = next(records, None)
        if not header or header["start_update"] >= last:
            continue
        if (header["phase"] != "ii-broad" or header["source_dirty"]
                or not re.fullmatch("[0-9a-f]{40}", header["source_commit"])):
            raise ValueError("invalid training source")
        if len(rows) != header["start_update"]:
            raise ValueError("discontinuous or replayed history needs separate accounting")
        if origin is None:
            origin = header["source_commit"]
        elif origin != header["source_commit"]:
            raise ValueError("split snapshots across code revisions")
        starts.append({"from_update": header["start_update"], "ledger_row": int(header["ledger_row_id"])})
        for row in records:
            if "useful_targets" in row:
                if row["update"] > last:
                    break
                if row["update"] != len(rows)+1 or row["stream"] not in ("text", "mastery", "events"):
                    raise ValueError("invalid update history")
                for key in COLUMNS:
                    if key != "stream" and (not isinstance(row[key], (float, int)) or not math.isfinite(row[key])):
                        raise ValueError("expected numeric fields")
                rows.append({key: row[key] for key in COLUMNS})
            if "checkpoint" in row:
                digest = row["state_digest"]
                if not re.fullmatch("[0-9a-f]{64}", digest):
                    raise ValueError("missing state identity")
                checkpoints.append({"update": len(rows), "digest": digest, "bytes": int(row["bytes"]),
                                    "seconds": float(row["seconds"])})
            if "restored" in row:
                if not checkpoints or checkpoints[-1]["digest"] != row["verified"]:
                    raise ValueError("restore digest mismatch")
                starts[-1]["verified"] = row["verified"]
            if "evaluation" in row and row["update"] <= last:
                event = {k: float(row[k]) for k in ("update", "bits_per_original_byte", "perplexity", "mixture_nll")}
                event["domains"] = {k: float(row["by_domain"][k]["bits_per_original_byte"])
                                    for k in ("educational", "code", "encyclopedic")}
                event["development"] = {k: int(row["events"]["all"][k]) for k in
                                        ("cases", "exact", "terminated", "calls", "canonical", "correct_value")}
                evaluations.append(event)
    if last != len(rows):
        raise ValueError("requested boundary not available")
    return rows, dict(commit=origin, through=last, segments=starts, saves=checkpoints, evaluations=evaluations)


def capacities():
    base = artifact_home() / "data"
    lengths = (1024, 2048, 4096, 8192, 12288, 16384)
    counts = {k: dict(documents=0, windows=0) for k in lengths}
    for i in range(24):
        index = base / ("broad-v1" if i == 0 else f"broad-v1-{i:06d}") / "train.index"
        for _, n, _, _ in struct.iter_unpack("<QQQI", index.read_bytes()):
            for k in lengths:
                if n > k:
                    counts[k]["documents"] += 1
                    counts[k]["windows"] += (n-1)//k
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    rows, info = collect(args.through)
    info["independent_length_capacity"] = capacities()
    destination = Path(__file__).resolve().parents[1] / "docs/figures/ii-opening"
    with destination.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    destination.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
