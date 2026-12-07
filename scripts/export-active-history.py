#!/usr/bin/env python3
"""Export broad-worker throughput intervals and bounded validation times."""

import argparse
import csv
import math
from pathlib import Path

from cahokia.runtime.report import json_lines, ledger_rows, summarize
from cahokia.runtime.supervisor import run_path

FIELDS = ("kind", "segment", "update", "active_hours_start", "active_hours_end", "value", "label")


def timeline(run, through_update):
    root = run_path(run)
    ledger = {row["id"]: row for row in ledger_rows()}
    cumulative = 0.0
    previous_capacity = None
    previous_recipe = None
    for segment in summarize(run)["segments"]:
        if segment["phase"] != "broad-pretraining":
            raise ValueError("active history requires a broad-pretraining run")
        attribution = ledger.get(segment["ledger_row_id"])
        if attribution is None:
            raise ValueError("active history requires unambiguous ledger attribution")
        last_update = segment["start_update"] + segment["updates"]
        if attribution["finish_utc"] is None or (through_update is not None and last_update > through_update):
            break
        lines = json_lines(root / (segment["segment"] + ".jsonl"))
        header = next(lines)
        capacity = header["end_update"] * header["context"] * header["accumulation"] * header.get("batch_size", 1)
        recipe = header["recipe"], header.get("ns_steps"), header.get("schedule")
        if previous_capacity is not None:
            if capacity != previous_capacity:
                label = f"Resume · corpus capacity {capacity / 1e6:.0f}M"
            else:
                label = "Resume"
            if recipe != previous_recipe:
                label += " · recipe change"
            yield ("event", segment["segment"], header["start_update"], cumulative / 3600,
                   cumulative / 3600, "", label)
        previous_capacity, previous_recipe = capacity, recipe
        seconds = attribution["seconds"]
        entries = []
        logged = 0.0
        for row in lines:
            if "useful_targets" in row and "update_seconds" in row:
                logged += row["update_seconds"] + row.get("data_seconds", 0.0)
            elif "evaluation" in row:
                entries.append((logged, row))
        if logged > seconds + .001:
            raise ValueError("logged update time exceeds attributed worker interval")
        leftover = max(0.0, seconds - logged)
        if segment["useful_targets"] and seconds > 0:
            yield ("throughput", segment["segment"], header["start_update"], cumulative / 3600,
                   (cumulative + seconds) / 3600, segment["useful_targets"] / seconds, "Worker segment")
        for lower, row in entries:
            upper = lower + leftover
            if not math.isfinite(row["bits_per_original_byte"]):
                raise ValueError("non-finite evaluation result")
            yield ("validation", segment["segment"], row["update"], (cumulative + lower) / 3600,
                   (cumulative + upper) / 3600, row["bits_per_original_byte"], row["evaluation"])
        cumulative += seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("output", type=Path)
    parser.add_argument("--through-update", type=int, help="last update to include from completed segments")
    args = parser.parse_args()
    rows = list(timeline(args.run, args.through_update))
    if not rows:
        raise SystemExit("No completed broad worker segments to export.")
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
