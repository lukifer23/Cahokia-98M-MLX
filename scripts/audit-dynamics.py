"""Rebuild sanitized, cycle-balanced broad-training diagnostics from local receipts."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.data.audit import RECORD
from cahokia.data.stream import part_path
from cahokia.runtime.report import json_lines
from cahokia.runtime.supervisor import run_path


def source_counts(header, rows):
    """Attribute the shifted targets, including document controls, to indexed sources."""
    base = artifact_home() / "data" / "broad-v1"
    origin = rows[0]["cursor"] + 1
    end = origin + len(rows) * 4096
    offset = 0
    for row in rows:
        row["source_counts"] = Counter()
    for number, digest in enumerate(header["dataset_prefix_sha256"]):
        root = part_path(base, number) if number else base
        manifest = (root / "manifest.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != digest:
            raise ValueError("source manifest changed")
        info = json.loads(manifest)
        next_offset = offset + info["splits"]["train"]["tokens"]
        if next_offset > origin:
            index = (root / "train.index").read_bytes()
            if hashlib.sha256(index).hexdigest() != info["sha256"]["train.index"]:
                raise ValueError("source index changed")
            for start, length, cursor, _ in RECORD.iter_unpack(index):
                domain = info["sources"][(cursor >> 56) - 1]["domain"]
                pos = max(offset + start, origin)
                stop = min(offset + start + length, end)
                while pos < stop:
                    i = (pos - origin) // 4096
                    right = min(stop, origin + (i + 1) * 4096)
                    rows[i]["source_counts"][domain] += right - pos
                    pos = right
        if next_offset >= end:
            break
        offset = next_offset
    if any(r["source_counts"].total() != 4096 or r["cursor"] != origin - 1 + 4096 * i
           for i, r in enumerate(rows)):
        raise ValueError("incomplete source attribution")


def summarize(rows, depth):
    group = [r for r in rows if depth in (0, r["depth"])]

    def values(key):
        return [r[key] for r in group]

    def percentile(key, q):
        return sorted(values(key))[max(0, math.ceil(q * len(group)) - 1)]

    seconds = sum(values("update_seconds"))
    clipped = [x for x in values("clip_scale") if x < 1]
    result = dict(start=rows[0]["update"], end=rows[-1]["update"], depth=depth, count=len(group),
                  targets_per_second=sum(values("useful_targets")) / seconds,
                  seconds=seconds, p50_seconds=statistics.median(values("update_seconds")),
                  p95_seconds=percentile("update_seconds", .95), peak_bytes=max(values("peak_bytes")),
                  loss=statistics.mean(values("loss")), clipped=len(clipped),
                  median_clipped_scale=statistics.median(clipped) if clipped else None,
                  scale_loss_r=statistics.correlation(values("clip_scale"), values("loss")) if clipped else None,
                  scale_depth_r=statistics.correlation(values("clip_scale"), values("depth"))
                  if clipped and not depth else None)
    for key in ("forward_backward_seconds", "gradient_norm_seconds", "optimizer_seconds", "data_seconds"):
        result[key] = sum(values(key))
    for key in ("clip_scale", "gradient_norm", "recurrent_grad_norm", "gate_grad_norm"):
        for q in (0, 5, 50, 95, 99, 100):
            result[f"{key}_p{q}"] = percentile(key, q / 100)
    for domain in ("educational", "encyclopedic", "code"):
        counts = [r["source_counts"][domain] for r in group]
        result[domain + "_targets"] = sum(counts)
        result[domain + "_scale_r"] = statistics.correlation(counts, values("clip_scale"))
    return result


def snapshots(ends):
    for path in sorted(run_path("broad-first").glob("*.jsonl")):
        events = json_lines(path)
        header = next(events)
        pending = [end for end in ends if header["start_update"] <= end - 600]
        if not pending:
            continue
        windows = {end: [] for end in pending}
        for row in events:
            if "useful_targets" not in row:
                continue
            for end in pending:
                if end - 600 < row["update"] <= end:
                    windows[end].append(row)
        for end, rows in windows.items():
            if len(rows) != 600:
                continue
            if ([r["update"] for r in rows] != list(range(end - 599, end + 1))
                    or Counter(r["depth"] for r in rows) != {1: 90, 2: 420, 3: 90}
                    or any(r["useful_targets"] != 4096 or r["context"] != 1024
                           or r["clip_scale"] != min(1., 1. / r["gradient_norm"]) for r in rows)):
                raise ValueError(f"invalid broad window ending at {end}")
            source_counts(header, rows)
            for depth in range(4):
                yield dict(segment=path.stem, commit=header["source_commit"], **summarize(rows, depth))


def recent_python(rows):
    weights = [.95 ** lag for lag in range(100)]
    if len(rows) != len(weights) or rows[-1]["update"] - rows[0]["update"] != 99:
        raise ValueError("expected 100 contiguous updates")
    fraction = sum(w * row["source_counts"]["code"] for w, row in zip(weights, reversed(rows), strict=True))
    return fraction / (4096 * sum(weights))


def endpoints(ends):
    for path in sorted(run_path("broad-first").glob("*.jsonl")):
        events = json_lines(path)
        header = next(events)
        pending = [end for end in ends if end - 100 >= header["start_update"]]
        if not pending:
            continue
        rows = {r["update"]: r for r in events if "useful_targets" in r and
                any(end - 100 < r["update"] <= end for end in pending)}
        for end in pending:
            if end not in rows:
                continue
            window = [rows[i] for i in range(end - 99, end + 1)]
            source_counts(header, window)
            yield dict(update=end, segment=path.stem, clipped=sum(r["clip_scale"] < 1 for r in window),
                       min_scale=min(r["clip_scale"] for r in window), **{
                           f"python_{k}": sum(r["source_counts"]["code"] for r in window[-k:]) / (4096 * k)
                           for k in (1, 5, 20, 100)}, python_ewma=recent_python(window))


def recency(end):
    """Link each periodic validation to its preceding 100 consecutive applied updates."""
    last = 0
    for path in sorted(run_path("broad-first").glob("*.jsonl")):
        events = json_lines(path)
        header = next(events)
        if header["start_update"] >= end:
            break
        rows, scores = [], {}
        for event in events:
            update = event.get("update", 0)
            if update > end:
                break
            if "useful_targets" in event and update > 39900:
                rows.append({"cursor": event["cursor"], "update": update})
            if event.get("evaluation") == "periodic" and update >= 40000:
                scores[update] = event["by_domain"]
        if not scores:
            continue
        source_counts(header, rows)
        for i, row in enumerate(rows):
            update = row["update"]
            if update not in scores:
                continue
            if i < 99 or rows[i - 99]["update"] != update - 99 or update <= last:
                raise ValueError("incomplete or overlapping validation history")
            last = update
            yield dict(segment=path.stem, update=update, python_ewma=recent_python(rows[i - 99:i + 1]),
                       **{key: metric["bits_per_original_byte"] for key, metric in scores[update].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("ends", type=int, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recency", action="store_true", help="export validation through a single end update")
    mode.add_argument("--endpoints", action="store_true", help="export 100-update source mix at specified updates")
    args = parser.parse_args()
    if args.recency and len(args.ends) != 1:
        parser.error("--recency takes one end update")
    if args.recency:
        data = list(recency(args.ends[0]))
    else:
        data = list(endpoints(args.ends) if args.endpoints else snapshots(args.ends))
        field, count = ("update", 1) if args.endpoints else ("end", 4)
        if Counter(r[field] for r in data) != {end: count for end in args.ends}:
            raise ValueError("every window must have a unique, complete single-segment receipt")
    with args.output.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
