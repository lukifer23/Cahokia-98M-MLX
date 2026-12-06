"""Summarize applied updates and charge replayed compute separately."""

import json
import re
import sqlite3
import statistics

from cahokia.campaign import artifact_home
from cahokia.config import PARAMETERS
from cahokia.runtime.supervisor import run_path, status

GENERATION = re.compile(r"u[0-9]{12}-[0-9a-f]{32}")


def json_lines(path):
    with path.open() as handle:
        for line in handle:
            if line.endswith("\n"):
                yield json.loads(line)


def summarize(name):
    root = run_path(name)
    current = status(name)
    updates = {}
    evaluations = []
    receipts = []
    attempted = 0
    observed_seconds = 0.0
    pids = set()
    segmented = []
    for path in sorted(root.glob("*.jsonl")):
        lines = json_lines(path)
        header = next(lines, None)
        if header is None:
            continue
        pids.add(int(path.stem.rsplit("-", 2)[-2]))
        start = header["start_update"]
        updates = {index: row for index, row in updates.items() if index <= start}
        evaluations = [row for row in evaluations if row["update"] <= start]
        segment = {"start_update": start, "updates": 0, "useful_targets": 0, "update_seconds": 0.0}
        for row in lines:
            if "cursor" in row:
                updates[row["update"]] = row
                attempted += row["useful_targets"]
                observed_seconds += row["update_seconds"]
                segment["updates"] += 1
                segment["useful_targets"] += row["useful_targets"]
                segment["update_seconds"] += row["update_seconds"]
            elif "evaluation" in row:
                evaluations.append(row)
            elif "checkpoint" in row:
                receipts.append(row)
        segmented.append(segment)
    active_seconds = ledger_time(pids)
    applied = sum(row["useful_targets"] for row in updates.values())
    rows = list(updates.values())
    by_depth = {}
    for depth in sorted({row["depth"] for row in rows}):
        group = [row for row in rows if row["depth"] == depth]
        tokens = sum(row["useful_targets"] for row in group)
        seconds = sum(row["update_seconds"] for row in group)
        by_depth[str(depth)] = {
            "targets": tokens,
            "updates": len(group),
            "sync_targets_per_second": tokens / seconds,
            "median_step_seconds": statistics.median(row["update_seconds"] for row in group),
        }
    by_context = {}
    for context in sorted({row["context"] for row in rows if "context" in row}):
        group = [row for row in rows if row.get("context") == context]
        total = sum(row["useful_targets"] for row in group)
        by_context[str(context)] = {
            "targets": total, "updates": len(group),
            "sync_targets_per_second": total / sum(row["update_seconds"] for row in group),
        }
    recent = rows[-100:]
    profiled = [row for row in recent if "optimizer_seconds" in row]
    step_profile = {
        field: statistics.median(row[field] for row in profiled) for field in
        ("forward_backward_seconds", "gradient_norm_seconds", "optimizer_seconds", "data_seconds")
    } if profiled else {}
    if recent:
        step_profile["useful_targets_per_second"] = sum(row["useful_targets"] for row in recent) / sum(
            row["update_seconds"] + row["data_seconds"] for row in recent
        )
        step_profile["updates"] = len(recent)
        step_profile["profiled_updates"] = len(profiled)
    durable_update = durable_boundary(name)
    recovery, milestones = retained(name)
    config = json.loads((root / "config.json").read_text())
    system = [row["system"] for row in rows if "system" in row]
    gpu = [sample["gpu_device_utilization_percent"] for sample in system
           if sample.get("gpu_device_utilization_percent") is not None]
    return {
        "state": current["state"], "worker_lock_held": current["worker_lock_held"],
        "last_update": max(updates, default=0), "published_checkpoint_update": durable_update,
        "checkpoint_interval_seconds": config.get("checkpoint_interval", 1200),
        "rolling_generations": recovery, "pinned_milestones": milestones,
        "latest_system_sample": system[-1] if system else None,
        "gpu_device_percent": {"samples": len(gpu), "median": statistics.median(gpu),
                               "min": min(gpu), "max": max(gpu)} if gpu else None,
        "applied_targets": applied, "targets_per_parameter": applied / PARAMETERS,
        "observed_attempted_targets": attempted, "observed_update_seconds": observed_seconds,
        "ledger_active_seconds": active_seconds,
        "active_targets_per_second": applied / active_seconds if active_seconds else None,
        "by_depth": by_depth, "by_context": by_context, "recent_step_profile": step_profile, "segments": segmented, "evaluations": evaluations, "checkpoint_writes": receipts,
    }


def durable_boundary(name):
    root = artifact_home() / "checkpoints" / ("managed-" + name)
    try:
        generation = (root / "latest").read_text().strip()
    except FileNotFoundError:
        return None
    if not GENERATION.fullmatch(generation) or not (root / generation / "complete.json").is_file():
        return None
    return int(generation[1:13])


def ledger_time(pids):
    if not pids:
        return 0.0
    database = artifact_home() / "campaign.sqlite3"
    if not database.is_file():
        return 0.0
    placeholders = ",".join("?" for _ in pids)
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        count, = db.execute("SELECT coalesce(sum(seconds), 0) FROM compute WHERE pid IN (" + placeholders + ")",
                            tuple(pids)).fetchone()
    return count


def retained(name):
    home = artifact_home()
    recovery_root = home / "checkpoints" / ("managed-" + name)
    archive_root = home / "milestones" / name
    groups = []
    for directory in (recovery_root, archive_root):
        rows = []
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.name.startswith(".") or not (path / "complete.json").is_file():
                    continue
                try:
                    state = json.loads((path / "state.json").read_text())
                except FileNotFoundError:
                    continue
                rows.append({"name": path.name, "update": state["update"],
                             "targets_seen": state["targets_seen"]})
        groups.append(rows)
    return groups
