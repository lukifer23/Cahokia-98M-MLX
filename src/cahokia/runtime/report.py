"""Summarize applied updates and charge replayed compute separately."""

import hashlib
import json
import math
import re
import sqlite3
import statistics
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from cahokia.campaign import BROAD_BUDGET_SECONDS, artifact_home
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
    evaluation_events = []
    receipts = []
    attempted = 0
    observed_spans = set()
    replayed_targets = 0
    replay_seconds = 0.0
    spans_complete = True
    observed_seconds = 0.0
    ledger = ledger_rows()
    counted_ledger_rows = set()
    segmented = []
    plan = None
    ii_plan = None
    ii_attempts = []
    for path in sorted(root.glob("*.jsonl")):
        lines = json_lines(path)
        header = next(lines, None)
        if header is None:
            continue
        start = header["start_update"]
        if header.get("phase") == "broad-pretraining":
            plan = header
        elif header.get("phase") == "ii-broad":
            ii_plan = header
        updates = {index: row for index, row in updates.items() if index <= start}
        evaluations = [row for row in evaluations if row["update"] <= start]
        stamp, raw_pid, _ = path.stem.rsplit("-", 2)
        started = datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
        matches = match_ledger(header, int(raw_pid), started, ledger)
        session = matches[0] if len(matches) == 1 and matches[0]["id"] not in counted_ledger_rows else None
        if session:
            counted_ledger_rows.add(session["id"])
        attribution = ("matched" if session else "ambiguous" if matches else "unavailable")
        segment = {"segment": path.stem, "phase": header.get("phase"), "start_update": start,
                   "training_commit": header.get("source_commit"), "training_dirty": header.get("source_dirty"),
                   "ledger_row_id": session["id"] if session else None, "ledger_attribution": attribution,
                   "active_seconds": session["seconds"] if session else None,
                   "updates": 0, "useful_targets": 0, "update_seconds": 0.0}
        for line_number, row in enumerate(lines, start=2):
            if "update_seconds" in row and "useful_targets" in row:
                if "context" not in row and "context" in header:
                    row["context"] = header["context"]
                row["source_segment"] = segment["segment"]
                if header.get("phase") == "ii-broad":
                    ii_attempts.append(row)
                updates[row["update"]] = row
                attempted += row["useful_targets"]
                if header.get("phase") == "broad-pretraining" and "cursor" not in row:
                    spans_complete = False
                elif header.get("phase") == "broad-pretraining":
                    span = row["cursor"], row["useful_targets"]
                    if span in observed_spans:
                        replayed_targets += row["useful_targets"]
                        replay_seconds += row["update_seconds"]
                    observed_spans.add(span)
                observed_seconds += row["update_seconds"]
                segment["updates"] += 1
                segment["useful_targets"] += row["useful_targets"]
                segment["update_seconds"] += row["update_seconds"]
            elif "evaluation" in row:
                row["applied_segment"] = updates.get(row["update"], {}).get("source_segment")
                row["evaluation_segment"] = segment["segment"]
                row["evaluation_event_id"] = row.get("restart_event_id", f"{path.stem}:{line_number}")
                row.pop("restart_documents", None)
                row.setdefault("evaluation_commit", header.get("source_commit"))
                row.setdefault("evaluation_dirty", header.get("source_dirty"))
                for metric in (row, *row.get("by_domain", {}).values()):
                    if "perplexity" not in metric and "loss_nats_per_target" in metric:
                        metric["perplexity"] = math.exp(metric["loss_nats_per_target"])
                evaluations.append(row)
                evaluation_events.append(row)
            elif "checkpoint" in row:
                generation = Path(row["checkpoint"]).name
                if GENERATION.fullmatch(generation):
                    row.update(generation=generation, update=int(generation[1:13]), segment=path.stem)
                receipts.append(row)
        segmented.append(segment)
    active_seconds = sum(segment["active_seconds"] or 0.0 for segment in segmented)
    active_accounting_complete = all(segment["ledger_attribution"] == "matched" for segment in segmented)
    applied = sum(row["useful_targets"] for row in updates.values())
    rate = applied / active_seconds if active_seconds and active_accounting_complete else None
    rows = list(updates.values())
    by_depth = {}
    for depth in sorted({row["depth"] for row in rows}):
        group = [row for row in rows if row["depth"] == depth]
        tokens = sum(row["useful_targets"] for row in group)
        seconds = sum(row["update_seconds"] for row in group)
        delays = sorted(row["update_seconds"] for row in group)
        by_depth[str(depth)] = {
            "targets": tokens,
            "updates": len(group),
            "sync_targets_per_second": tokens / seconds,
            "median_step_seconds": statistics.median(delays),
            "p95_step_seconds": delays[math.ceil(0.95 * len(delays)) - 1],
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
            row["update_seconds"] + row.get("data_seconds", 0.0) for row in recent
        )
        step_profile["updates"] = len(recent)
        step_profile["profiled_updates"] = len(profiled)
    durable_update = durable_boundary(name)
    recovery, milestones = retained(name)
    durable_targets = next((item["targets_seen"] for item in recovery if item["update"] == durable_update), None)
    config = json.loads((root / "config.json").read_text())
    system = [row["system"] for row in rows if "system" in row]
    gpu = [sample["gpu_device_utilization_percent"] for sample in system
           if sample.get("gpu_device_utilization_percent") is not None]
    repeated = 0
    if config.get("phase") == "context-continuation":
        repeated = (sum(row["repeated_broad_targets"] for row in rows)
                    if all("repeated_broad_targets" in row for row in rows) else None)
    report = {
        "state": current["state"], "worker_lock_held": current["worker_lock_held"],
        "last_update": max(updates, default=0), "published_checkpoint_update": durable_update,
        "checkpoint_interval_seconds": config.get("checkpoint_interval", 1200),
        "validation_interval_seconds": config.get("validation_interval"),
        "rolling_generations": recovery, "pinned_milestones": milestones,
        "latest_system_sample": system[-1] if system else None,
        "gpu_device_percent": {"samples": len(gpu), "median": statistics.median(gpu),
                               "min": min(gpu), "max": max(gpu)} if gpu else None,
        "applied_targets": applied, "targets_per_parameter": applied / PARAMETERS,
        "observed_attempted_targets": attempted, "observed_update_seconds": observed_seconds,
        "durably_checkpointed_targets": durable_targets, "replayed_or_discarded_targets": attempted - applied,
        "fresh_broad_targets": applied if config.get("phase") == "broad-pretraining" else 0,
        "context_continuation_targets": applied if config.get("phase") == "context-continuation" else 0,
        "repeated_broad_targets_in_continuation": repeated,
        "ledger_active_seconds": active_seconds, "active_accounting_complete": active_accounting_complete,
        "active_targets_per_second": rate,
        "by_depth": by_depth, "by_context": by_context, "recent_step_profile": step_profile, "segments": segmented, "evaluations": evaluations,
        "evaluation_events": evaluation_events, "checkpoint_writes": receipts,
    }
    if config.get("phase") in ("ii-broad", "ii-context"):
        report["lineage"] = "Cahokia II"
        report["stream_targets"] = {stream: sum(r["useful_targets"] for r in rows if r["stream"] == stream)
                                    for stream in ("mastery", "events", "text", "context")}
        report["fresh_broad_targets"] = report["stream_targets"]["text"]
        report["program_fields"] = sum(r.get("program_fields", 0) for r in rows)
        report["context_continuation_targets"] = report["stream_targets"]["context"]
        report["repeated_broad_targets_in_continuation"] = sum(
            r.get("repeated_broad_targets", 0) for r in rows)
        if rows:
            report["last_stream"] = rows[-1]["stream"]
        from cahokia.runtime.ii_health import enrich
        recorded = json.loads((root / "status.json").read_text())
        enrich(report, current, recorded, ii_attempts, rows, ledger, ii_plan)
        if ii_plan:
            covering = [r for r in receipts if r.get("update") in updates and
                        updates[r["update"]]["source_segment"] == r["segment"]]
            report["registered_tranche_exposure"] = tranche_exposure(
                ii_plan, [r for r in rows if r["stream"] == "text"], covering)
    if plan is not None:
        report.update(observed_replayed_targets=replayed_targets if spans_complete else None,
                      observed_replay_update_seconds=replay_seconds if spans_complete else None)
        report["broad_forecast"] = broad_forecast(plan, applied, active_seconds, rate)
        covering = [receipt for receipt in receipts if receipt.get("update") in updates
                    and updates[receipt["update"]]["source_segment"] == receipt["segment"]]
        report["registered_tranche_exposure"] = tranche_exposure(plan, rows, covering)
    return report


def tranche_exposure(plan, rows, covering):
    from cahokia.data.stream import part_path

    prefix = plan.get("dataset_prefix_sha256")
    if not prefix:
        return None
    base = artifact_home() / "data" / "broad-v1"
    offset = 0
    exposure = []
    for number, expected in enumerate(prefix):
        part = part_path(base, number) if number else base
        try:
            source = (part / "manifest.json").read_bytes()
            if hashlib.sha256(source).hexdigest() != expected:
                return None
            count = json.loads(source)["splits"]["train"]["tokens"]
        except (OSError, ValueError, KeyError):
            return None
        first = next((row for row in rows
                      if "cursor" in row and row["cursor"] <= offset <= row["cursor"] + row["useful_targets"]), None)
        save = next((receipt for receipt in covering if first and receipt["update"] >= first["update"]), None)
        exposure.append({"part": number, "prefix_sha256": expected, "start_token": offset, "stored_ids": count,
                         "first_applied_update": first["update"] if first else None,
                         "first_applied_segment": first["source_segment"] if first else None,
                         "first_durable_update": save["update"] if save else None,
                         "first_covering_generation": save["generation"] if save else None,
                         "first_covering_segment": save["segment"] if save else None})
        offset += count
    return exposure


def broad_forecast(plan, applied, elapsed, rate):
    per_update = plan["context"] * plan["accumulation"] * plan.get("batch_size", 1)
    available = plan["end_update"] * per_update
    remaining = max(0, available - applied)
    result = {
        "registered_corpus_targets": available, "registered_corpus_targets_remaining": remaining,
        "registered_corpus_percent_consumed": 100 * applied / available if available else None,
        "active_seconds_to_corpus_boundary": remaining / rate if rate else None,
    }
    if rate:
        projected = applied + round(rate * max(0, BROAD_BUDGET_SECONDS - elapsed))
        result.update(projected_broad_targets=projected,
                      projected_broad_targets_per_parameter=projected / PARAMETERS,
                      additional_corpus_targets_needed=max(0, projected - available))
    return result


def durable_boundary(name):
    root = artifact_home() / "checkpoints" / ("managed-" + name)
    try:
        generation = (root / "latest").read_text().strip()
    except FileNotFoundError:
        return None
    if not GENERATION.fullmatch(generation) or not (root / generation / "complete.json").is_file():
        return None
    return int(generation[1:13])


def ledger_rows():
    database = artifact_home() / "campaign.sqlite3"
    if not database.is_file():
        return []
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return db.execute(
            "SELECT id, phase, pid, start_utc, finish_utc, coalesce(seconds, 0.0) AS seconds FROM compute"
        ).fetchall()


def match_ledger(header, pid, started, ledger):
    phase = f"managed-{header.get('phase')}"
    in_phase = [row for row in ledger if row["phase"] == phase and row["pid"] == pid]
    if "ledger_row_id" in header:
        return [row for row in in_phase if row["id"] == header["ledger_row_id"]
                and row["start_utc"] == header["ledger_start_utc"]]
    return [row for row in in_phase if datetime.fromisoformat(row["start_utc"]) <= started
            and (row["finish_utc"] is None or started <= datetime.fromisoformat(row["finish_utc"]))]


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
