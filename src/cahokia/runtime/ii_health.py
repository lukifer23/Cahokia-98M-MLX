"""On-demand summaries of existing worker receipts. No MLX or process control."""

import math
import statistics
from collections import Counter
from datetime import UTC, datetime

from cahokia.campaign import BROAD_BUDGET_SECONDS
from cahokia.data.events import BATCH


def describe(rows):
    if not rows:
        return None
    result = {"updates": len(rows), "clipped": sum(r["clip_scale"] < 1 for r in rows),
              "targets": sum(r["useful_targets"] for r in rows),
              "program_fields": sum(r.get("program_fields", 0) for r in rows)}
    result["objective"] = "text_nll" if rows[0]["stream"] in ("text", "context") else "assistant_plus_fields"
    result["mean_step_loss"] = statistics.mean(r["loss"] for r in rows)
    for key in ("gradient_norm", "clip_scale", "recurrent_grad_norm", "gate_grad_norm"):
        values = sorted(r[key] for r in rows if key in r)
        if values:
            result[key] = {"min": values[0], "median": statistics.median(values),
                           "p95": values[math.ceil(.95*len(values))-1], "max": values[-1]}
    return result


def exposure(attempts, rows, durable):
    """Positions repeated after rollback differ from discarded work not yet revisited."""
    result = {}
    for stream in ("text", "events", "mastery"):
        tried = [r for r in attempts if r["stream"] == stream]
        kept = [r for r in rows if r["stream"] == stream]
        observed = Counter()
        repeated = 0
        for r in tried:
            # Mastery deliberately repeats one batch. Only a repeated optimizer
            # index counts as restart replay for that stream.
            key = r["update"] if stream == "mastery" else r["cursor"]
            if observed[key]:
                repeated += r["useful_targets"]
            observed[key] += 1
        result[stream] = {
            "attempted_targets": sum(r["useful_targets"] for r in tried),
            "surviving_targets": sum(r["useful_targets"] for r in kept),
            "durable_targets": sum(r["useful_targets"] for r in kept if r["update"] <= durable)
                               if durable is not None else None,
            "replayed_targets": repeated, "attempted_fields": sum(r["program_fields"] for r in tried),
            "surviving_fields": sum(r["program_fields"] for r in kept),
        }
        if stream == "events":
            result[stream].update(attempted_examples=len(tried)*BATCH, replayed_examples=(len(tried)-len(observed))*BATCH,
                                  unique_surviving_examples=len({r["cursor"] for r in kept})*BATCH)
        elif stream == "mastery":
            result[stream].update(repetition_steps=max(0, len(kept)-1),
                                  repeated_training_targets=sum(r["useful_targets"] for r in kept[1:]))
    return result


def health(report, latest, recorded, broad_seconds, rows):
    flags = []
    now = datetime.now(UTC)

    def elapsed(iso):
        return (now-datetime.fromisoformat(iso)).total_seconds() if iso else None

    tick = elapsed(latest.get("heartbeat"))
    progress = elapsed(recorded.get("heartbeat"))
    running = latest["state"] == "running"
    segments = report["segments"]
    segment = segments[-1] if segments else None
    since_validation = None
    if latest["state"] in ("failed", "interrupted") or latest.get("failure_streak", 0):
        flags.append("inspect worker failure history")
    if running:
        if tick is None or tick > 20:
            flags.append("stale worker heartbeat")
        if progress is None or progress > 120:
            flags.append("no recent optimizer progress, check validation and save activity")
        if not report["active_accounting_complete"]:
            flags.append("unmatched worker session")
        last = report["published_checkpoint_update"] or 0
        unsaved = sum(r["update_seconds"] for r in rows if r["update"] > last)
        if unsaved > report["checkpoint_interval_seconds"] + 120:
            flags.append("checkpoint overdue")
        if segment and segment["phase"] == "ii-broad":
            boundary = max((r["update"] for r in report["evaluations"]
                            if r["evaluation_segment"] == segment["segment"]), default=segment["start_update"])
            since_validation = sum(r["update_seconds"] for r in rows if r["update"] > boundary)
            if since_validation > report["validation_interval_seconds"] + 120:
                flags.append("validation overdue")
            if segment["active_seconds"] is None or segment["active_seconds"] + 30 < segment["update_seconds"]:
                flags.append("ledger behind synchronized update time")
    if any(not math.isfinite(r["loss"]) or not 0 < r["gradient_norm"] < math.inf for r in rows):
        flags.append("invalid training signal")
    samples = [r["system"] for r in rows[-500:] if r.get("system")]
    swap = [r["swap_used_mib"] for r in samples]
    if samples and (samples[-1]["memory_free_percent"] < 15 or swap[-1] - min(swap) > 1024):
        flags.append("check memory trend")
    return {"flags": flags, "heartbeat_age_s": tick, "progress_age_s": progress,
            "sync_seconds_since_segment_start_or_validation": since_validation,
            "last_reason": latest.get("reason") or latest.get("error"),
            "recent_samples": len(samples), "recent_swap_delta_mib": swap[-1]-swap[0] if swap else None,
            "peak_mlx_bytes": max((r.get("peak_bytes", 0) for r in rows), default=0),
            "remaining_shared_broad_seconds": max(0, BROAD_BUDGET_SECONDS - broad_seconds)}


def enrich(report, latest, recorded, attempts, rows, ledger, plan):
    report["ii_exposure"] = exposure(attempts, rows, report["published_checkpoint_update"])
    broad = sum(s["seconds"] for s in ledger if s["phase"] in ("managed-broad-pretraining", "managed-ii-broad"))
    report["ii_health"] = health(report, latest, recorded, broad, rows)
    groups = {k: [r for r in rows if r["stream"] == k] for k in ("mastery", "events", "text", "context")}
    groups.update({label: [r for r in groups["events"] if r["predicted_programs"] == predicted]
                   for predicted, label in ((True, "writer_return"), (False, "canonical_return"))})
    report["recent_by_stream"] = {k: describe(v[-100:]) for k, v in groups.items()}
    if not plan:
        return
    text = report["fresh_broad_targets"]
    seconds = sum(s["seconds"] for s in ledger if s["phase"] == "managed-ii-broad")
    report["ii_health"]["ii_broad_seconds"] = seconds
    report["ii_health"]["seconds_until_first_day"] = max(0, 86400-seconds)
    # Compute the timed stop from the charged total at launch. Recomputing from
    # current time would advance it to the next milestone in the final minute.
    from cahokia.runtime.supervisor import review_window
    session = next((s for s in ledger if s["id"] == plan.get("ledger_row_id")), None)
    if session and session["finish_utc"] is None:
        before = seconds - session["seconds"]
        stop = min(before + review_window(before, successor=True), BROAD_BUDGET_SECONDS - (broad-seconds))
        if "refinement_window" in plan:
            stop = min(stop, plan["scheduled_broad_seconds"])
            report["ii_health"]["refinement_window"] = plan["refinement_window"]
        report["ii_health"].update(scheduled_broad_seconds=stop, seconds_until_stop=max(0, stop-seconds))
    mixed = [r for r in groups["events"] if "required_calls" in r]
    if "event_origin" in plan:
        mixed = [r for r in mixed if r["cursor"]*BATCH >= plan["event_origin"]]
        report["ii_refinement"] = {k: plan[k] for k in ("event_origin", "representation", "objective_id",
                                                       "refinement_window", "scheduled_broad_seconds")}
    if mixed:
        first = mixed[0]["update"]
        covering = next((x["update"] for x in report["checkpoint_writes"] if x["update"] >= first), None)
        report["ii_curriculum"] = dict(version=plan["events"], parent=plan["curriculum_parent"],
                                       first_update=first, covering_save=covering, examples=BATCH*len(mixed),
                                       calls_required=sum(r["required_calls"] for r in mixed),
                                       rejected_pairs=sum(r["rejected_pairs"] for r in mixed))
    width = plan["context"] * plan["accumulation"]
    available = (plan["registered_ids"] - 1) // width * width
    rate = text/seconds if seconds and report["active_accounting_complete"] else None
    report["ii_runway"] = {
        "stored_ids": plan["registered_ids"], "parts": len(plan["dataset_prefix_sha256"]),
        "registered_targets": available, "remaining_targets": available-text, "charged_text_rate": rate,
        "hours_to_exhaustion": (available-text)/rate/3600 if rate else None,
        "projected_text_at_24h": text + round(max(0, 86400-seconds)*rate) if rate and seconds <= 86400 else None,
        "additional_targets_needed": max(0, text+math.ceil(rate*max(0, BROAD_BUDGET_SECONDS-broad))-available)
                                     if rate else None,
    }
