"""Deterministic, sanitized research exports from the existing local records."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from cahokia.campaign import artifact_home
from cahokia.eval.depth_review import PROTOCOL, compare_depths
from cahokia.eval.language import mixture_nll, summarize_language
from cahokia.runtime.report import json_lines, ledger_rows
from cahokia.runtime.supervisor import run_path
from cahokia.training.checkpoint import cumulative_targets


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def identity(metadata, known):
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    known[key] = metadata
    return key


def timing_group(rows, field):
    values = [row[field] for row in rows if field in row]
    return statistics.median(values) if values else None


def performance(header, stream, segment):
    rows = [row for row in stream if "update_seconds" in row and "useful_targets" in row]
    windows = defaultdict(list)
    warmup = header.get("schedule", {}).get("standard_updates")
    candidate = defaultdict(list)
    for offset, row in enumerate(rows):
        if warmup is None:
            windows["all"].append(row)
        elif row["update"] <= warmup:
            windows["warmup"].append(row)
        elif offset < 20:
            windows["initial_after_resume"].append(row)
        else:
            candidate[(row["update"] - 1 - warmup) // 20].append(row)
    for cycle in candidate.values():
        complete = (len(cycle) == 20 and cycle[-1]["update"] - cycle[0]["update"] == 19
                    and Counter(row["depth"] for row in cycle) == {1: 3, 2: 14, 3: 3})
        windows["steady_cycles" if complete else "partial_cycles"].extend(cycle)
    for window, complete in sorted(windows.items()):
        groups = defaultdict(list)
        for row in complete:
            groups[row["depth"], row.get("context", header.get("context"))].append(row)
        for (depth, context), group in sorted(groups.items()):
            times = sorted(row["update_seconds"] for row in group)
            targets = sum(row["useful_targets"] for row in group)
            synchronous = math.fsum(times)
            optimizer = [row["optimizer_seconds"] for row in group if "optimizer_seconds" in row]
            data = [row["data_seconds"] for row in group if "data_seconds" in row]
            clipping = [row["clip_scale"] for row in group if "clip_scale" in row]
            memory = [row["peak_bytes"] for row in group if "peak_bytes" in row]
            swap = [row["system"]["swap_used_mib"] for row in group if "system" in row]
            yield {"segment": segment["segment"], "ledger_row_id": segment["ledger_row_id"],
                   "ledger_attribution": segment["ledger_attribution"], "window": window, "depth": depth,
                   "context": context, "updates": len(group), "first_update": group[0]["update"],
                   "last_update": group[-1]["update"], "attempted_targets": targets,
                   "synchronized_seconds": synchronous, "median_update_seconds": statistics.median(times),
                   "p95_update_seconds": times[math.ceil(0.95 * len(times)) - 1],
                   "useful_targets_per_second": targets / (synchronous + math.fsum(data)),
                   "optimizer_share": math.fsum(optimizer) / synchronous if len(optimizer) == len(group) else None,
                   "data_wait_seconds": math.fsum(data) if len(data) == len(group) else None,
                   "peak_mlx_high_water_bytes": max(memory, default=None),
                   "swap_last_minus_first_mib": swap[-1] - swap[0] if len(swap) > 1 else None,
                   "clipped_fraction": sum(scale < 1 for scale in clipping) / len(clipping) if clipping else None,
                   "median_recurrent_gradient": timing_group(group, "recurrent_grad_norm"),
                   "median_gate_gradient": timing_group(group, "gate_grad_norm")}


def paired_rows(path):
    stream = json_lines(path)
    header = next(stream, {})
    if header.get("record") != "header" or header.get("protocol") != PROTOCOL:
        return
    records = defaultdict(list)
    for row in stream:
        if row["record"] != "document":
            break
        records[row["depth"]].append(row)
    else:
        return
    if (row["record"] != "summary" or set(records) != {1, 2, 3}
            or any(len(group) != header["document_count"] for group in records.values()) or next(stream, None)):
        return
    for group in records.values():
        ids = {row["document_id"] for row in group}
        if len(ids) != len(group) or any(
            row["checkpoint_sha256"] != header["checkpoint_sha256"] or row["context"] != header["context"]
            or row["applied_targets"] != header["applied_targets"] for row in group
        ):
            raise ValueError("depth review has inconsistent document or checkpoint identities")
    paired = compare_depths(records)
    event_id = "paired:" + digest(path)
    for depth, group in sorted(records.items()):
        yield header, depth, summarize_language(group), paired, event_id


def comparison_columns(depth, domain, paired):
    result = {}
    for baseline, name in ((1, "fast"), (2, "standard")):
        comparison = paired.get(f"{depth}-{baseline}", {})
        values = comparison.get("corpus", {}) if domain == "all" else comparison.get("by_domain", {}).get(domain, {})
        lower, upper = values.get("paired_bootstrap_95", (None, None))
        equal_domain = comparison.get("equal_domain", {}) if domain == "all" else {}
        equal_low, equal_high = equal_domain.get("paired_bootstrap_95", (None, None))
        result.update({
            f"vs_{name}_bits_per_byte": values.get("bits_per_byte_delta"),
            f"vs_{name}_interval_low": lower, f"vs_{name}_interval_high": upper,
            f"vs_{name}_fraction_improved": values.get("fraction_improved"),
            f"vs_{name}_documents_improved": values.get("documents_improved"),
            f"vs_{name}_equal_domain_bits_per_byte": equal_domain.get("bits_per_byte_delta"),
            f"vs_{name}_equal_domain_interval_low": equal_low,
            f"vs_{name}_equal_domain_interval_high": equal_high,
        })
    return result


def milestone_rows(phase, evaluations, checkpoints, writes, segment_headers, known):
    for row in evaluations:
        candidates = checkpoints.get(row["update"], {})
        checkpoint_digest = row.get("restart_checkpoint_sha256")
        checkpoint = candidates.get(checkpoint_digest)
        if checkpoint_digest is None and len(candidates) == 1:
            receipts = writes.get(row["update"], [])
            if len(receipts) == 1 and receipts[0]["segment"] == row.get("applied_segment"):
                manifest, path = next(iter(candidates.items()))
                saved = json.loads((path / "state.json").read_text())
                producer = segment_headers[receipts[0]["segment"]]
                if (saved.get("attempt") == producer.get("attempt")
                        and saved.get("source_commit") == producer.get("source_commit")):
                    checkpoint_digest, checkpoint = manifest, path
        state = json.loads((checkpoint / "state.json").read_text()) if checkpoint else {}
        header = segment_headers.get(row.get("evaluation_segment"), {})
        provenance = state or header
        metadata_phase = provenance.get("phase", phase)
        context = row.get("context", provenance.get("context"))
        targets = state.get("targets_seen")
        if targets is None and metadata_phase == "broad-pretraining" and context and header.get("accumulation"):
            targets = row["update"] * context * header["accumulation"] * header.get("batch_size", 1)
        cumulative = cumulative_targets(state) if state else None
        if metadata_phase == "broad-pretraining":
            cumulative = targets
        training = state or (header if row["evaluation"] != "before" else {})
        info = {"training_commit": training.get("source_commit"), "evaluation_commit": row.get("evaluation_commit"),
                "training_dirty": training.get("source_dirty"), "evaluation_dirty": row.get("evaluation_dirty"),
                "tokenizer_sha256": provenance.get("tokenizer_sha256"),
                "corpus_prefix_sha256": provenance.get("dataset_prefix_sha256"),
                "checkpoint_config": {key: provenance[key] for key in
                                      ("model", "recipe", "schedule", "context", "accumulation") if key in provenance},
                "mlx": provenance.get("mlx"), "python": provenance.get("python"),
                "panel_fingerprint": row.get("panel_fingerprint"), "evaluation_segment": row.get("evaluation_segment")}
        yield ({"checkpoint_sha256": checkpoint_digest,
                "checkpoint_update": row["update"], "phase": metadata_phase,
                "applied_targets": targets, "phase_applied_targets": targets,
                "cumulative_applied_targets": cumulative, "protocol": "routine-language-standard",
                "panel": row.get("language_panel", f"{row['documents']}-routine"), "context": context,
                "depth": 2, "metadata_id": identity(info, known), "evaluation_seconds": None,
                "evaluation_event_id": row["evaluation_event_id"], "evaluation_kind": row["evaluation"]}, row, {})


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_research(name, report, output):
    home = artifact_home()
    config = json.loads((run_path(name) / "config.json").read_text())
    phase = config.get("phase", "qualification")
    known = {}
    performance_rows = []
    segment_headers = {}
    for segment in report["segments"]:
        stream = json_lines(run_path(name) / (segment["segment"] + ".jsonl"))
        header = next(stream)
        segment_headers[segment["segment"]] = header
        info = {key: header.get(key) for key in ("source_commit", "source_dirty", "mlx", "tokenizer_sha256",
                                                "dataset_prefix_sha256", "recipe", "model", "schedule",
                                                "accumulation", "batch_size", "optimizer_metadata")}
        key = identity(info, known)
        performance_rows.extend({"run": name, "phase": header.get("phase"), "metadata_id": key, **row} for row in performance(header, stream, segment))

    checkpoints = defaultdict(dict)
    for directory in (home / "checkpoints" / ("managed-" + name), home / "milestones" / name):
        for path in sorted(directory.glob("*/state.json")):
            if (path.parent / "complete.json").is_file():
                state = json.loads(path.read_text())
                checkpoints[state["update"]][digest(path.parent / "complete.json")] = path.parent
    writes = defaultdict(list)
    for receipt in report["checkpoint_writes"]:
        if "update" in receipt:
            writes[receipt["update"]].append(receipt)
    measurements = list(milestone_rows(phase, report["evaluation_events"], checkpoints, writes, segment_headers, known))
    for path in sorted((home / "private" / "language-depth").glob("review-*.jsonl")):
        for header, depth, totals, paired, event_id in paired_rows(path):
            if header.get("run") != name:
                continue
            info = {key: value for key, value in header.items() if key in (
                "training_commit", "training_dirty", "evaluation_commit", "evaluation_dirty", "tokenizer_sha256",
                "corpus_prefix_sha256", "checkpoint_config", "software", "panel_fingerprint", "precision",
            )}
            common = {key: header[key] for key in ("checkpoint_sha256", "checkpoint_update", "phase", "applied_targets",
                                                   "protocol", "panel", "context")}
            metadata_id = identity(info, known)
            local = header["applied_targets"]
            common["phase_applied_targets"] = local
            cumulative = header.get("cumulative_applied_targets")
            if "cumulative_applied_targets" not in header:
                prior = header.get("base_applied_targets")
                if header["phase"] == "broad-pretraining":
                    cumulative = local
                elif header["phase"] == "context-continuation" and prior is not None:
                    cumulative = prior + local
            common["cumulative_applied_targets"] = cumulative
            measurements.append(({**common, "depth": depth, "metadata_id": metadata_id,
                                  "evaluation_seconds": None, "evaluation_event_id": event_id,
                                  "evaluation_kind": "paired"}, totals, paired))
    unique = {}
    for common, totals, paired in measurements:
        for domain, metrics in [("all", totals), *sorted(totals["by_domain"].items())]:
            key = (common["evaluation_event_id"], common["depth"], domain)
            row = {"run": name, **common, "domain": domain,
                   "mixture_nll_nats_per_target": mixture_nll(totals) if domain == "all" else None, **{
                column: metrics.get(column) for column in ("documents", "targets", "utf8_bytes", "loss_nats",
                                                            "bits_per_original_byte", "perplexity")
            }, **comparison_columns(common["depth"], domain, paired)}
            if row["loss_nats"] is None and "loss_nats_per_target" in metrics:
                row["loss_nats"] = metrics["loss_nats_per_target"] * metrics["targets"]
            if unique.setdefault(key, row) != row:
                raise ValueError(f"conflicting measurements for source event {key}")
    milestones = sorted(unique.values(), key=lambda row: (row["checkpoint_update"], row["protocol"], row["panel"],
                                                          row["context"] or 0, row["evaluation_event_id"],
                                                          row["depth"], row["domain"]))
    output.mkdir(parents=True, exist_ok=True)
    if milestones:
        write_csv(output / "milestones.csv", milestones)
    if performance_rows:
        write_csv(output / "performance.csv", performance_rows)
    (output / "provenance.json").write_text(json.dumps(known, sort_keys=True, indent=2) + "\n")
    ledger = ledger_rows()
    ids = {segment["ledger_row_id"] for segment in report["segments"]}
    own = [row for row in ledger if row["id"] in ids]
    elapsed = preparation = None
    if own:
        first = min(datetime.fromisoformat(row["start_utc"]) for row in ledger)
        last = max(datetime.fromisoformat(row["finish_utc"]) if row["finish_utc"] else
                   datetime.fromisoformat(row["start_utc"]) + timedelta(seconds=row["seconds"]) for row in own)
        elapsed = (last - first).total_seconds()
        preparation = math.fsum(row["seconds"] for row in ledger if
                                row["phase"] in {"data-mixture", "data-qualification", "sft-data", "evaluation-preparation"}
                                and row["finish_utc"] and datetime.fromisoformat(row["finish_utc"]) <= last)
    with (output / "research-log.md").open("w") as stream:
        print("# Cahokia research log\n", file=stream)
        print(f"Run `{name}` · {report['state']} · durable update {report['published_checkpoint_update']}.", file=stream)
        for key in ("observed_attempted_targets", "applied_targets", "durably_checkpointed_targets",
                    "replayed_or_discarded_targets", "fresh_broad_targets", "context_continuation_targets",
                    "repeated_broad_targets_in_continuation", "observed_update_seconds", "ledger_active_seconds"):
            print(f"- {key.replace('_', ' ').capitalize()} `{report[key]}`", file=stream)
        print(f"- Data preparation ledger seconds `{preparation}`", file=stream)
        print(f"- Elapsed campaign wall seconds through the measured worker `{elapsed}`", file=stream)
        print("\nWorker active seconds are counted once per segment. Context continuation can repeat broad text."
              " Milestone applied targets are phase-local. Cumulative targets include verified parent phases."
              " Blank CSV cells and null metadata indicate unavailable historical fields.\n", file=stream)
        for segment in report["segments"]:
            print(f"- `{segment['segment']}` active seconds `{segment['active_seconds']}` · "
                  f"ledger attribution {segment['ledger_attribution']}", file=stream)
        for part in report.get("registered_tranche_exposure") or ():
            print(f"- Tranche {part['part']} · {part['stored_ids']} IDs · first recorded applied update "
                  f"{part['first_applied_update']} · first covering checkpoint {part['first_durable_update']}", file=stream)
        print("\nSee the checked-in progress and qualification reports for research decisions and interventions.\n"
              "\n## Shared provenance\n\n```json", file=stream)
        print(json.dumps(known, sort_keys=True, indent=2), file=stream)
        print("```", file=stream)
    return {"milestone_rows": len(milestones), "performance_rows": len(performance_rows)}
