"""Publish allowlisted measurements from a contiguous Cahokia II training history."""

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.data.events import BATCH, FAMILIES, stream_at
from cahokia.runtime.report import json_lines
from cahokia.runtime.supervisor import run_path

COLUMNS = ("update", "stream", "depth", "context", "useful_targets", "program_fields", "predicted_programs",
           "loss", "gradient_norm", "clip_scale", "lr_fraction", "update_seconds", "forward_backward_seconds",
           "gradient_norm_seconds", "optimizer_seconds", "data_seconds", "peak_bytes")


def collect(last, ledger):
    rows, checkpoints, starts, evaluations = [], [], [], []
    identity = None
    text = events = mastery = 0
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
        current = {k: header[k] for k in ("sources", "model", "rates", "dataset_prefix_sha256", "mlx",
                                         "tokenizer_sha256", "module_sha256", "events", "ns_steps",
                                         "recipe", "context", "accumulation", "warmup_updates", "registered_ids")}
        if identity is None:
            identity = current
        elif identity != current:
            raise ValueError("bound training sources, setup or corpus changed")
        if starts:
            previous = starts[-1]
            charge = ledger.execute(
                "SELECT seconds FROM compute WHERE id=? AND phase='managed-ii-broad' AND outcome='completed'",
                (previous["ledger_row"],)).fetchone()
            if charge is None:
                raise ValueError("missing completed training session")
            previous["charged_seconds"] = charge[0]
        starts.append({"from_update": header["start_update"], "ledger_row": int(header["ledger_row_id"]),
                       "commit": header["source_commit"], "registered_ids": int(header["registered_ids"])})
        restored = not header["start_update"]
        for row in records:
            if "useful_targets" in row:
                if row["update"] > last:
                    break
                if not restored or row["update"] != len(rows)+1:
                    raise ValueError("invalid update history")
                if row["stream"] == "mastery" and mastery == len(rows):
                    expected = ("mastery", 0, 2)
                    mastery += 1
                else:
                    procedure, index, depth = stream_at(len(rows) - mastery)
                    if procedure:
                        expected = ("events", index, depth)
                        events += BATCH
                    else:
                        expected = ("text", text, depth)
                        if row["useful_targets"] != header["context"] * header["accumulation"]:
                            raise ValueError("incorrect natural target count")
                        text += row["useful_targets"]
                if (row["stream"], row["cursor"], row["depth"]) != expected:
                    raise ValueError("unmatched stream cursor or depth")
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
                if (not checkpoints or checkpoints[-1]["digest"] != row["verified"]
                        or checkpoints[-1]["update"] != len(rows)
                        or (row["next_source_cursor"], row["next_event_cursor"]) != (text, events)):
                    raise ValueError("restore digest mismatch")
                restored = True
                starts[-1].update(verified=row["verified"], text_cursor=text, event_cursor=events)
            if "evaluation" in row and row["update"] <= last:
                event = {k: float(row[k]) for k in ("update", "bits_per_original_byte", "perplexity", "mixture_nll")}
                event["domains"] = {k: float(row["by_domain"][k]["bits_per_original_byte"])
                                    for k in ("educational", "code", "encyclopedic")}
                event["development"] = {k: int(row["events"]["all"][k]) for k in
                                        ("cases", "exact", "terminated", "calls", "canonical", "correct_value")}
                evaluations.append(event)
    if last < 1 or last != len(rows):
        raise ValueError("requested boundary not available")
    digests = {"tokenizer": identity["tokenizer_sha256"], "module": identity["module_sha256"],
               "last_part": identity["dataset_prefix_sha256"][-1]}
    if not all(re.fullmatch("[0-9a-f]{64}", v) for v in digests.values()):
        raise ValueError("invalid data or module identity")
    return rows, dict(through=last, segments=starts, saves=checkpoints, evaluations=evaluations,
                      parts=len(identity["dataset_prefix_sha256"]), sha256=digests)


def capacities(parts, tip):
    base = artifact_home() / "data"
    lengths = (1024, 2048, 4096, 8192, 12288, 16384)
    counts = {k: dict(documents=0, windows=0) for k in lengths}
    for i in range(parts):
        folder = base / ("broad-v1" if i == 0 else f"broad-v1-{i:06d}")
        manifest = (folder / "manifest.json").read_bytes()
        doc = json.loads(manifest)
        if i and doc["parent_sha256"] != parent:
            raise ValueError("broken corpus chain")
        parent = hashlib.sha256(manifest).hexdigest()
        index = (folder / "train.index").read_bytes()
        if hashlib.sha256(index).hexdigest() != doc["sha256"]["train.index"]:
            raise ValueError("index checksum mismatch")
        for _, n, _, _ in struct.iter_unpack("<QQQI", index):
            for k in lengths:
                if n > k:
                    counts[k]["documents"] += 1
                    counts[k]["windows"] += (n-1)//k
    if parent != tip:
        raise ValueError("index inventory differs from the training prefix")
    return counts


def numeric(source, fields):
    result = {key: source[key] for key in fields.split()}
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in result.values()):
        raise ValueError("non-numeric observation")
    return result


def language(source):
    fields = "documents targets utf8_bytes loss_nats loss_nats_per_target perplexity bits_per_original_byte"
    domains = {name: numeric(source["by_domain"][name], fields)
               for name in ("educational", "encyclopedic", "code")}
    return {**numeric(source, fields), "by_domain": domains}


def collect_reviews(ledger, requested, saves):
    """Select exact local ledger IDs, including incomplete attempts. No prompts or decoded outputs."""
    reviews = []
    for path in sorted((artifact_home() / "runs" / "ii-reviews").glob("*.jsonl")):
        rows = list(json_lines(path))
        if not rows:
            continue
        header = rows[0]
        match = ledger.execute(
            "SELECT id, seconds, outcome FROM compute WHERE phase='ii-checkpoint-review' "
            "AND start_utc <= ? AND finish_utc >= ?", (header["utc"], header["utc"])).fetchone()
        if not match or match[0] not in requested:
            continue
        number, seconds, outcome = match
        if header["dirty"] or (header["update"], header["state"]) not in saves:
            raise ValueError("review does not identify a clean checkpoint")
        complete = rows[-1].get("unchanged") is True
        if complete != (outcome == "completed") or outcome not in ("failed", "completed"):
            raise ValueError("ambiguous review outcome")
        entry = dict(ledger_row=number, charged_seconds=seconds, outcome=outcome, unchanged_verified=complete,
                     **numeric(header, "update targets"), measurements=[])
        for field in ("checkpoint", "state", "source", "evaluation_source", "review_sha256"):
            length = 40 if field.endswith("source") else 64
            if not re.fullmatch(f"[0-9a-f]{{{length}}}", header[field]):
                raise ValueError("bad review source identity")
            entry[field] = header[field]
        for row in rows[1:]:
            if "language" in row:
                if not re.fullmatch("[0-9a-f]{64}", row["panel"]):
                    raise ValueError("bad panel identity")
                values = dict(panel=row["panel"], language=language(row["language"]), subset=language(row["subset"]),
                              **numeric(row, "depth mixture_nll max_reference_delta"))
            elif "events" in row:
                fields = ("cases calls required false_calls canonical execution_ok correct_value "
                          "terminated exact seconds time_to_first execution_seconds")
                values = dict(events={k: numeric(row["events"][k], fields) for k in ("all", *FAMILIES)},
                              **numeric(row, "depth"))
            elif "length" in row:
                values = numeric(row, "depth length nll gradient_norm peak_bytes forward_backward_seconds")
                values.update(numeric(row["system"], "on_ac swap_used_mib thermal_warning"))
            elif "document_path_relative_rms" in row:
                values = numeric(row, "depth document_path_relative_rms")
            elif row.get("unchanged") is True:
                continue
            else:
                raise ValueError("unknown review record")
            entry["measurements"].append(values)
        reviews.append(entry)
    if sorted(r["ledger_row"] for r in reviews) != sorted(set(requested)):
        raise ValueError("missing or duplicate review receipts")
    return reviews


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--reviews", nargs="+", type=int)
    args = parser.parse_args()
    with closing(sqlite3.connect(f"{(artifact_home() / 'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
        rows, info = collect(args.through, ledger)
        if args.reviews:
            info["reviews"] = collect_reviews(ledger, args.reviews, {(s["update"], s["digest"]) for s in info["saves"]})
    info["independent_length_capacity"] = capacities(info["parts"], info["sha256"]["last_part"])
    destination = Path(__file__).resolve().parents[1] / "docs/figures/ii-opening"
    with destination.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    destination.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
