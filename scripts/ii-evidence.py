"""Publish allowlisted measurements from a contiguous Cahokia II training history."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sqlite3
import statistics
import struct
from contextlib import closing
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.program import OPS, ProgramEngine
from cahokia.data import events as event_source
from cahokia.data.events import BATCH, FAMILIES, event as development_event, stream_at
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.depth_review import compare_documents
from cahokia.eval.ii_transfer import coverage
from cahokia.runtime import ii_migration as migration, ii_refinement as refined
from cahokia.runtime import ii_transition as transition
from cahokia.runtime.ii_health import describe
from cahokia.runtime.report import json_lines
from cahokia.runtime.supervisor import run_path

COLUMNS = ("update", "stream", "depth", "context", "useful_targets", "program_fields", "predicted_programs",
           "loss", "gradient_norm", "clip_scale", "lr_fraction", "update_seconds", "forward_backward_seconds",
           "gradient_norm_seconds", "optimizer_seconds", "data_seconds", "peak_bytes")


def collect(last, ledger, periodic=False):
    rows, checkpoints, starts, evaluations = [], [], [], []
    identity = None
    generator_hash = hashlib.sha256(Path(event_source.__file__).read_bytes()).hexdigest()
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
        if periodic and (header["events"] not in (event_source.SCHEMA, transition.VERSION, refined.VERSION)
                         or header["sources"]["data/events.py"] != generator_hash):
            raise ValueError("cannot reconstruct events from a different generator")
        current = {k: header[k] for k in ("sources", "model", "rates", "dataset_prefix_sha256", "mlx",
                                         "tokenizer_sha256", "module_sha256", "events", "ns_steps",
                                         "recipe", "context", "accumulation", "warmup_updates", "registered_ids")}
        if "curriculum_parent" in header:
            current["curriculum_parent"] = header["curriculum_parent"]
        if header["events"] == refined.VERSION:
            current.update({k: header[k] for k in refined.IDENTITY})
        if identity is None and header["events"] != event_source.SCHEMA:
            raise ValueError("missing original event stream")
        if identity is None:
            identity = current
        elif identity["events"] != current["events"]:
            root = Path(event_source.__file__).resolve().parents[1]
            if current["events"] == refined.VERSION:
                if (len(rows) != migration.UPDATE or events != refined.START
                        or checkpoints[-1]["digest"] != migration.DIGEST
                        or refined.refine(identity, root) != current):
                    raise ValueError("invalid II.1 intervention")
            elif (len(rows) != transition.UPDATE or events != transition.START
                  or checkpoints[-1]["digest"] != transition.DIGEST
                  or transition.successor(identity, root) != current):
                raise ValueError("invalid curriculum intervention")
            identity = current
        elif identity != current:
            chain = identity["dataset_prefix_sha256"]
            if (current["dataset_prefix_sha256"][:len(chain)] != chain
                    or len(current["dataset_prefix_sha256"]) <= len(chain)
                    or current["registered_ids"] <= identity["registered_ids"]
                    or any(identity[k] != v for k, v in current.items()
                           if k not in ("dataset_prefix_sha256", "registered_ids"))):
                raise ValueError("bound training sources, setup or corpus prefix changed")
            identity = current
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
        if current["events"] == transition.VERSION:
            starts[-1].update(curriculum=transition.VERSION, parent=current["curriculum_parent"])
        if current["events"] == refined.VERSION:
            starts[-1].update(curriculum=refined.VERSION, parent=migration.MANIFEST,
                              representation=current["representation"], objective=current["objective_id"])
        restored = not header["start_update"]
        for line, row in enumerate(records, start=2):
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
                public = {key: row[key] for key in COLUMNS}
                if periodic:
                    public.update(numeric(row, "cursor recurrent_grad_norm gate_grad_norm active_bytes"))
                if row["stream"] == "events" and current["events"] in (transition.VERSION, refined.VERSION):
                    if current["events"] == refined.VERSION and row["predicted_programs"]:
                        raise ValueError("incorrect II.1 supervision schedule")
                    public.update(numeric(row, "cursor rejected_pairs longest required_calls"))
                rows.append(public)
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
                if periodic:
                    if row["update"] != len(rows) or row["evaluation"] not in ("periodic", "after"):
                        raise ValueError("unknown or misaligned worker evaluation")
                    fields = "cases exact terminated calls required false_calls canonical execution_ok correct_value"
                    event.update(language=language(row), text_targets=text, fresh_examples=events,
                                 ledger_row=starts[-1]["ledger_row"], line=line, kind=row["evaluation"],
                                 development=numeric(row["events"]["all"], fields),
                                 families={k: numeric(row["events"][k], fields) for k in FAMILIES})
                evaluations.append(event)
    if last < 1 or last != len(rows):
        raise ValueError("requested boundary not available")
    if periodic:
        charge = ledger.execute(
            "SELECT seconds FROM compute WHERE id=? AND phase='managed-ii-broad' AND outcome='completed'",
            (starts[-1]["ledger_row"],)).fetchone()
        # Never assign a whole session's charge to a partial historical cutoff.
        if charge and checkpoints and checkpoints[-1]["update"] == last and evaluations and (
                evaluations[-1]["update"], evaluations[-1]["kind"]) == (last, "after"):
            starts[-1]["charged_seconds"] = charge[0]
    digests = {"tokenizer": identity["tokenizer_sha256"], "module": identity["module_sha256"],
               "last_part": identity["dataset_prefix_sha256"][-1]}
    if not all(re.fullmatch("[0-9a-f]{64}", v) for v in digests.values()):
        raise ValueError("invalid data or module identity")
    return rows, dict(through=last, segments=starts, saves=checkpoints, evaluations=evaluations,
                      parts=len(identity["dataset_prefix_sha256"]), sha256=digests)


def profile(rows):
    """Warmup means first observation of each stream and depth in this process."""
    groups, cold = {}, []
    for r in rows:
        k = r["stream"]+str(r["depth"])
        if k not in groups:
            cold.append(r)
            groups[k] = []
        else:
            groups[k].append(r)

    def timing(block):
        fields = ("update_seconds", "data_seconds", "forward_backward_seconds",
                  "gradient_norm_seconds", "optimizer_seconds")
        return dict(updates=len(block), **{k: sum(r[k] for r in block) for k in fields})

    return dict(first=timing(cold), by_depth={k: timing(v) for k, v in groups.items()})


def windows(rows, history, ledger):
    """Closed training segments only. Validate the migration against the prior qualification."""
    import runpy
    from cahokia.runtime.ii_window import BASE, LIMITS

    count_sources = runpy.run_path(str(Path(__file__).with_name("audit-dynamics.py")))["source_counts"]

    def recency(header, end):
        recent = [r for r in rows[:int(end)] if r["stream"] == "text"][-100:]
        count_sources(header, recent)
        gap = next((j for j, r in enumerate(reversed(recent)) if r["source_counts"]["code"]), len(recent))
        return dict(gap=gap, fractions={str(n): sum(r["source_counts"]["code"] for r in recent[-n:])/(4096*n)
                                        for n in (1, 5, 20, 100)})

    if history["through"] <= migration.UPDATE:
        raise ValueError("expected an II.1 endpoint")
    segments, charges = [], 0.
    starts = history["segments"]
    for i, entry in enumerate(starts):
        start = entry["from_update"]
        if start < transition.UPDATE:
            continue
        end = starts[i+1]["from_update"] if i+1 < len(starts) else history["through"]
        steps = rows[start:end]
        events = [r for r in steps if r["stream"] == "events"]
        text = [r for r in steps if r["stream"] == "text"]
        saves = [r for r in history["saves"] if start < r["update"] <= end]
        evals = [r for r in history["evaluations"] if start < r["update"] <= end]
        session = ledger.execute("SELECT pid, start_utc, seconds FROM compute WHERE id=? "
                                 "AND phase='managed-ii-broad' AND outcome='completed'",
                                 (entry["ledger_row"],)).fetchone()
        if not session or saves[-1]["update"] != end:
            raise ValueError("not a durable closed segment")
        pid, utc, charge = session
        path, = run_path("cahokia-ii").glob(f"*-{pid}-hybrid.jsonl")
        header, restore, *log = json_lines(path)
        if (header["ledger_start_utc"] != utc or header["ledger_row_id"] != entry["ledger_row"]
                or log[-1].get("update", end) != end or ("checkpoint" not in log[-1] and not evals)
                or sum("useful_targets" in r for r in log) != len(steps)
                or list(restore["next"]) != list(stream_at(start-restore["mastery_updates"]))):
            raise ValueError("incomplete segment")
        for event in evals:
            event["recent_code"] = recency(header, event["update"])
        if start == transition.UPDATE:
            prior = [dict(update=e["update"], bpb=e["domains"]["code"], **recency(header, e["update"]))
                     for e in history["evaluations"] if 35000 <= e["update"] <= migration.UPDATE]
            parent = recency(header, migration.UPDATE)
        k = header.get("refinement_window", "mixed")
        if start >= migration.UPDATE:
            migrations = [r["migration"] for r in log if "migration" in r]
            if start == migration.UPDATE:
                record = json.loads(refined.record_path(header["sources"]).read_bytes())
                if (migrations != [record["migration"]] or record["commit"] != entry["commit"]
                        or record["migration"]["original"] != entry["verified"]):
                    raise ValueError("different migration")
            elif migrations:
                raise ValueError("repeated migration")
            charges += charge
            if (header["scheduled_broad_seconds"] != BASE+LIMITS[k] or charges > LIMITS[k]
                    or log[-1].get("evaluation") != "after"):
                raise ValueError("window or outgoing measurement mismatch")
        samples = [r["system"] for r in log if "system" in r]
        swaps = [s["swap_used_mib"] for s in samples]
        sync = sum(r["update_seconds"] for r in steps)
        target_count = sum(r["useful_targets"] for r in text)
        segments.append(dict(**entry, window=k, through=end, seconds=charge, saves=saves, evaluations=evals,
                             receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             first_depth=steps[0]["depth"], first_stream=steps[0]["stream"],
                             text=describe(text), events=describe(events), profile=profile(steps),
                             calls=sum(r["required_calls"] for r in events),
                             selected_batches=sum(r["predicted_programs"] for r in events),
                             peak_bytes=max(r["peak_bytes"] for r in steps),
                             memory_samples=len(samples), swap_mib=[min(swaps), max(swaps), swaps[-1]],
                             thermal_warnings=sum(bool(s["thermal_warning"]) for s in samples),
                             seconds_synchronized=sync, seconds_data=sum(r["data_seconds"] for r in steps),
                             seconds_saving=sum(s["seconds"] for s in saves),
                             charged_targets_s=target_count/charge, synchronized_targets_s=target_count/sync))
    return dict(through=history["through"], sha256=history["sha256"], segments=segments,
                parent_recency=parent, prior_python=prior, refinement_seconds=charges)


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


def after_events(rows):
    """Descriptive same-depth contrasts using the pre-existing random event slot."""
    fresh = [r for r in rows if r["stream"] != "mastery"]
    eligible = []
    at_end = warmup = 0
    for i in range(0, len(fresh)-19, 20):
        block = fresh[i:i+20]
        pos, = [j for j, row in enumerate(block) if row["stream"] == "events"]
        if block[0]["lr_fraction"] < 1:
            warmup += 1
        elif pos == 19:
            at_end += 1
        else:
            following = block[pos+1]
            controls = [r for r in block if r["stream"] == "text" and r is not following
                        and r["depth"] == following["depth"]]
            if not controls:
                raise ValueError("no same-depth text reference")
            eligible.append([following, *controls])
    result = dict(blocks=len(eligible), warmup_blocks=warmup, last_slot_blocks=at_end,
                  incomplete_steps=len(fresh)%20)
    if not eligible:
        return result
    # Freeze the realized losses and depth schedule. Move the label within the
    # same block and depth. This is a reference distribution, not a new trajectory.
    for name, metric in (("nll", lambda r: r["loss"]), ("gradient_norm", lambda r: r["gradient_norm"]),
                         ("clipped", lambda r: float(r["clip_scale"] < 1))):
        contrasts = []
        for group in eligible:
            values = list(map(metric, group))
            total = sum(values)
            contrasts.append([v-(total-v)/(len(values)-1) for v in values])
        rng = random.Random(193)
        observed = statistics.mean(v[0] for v in contrasts)
        draws = sorted(sum(rng.choice(v) for v in contrasts)/len(contrasts) for _ in range(2000))
        result[name] = dict(mean_difference=observed, shuffled_95=[draws[50], draws[1950]])
        if name == "nll":
            # The measured placement comes first in each block, then other placements in text order.
            result[name]["placement_contrasts"] = [[round(v, 9) for v in values] for values in contrasts]
    return result


def event_followup(rows):
    """Fixed, disjoint windows. Never score part of the forward window."""
    if len(rows) < 2285:
        return {}
    result = {"discovery_through_2285": after_events(rows[:2285])}
    if len(rows) >= 3097:
        if rows[2497]["update"] != 2498 or rows[3096]["update"] != 3097:
            raise ValueError("unmatched confirmation window")
        result["forward_2498_to_3097"] = after_events(rows[2497:3097])
    return result


def dynamics(rows):
    """Fixed size aggregate summaries. No training examples or raw event records."""
    def rates(group):
        s = sum(r["update_seconds"] for r in group)
        return dict(updates=len(group), synchronized_seconds=s, targets=sum(r["useful_targets"] for r in group),
                    **{k: sum(r[k] for r in group) for k in
                       ("forward_backward_seconds", "optimizer_seconds", "gradient_norm_seconds", "data_seconds")})

    text = [r for r in rows if r["stream"] == "text"]
    events = [r for r in rows if r["stream"] == "events"]
    output = {"after_events": event_followup(rows), "peak_bytes": max(r["peak_bytes"] for r in rows),
              "timing": {"text": rates(text),
              "events": rates(events), "all": rates(rows)}, "streams": {}}
    for depth in (1, 2, 3):
        output["timing"][f"text_depth_{depth}"] = rates([r for r in text if r["depth"] == depth][1:])
    for name, group, width in (("text", text, 100), ("events", events, 10),
                               ("canonical", [r for r in events if not r["predicted_programs"]], 5),
                               ("writer", [r for r in events if r["predicted_programs"]], 5)):
        windows = []
        # Never average an old-recipe step into the first post-transition bin.
        split = next((i for i, row in enumerate(group) if row["update"] > transition.UPDATE), len(group))
        for start in (*range(0, split, width), *range(split, len(group), width)):
            block = group[start:min(start+width, split) if start < split else start+width]
            windows.append(dict(first=block[0]["update"], last=block[-1]["update"], n=len(block),
                                loss=statistics.mean(r["loss"] for r in block),
                                clipped=sum(r["clip_scale"] < 1 for r in block),
                                median_scale=statistics.median(r["clip_scale"] for r in block)))
        output["streams"][name] = dict(total=describe(group), recent=describe(group[-100:]), windows=windows)
    return output


def vector(values, length):
    if len(values) != length or any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
        raise ValueError("invalid numeric vector")
    return values


def decisions(data):
    selection = data["selection"]
    fields = ("n calls call_rate median_rank immediate_end marker_p marker_logit marker_rank marker_margin "
              "marker_nll end_p entropy terminated empty invalid length exact")
    result = {k: numeric(selection[k], fields) for k in ("required", "unnecessary")}
    result.update(numeric(selection, "probability_gap auc"), **numeric(data, "depth"))
    calls = [c for c in data["cases"] if c["required"]]
    if len(calls) != result["required"]["n"]:
        raise ValueError("inconsistent required-call support")
    for key in ("supplied_marker", "autonomous_writer"):
        programs = [c[key] for c in calls if key in c]
        summary = {"n": len(programs)}
        for k in ("empty", "correct_value", "wrong_value", "exact_program", "alternative_value_match",
                  "consistent_alternative", "correct_length", "registers", "correct_registers"):
            summary[k] = sum(numeric(p, k)[k] for p in programs)
        for k in ("matches", "fields"):
            summary[k] = [sum(vector(p[k], 3)[i] for p in programs) for i in range(3)]
        for k in ("ok", "overflow", "invalid", "unavailable"):
            summary[k] = sum(p["status"] == k for p in programs)
        result[key] = summary
    for k in ("correct_despite_wrong", "wrong_despite_correct"):
        result[k] = sum(numeric(c, k)[k] for c in calls)
    for group, cases in (("required_results", calls), ("signed_readout", data["readout"])):
        result[group] = {}
        for key in ("canonical", "unavailable", "writer", "flipped_0", "flipped_15", "flipped_31",
                    "irrelevant_event", "alternative_result", "relevant_time"):
            pairs = [(c["forced"][key], c["forced"]["canonical"]) for c in cases if key in c["forced"]]
            if not pairs:
                continue
            sums = {k: sum(numeric(a, k)[k] for a, _ in pairs)
                    for k in ("targets", "nll", "exact", "changed", "returned_value_echo")}
            sums.update(n=len(pairs))
            if key != "relevant_time":
                sums["mean_delta_nats"] = statistics.mean(a["nll"]-b["nll"] for a, b in pairs)
            result[group][key] = sums
    return result


def mechanism_metric(row):
    """Only named aggregate cells. Never export per-example records, program outputs or token arrays."""
    from cahokia.eval import ii_crossed, temporal

    key, = row.keys()
    raw = row[key]
    from cahokia.eval import ii_transfer

    digest = {"execution_profile": ii_transfer.FROZEN_SHA256,
              "resolution": temporal.FROZEN_SHA256}.get(key, ii_crossed.FROZEN)
    depth = raw["depth"]
    if raw["sha256"] != digest or depth not in (1, 2, 3):
        raise ValueError("unexpected diagnostic identity")
    result = dict(depth=depth, sha256=digest)
    if key == "resolution":
        groups = {}
        for family in ("clock", "records"):
            for timing in ("before", "after"):
                group = family+"/"+timing
                stages = ["features", "answer_logits"]
                if family == "records":
                    stages.extend(("writer", "call_logits"))
                for i in range(1, depth+1):
                    stages.extend(f"pass_{i}_{layer}" for layer in ("fp32", "bf16", "anchor_plus_clock", "input", "hidden"))
                groups[group] = {}
                for stage in stages:
                    fields = "n identical l2_sum max_sum changed_sum"
                    if stage.endswith("logits"):
                        fields += " greedy_flip_sum"
                    if stage == "writer":
                        fields += " tape_changed"
                    groups[group][stage] = numeric(raw["groups"][group][stage], fields)
        result["groups"] = groups
    elif key == "crossed":
        base = "n called terminated exact correct_program_value"
        result["rotation"] = {f"{i}/{j}": numeric(raw["rotation"][f"{i}/{j}"], base)
                              for i in range(4) for j in range(2)}
        cells, effects = {}, {}
        for family in ("add", "lookup"):
            fields = base+" changed improved regressed"
            fields += (" supplied_changed supplied_exact supplied_nll supplied_delta supplied_targets"
                       if family == "add" else " direct_nll direct_delta direct_targets")
            for span in ("0/0", "0/1", "1/0", "1/1"):
                for clock in ("both", "neither", "utc", "elapsed"):
                    label = f"{family}/{span}/{clock}"
                    cells[label] = numeric(raw["cells"][label], fields)
        for name in sorted({k[0] for k, _ in ii_crossed.contrasts()}):
            for kind in ("pair", "natural", "value", "metadata", "status"):
                label = name+"/"+kind
                if label not in raw["contrasts"]:
                    continue
                fields = ("n exact terminated echoed magnitude_error_sum digits_value_match nll tokens "
                          "foil_nll foil_tokens margin prefer_target ties integer sign_errors matched_digits digits")
                if kind == "pair":
                    fields = "n changed both_exact"
                elif kind != "natural":
                    fields += " changed shift"
                effects[label] = numeric(raw["contrasts"][label], fields)
        result.update(cells=cells, contrasts=effects)
    else:
        def comparison(value):
            fields = "objective error fields_nll "+" ".join(f"{k}_{suffix}" for k in
                ("assistant", "marker", "nonmarker", "opcode", "lhs", "rhs") for suffix in ("sum", "nll", "targets"))
            summary = dict(canonical=numeric(value["canonical"], fields),
                           alternative=numeric(value["alternative"], fields))
            for name in ("gradients", "answer_gradients"):
                if name == "answer_gradients" and name not in value:
                    continue
                gradients = {}
                for k in ("writer", "reader", "message", "embedding", "clock", "shared"):
                    data = value[name][k]
                    gradients[k] = numeric(data, "base_l2 other_l2 difference_l2")
                    gradients[k]["cosine"] = None if data["cosine"] is None else numeric(data, "cosine")["cosine"]
                summary[name] = gradients
            return summary

        if key == "execution_profile":
            if raw["n"] != 28 or raw["trials"] != 10:
                raise ValueError("unexpected timing support")
            result.update(n=28, trials=10, shorter=comparison(raw["shorter"]), invalid=comparison(raw["invalid"]),
                          seconds=numeric(raw["seconds"], "proposal host decode checked_wasm features projection"))
            return {key: result}
        result["batches"] = []
        for (index, _), item in zip(ii_crossed.development_batches(), raw["batches"], strict=True):
            if item["start"] != index:
                raise ValueError("gradient batch mismatch")
            group = dict(start=index, full=comparison(item["full"]), unavailable=comparison(item["unavailable"]))
            for k in ("correct", "incorrect", "invalid"):
                group[k] = numeric(item[k], "n")
                if group[k]["n"]:
                    group[k]["comparison"] = comparison(item[k]["comparison"])
            if "mask_sensitivity" in item:
                group["mask_sensitivity"] = comparison(item["mask_sensitivity"])
            result["batches"].append(group)
    return {key: result}


def review_metric(row):
    if "places" in row:
        from cahokia.eval.ii_places import FROZEN
        from cahokia.eval.ii_crossed import contrasts
        r = row["places"]
        depth = r["depth"]
        if depth not in (1, 2, 3) or r["sha256"] != FROZEN:
            raise ValueError("unknown transfer measurement")
        counts = {}
        for key in ("small", "reserved"):
            for label in ("natural", "intervention"):
                cell = key+"/"+label
                fields = ("n exact terminated echoed magnitude_error_sum digits_value_match nll tokens "
                          "foil_nll foil_tokens margin prefer_target ties integer sign_errors matched_digits digits")
                counts[cell] = numeric(r["outcomes"][cell], fields)
                if counts[cell]["n"] != 64:
                    raise ValueError("wrong transfer support")
        stages = ["bf16", "fp32", "suffix_input", "normalized", "logits"]
        stages.extend(f"pass_{i}_{stage}" for i in range(2, depth+1) for stage in ("input", "hidden"))
        fields = "n logits/flip "+" ".join(f"{s}/{k}" for s in stages for k in ("l2", "same"))
        keys = sorted({k for (k, _), _ in contrasts() if k != "equivalent"} | {"status"})
        transport = {k: numeric(r["transport"][k], fields) for k in keys}
        if any(c["n"] != 8 for c in transport.values()):
            raise ValueError("wrong contrast support")
        return {"places": dict(depth=depth, sha256=FROZEN, outcomes=counts, transport=transport)}
    if row.keys() & {"crossed", "resolution", "signal", "execution_profile"}:
        return mechanism_metric(row)
    if "probes" in row:
        from cahokia.eval.ii_probes import SHA256
        r = row["probes"]
        if r["panel"]["sha256"] != SHA256:
            raise ValueError("unexpected exploratory protocol")
        binding = {k: numeric(r["binding"][k], "n called exact verified_required pairs invariant both_exact")
                   for k in ("direct", "call")}
        reads = {}
        for family in ("adjacent", "low_bit", "sign", "zero", "equivalent"):
            group = r["readout"][family]
            fields = "n exact echo terminated target_nll targets integer sign_errors matched_digits digits"
            reads[family] = {"matched": numeric(group["matched"], "n changed both_exact")}
            if family != "equivalent":
                fields += " foil_nll foil_targets prefer_reference tie log_odds_sum"
                reads[family]["intervention"] = numeric(group["intervention"], fields+" changed margin_shift_sum")
            reads[family]["natural"] = numeric(group["natural"], fields)
        return dict(probes=SHA256, binding=binding, readout=reads, **numeric(r, "depth"))
    if "messages" in row:
        from cahokia.eval.ii_message import MODES, VERSION
        r = row["messages"]
        if r["version"] != VERSION or not re.fullmatch("[0-9a-f]{64}", r["panel"]):
            raise ValueError("unknown message diagnostic")
        effects = {}
        for mode in MODES[1:]:
            source = r["contrasts"][mode]
            language = source["language"]["corpus"]
            effects[mode] = {"language": {**numeric(language, "bits_per_byte_delta documents documents_improved"),
                                          "paired_bootstrap_95": vector(language["paired_bootstrap_95"], 2)}}
            for key in ("autonomous", "canonical"):
                group = source[key]
                effects[mode][key] = numeric(group, "scenarios")
                for field in (("exact", "correct_selection") if key == "autonomous" else ("exact",)):
                    effect = group[field]
                    fields = "before after improved regressed unchanged_pass unchanged_fail delta constant_difference"
                    effects[mode][key][field] = dict(**numeric(effect, fields), paired_ci95=vector(effect["paired_ci95"], 2))
        fields = "positions anchor_rms message_rms message_to_anchor relative_change cosine"
        regions = [f"{name}/pass_{j}" for name in ("language", "prompt", "marker", "answer")
                   for j in range(2, r["depth"]+1)]
        return dict(messages=VERSION, contrasts=effects, panel=r["panel"],
                    **numeric(r, "depth language_targets unchanged_writer_cases"),
                    language_nats=numeric(r["language_nats"], " ".join(MODES)),
                    canonical_loss={m: numeric(r["canonical_loss"][m], "nll targets") for m in MODES},
                    changed={m: numeric(r["changed"][m], "response canonical_response") for m in MODES},
                    activations={m: {k: numeric(r["activations"][m][k], fields) for k in regions} for m in MODES})
    if "diagnostics" in row:
        return {"decisions": decisions(row["diagnostics"])}
    if "outgoing_parity" in row:
        fields = "ledger_row update max_nats_per_target"
        if "event_cases" in row["outgoing_parity"]:
            fields += " event_cases"
        return {"outgoing_parity": numeric(row["outgoing_parity"], fields)}
    if "depth_transition" in row:
        return {**numeric(row, "from_depth to_depth"),
                "depth_transition": numeric(row["depth_transition"], "first_agree fixed harmed exact_delta")}
    if "paired_depth" in row:
        def effect(d):
            return {**numeric(d, "bits_per_byte_delta documents documents_improved documents_tied documents_worse"),
                    "paired_bootstrap_95": vector(d["paired_bootstrap_95"], 2)}
        return {"paired_depth": {pair: {k: effect(row["paired_depth"][pair][k]) for k in ("corpus", "equal_domain")}
                                 for pair in ("2-1", "3-2", "3-1")}}
    if "transfer" in row:
        from cahokia.eval import ii_transfer
        r = row["transfer"]
        if r["sha256"] != ii_transfer.FROZEN_SHA256 or (r["scenarios"], r["cases"]) != (84, 224):
            raise ValueError("changed program transfer panel")
        scores = {}
        for key in ii_transfer.FAMILIES:
            group = r["families"][key]
            if group["scenarios"] != 28:
                raise ValueError("incomplete program transfer group")
            scores[key] = dict(scenarios=28, **{k: vector(group[k], 3) for k in ii_transfer.metrics(key)})
        return {"transfer": scores, "sha256": ii_transfer.FROZEN_SHA256, **numeric(r, "depth cases scenarios")}
    if "temporal" in row:
        from cahokia.eval.temporal import FROZEN_SHA256
        r = row["temporal"]
        if r["sha256"] != FROZEN_SHA256:
            raise ValueError("unknown temporal panel")
        fields = ("individual core matched correct_transition incorrect_transition unchanged_or_invalid "
                  "irrelevant_invariance irrelevant_both_correct boundary equal missing").split()
        scores = {}
        for key in ("clock", "records"):
            family = r["families"][key]
            metrics = fields + (["operand_selection"] if key == "records" else [])
            scores[key] = dict(numeric(family, "scenarios"), **{k: vector(family[k], 3) for k in metrics})
        return {"temporal": scores, "sha256": FROZEN_SHA256, **numeric(r, "depth cases scenarios")}
    if "numerics" in row:
        return {"numerics": numeric(row["numerics"], "depth length peak_bytes hidden_relative packed_nll tiled_nll "
                "gradient_relative gradient_cosine leaves tail_relative writer_relative marker_relative "
                "prefill_positions prefill_seconds incremental_positions incremental_seconds logical_slot_bytes")}
    if "curriculum" in row:
        r = row["curriculum"]
        return {"curriculum": numeric(r, "cursor predicted depth longest calls assistant_targets marker_targets "
                                       "opcode_targets lhs_targets rhs_targets forward_nll differentiated_nll "
                                       "forward_error differentiated_error assistant_nll fields_nll")}
    if "recurrence" in row:
        r = row["recurrence"]
        metrics = numeric(r, "depth cases")
        metrics["bindings"] = [numeric(b, "distractors pairs mean_token_gap both_preferred mean_new_over_old")
                               for b in r["bindings"]]
        terms = " ".join(f"{k}_{s}" for k in ("assistant", "marker", "nonmarker", "opcode", "lhs", "rhs")
                         for s in ("targets", "sum", "nll"))
        for mode in ("canonical", "predicted"):
            metrics[mode] = numeric(r[mode], terms + " fields_nll")
            if "forward_error" in r[mode]:
                metrics[mode].update(numeric(r[mode], "forward_nll differentiated_nll forward_error differentiated_error"))
            metrics[mode]["gradient_l2"] = numeric(r[mode]["gradient_l2"],
                                                   "embedding blocks final_norm shared writer clock reader message")
        allowed = (r"anchor_rms|result_rms|result_to_marker_anchor|external_clock_rms|pass_[123]_"
                   r"(clock_rms|message_rms|message_to_anchor|result_to_residual|delta_norm|cache_state_error|"
                   r"retention_floor_count|hidden_rms|answer_gradient_rms|anchor_displacement|displacement|cosine|norm_ratio|"
                   r"(retention|write|half_life)_p(5|50|95))")
        metrics["mean_profile"] = {k: statistics.mean(numeric(p, k)[k] for p in r["passes"])
                                   for k in r["passes"][0] if re.fullmatch(allowed, k)}
        return {"recurrence": metrics}
    raise ValueError("unknown review record")


def collect_reviews(ledger, requested, saves):
    """Select exact local ledger IDs, including incomplete attempts. No prompts or decoded outputs."""
    reviews = []
    previous = {}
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
        if "representation" in header:
            if header["representation"] not in ("twos", refined.REPRESENTATION):
                raise ValueError("unknown return protocol")
            entry["representation"] = header["representation"]
        if "delta_sha256" in header:
            # Preserve the rejected candidate's receipts without admitting it for training.
            rejected = ("0c3ce9605b20308b0b9f67e94c0a26df79fd1a75",
                        "714b04bf98522874543f3eda073c1525fe39bd0c15e774dab90697f48f489706")
            if (header["delta_sha256"] != transition.APPROVED[transition.DELTA] and
                    (entry["evaluation_source"], header["delta_sha256"]) != rejected):
                raise ValueError("unapproved delta implementation")
            entry["delta_sha256"] = header["delta_sha256"]
        for row in rows[1:]:
            if "language" in row:
                if not re.fullmatch("[0-9a-f]{64}", row["panel"]):
                    raise ValueError("bad panel identity")
                values = dict(panel=row["panel"], language=language(row["language"]), subset=language(row["subset"]),
                              **numeric(row, "depth mixture_nll max_reference_delta"))
                # Compare complete reviews with identical evaluators and frozen panel.
                if complete:
                    key = entry["evaluation_source"], entry["review_sha256"], row["panel"], row["depth"]
                    if key in previous:
                        prior, earlier = previous[key]
                        if prior["update"] < entry["update"]:
                            effect = compare_documents(earlier, row["documents"])
                            if set(effect["by_domain"]) != {"educational", "encyclopedic", "code"}:
                                raise ValueError("unexpected document domains")
                            values["paired_checkpoint"] = dict(from_ledger=prior["ledger_row"], **effect)
                    previous[key] = entry, row["documents"]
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
                values = review_metric(row)
            entry["measurements"].append(values)
        reviews.append(entry)
    if sorted(r["ledger_row"] for r in reviews) != sorted(set(requested)):
        raise ValueError("missing or duplicate review receipts")
    return reviews


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--reviews", nargs="+", type=int)
    parser.add_argument("--reviews-only", action="store_true", help="print separate sanitized review aggregates")
    parser.add_argument("--periodic", action="store_true", help="export aggregates without replacing opening evidence")
    parser.add_argument("--windows", action="store_true", help="closed mixed and II.1 sessions through an exit")
    args = parser.parse_args()
    if args.windows and (args.reviews or args.periodic):
        parser.error("--windows is a standalone training export")
    if args.reviews_only and (not args.reviews or not args.periodic):
        parser.error("--reviews-only requires --periodic and --reviews")
    with closing(sqlite3.connect(f"{(artifact_home() / 'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
        rows, info = collect(args.through, ledger, args.periodic or args.windows)
        if args.windows:
            print(json.dumps(windows(rows, info, ledger), allow_nan=False, separators=(",", ":")))
            raise SystemExit(0)
        if args.reviews:
            info["reviews"] = collect_reviews(ledger, args.reviews, {(s["update"], s["digest"]) for s in info["saves"]})
    if args.reviews_only:
        print(json.dumps(info["reviews"], allow_nan=False, separators=(",", ":")))
        raise SystemExit(0)
    destination = Path(__file__).resolve().parents[1] / "docs/figures/ii-opening"
    if args.periodic:
        info["dynamics"] = dynamics(rows)
        tokenizer = artifact_home() / "data/broad-v1/tokenizer.json"
        if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != info["sha256"]["tokenizer"]:
            raise ValueError("tokenizer differs from the training receipt")
        tok, engine = load_tokenizer(tokenizer), ProgramEngine()
        info["program_support"] = coverage(rows[:transition.UPDATE], tok, engine)
        if len(rows) > transition.UPDATE:
            info["continuation_support"] = coverage(rows, tok, engine)
        prompts = [development_event("development", i) for i in range(32)]
        info["arithmetic_support"] = {op: sum(c.family == "arithmetic" and OPS[c.program[0][0]] == op
                                             for c in prompts) for op in OPS[2:]}
        destination.with_name("ii-periodic.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
        raise SystemExit(0)
    info["independent_length_capacity"] = capacities(info["parts"], info["sha256"]["last_part"])
    with destination.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    destination.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
