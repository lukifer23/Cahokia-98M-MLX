"""Export aggregate Standard decomposition from two authenticated supplementary receipts."""

import argparse
import json
import runpy
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median, quantiles

from cahokia.campaign import artifact_home
from cahokia.compute.integers import strict_literals
from cahokia.data.ii_places import START
from cahokia.eval import confirmation, ii_crossed, ii_supplement as protocol, ii_support as support
from cahokia.eval.language import summarize_language
from cahokia.runtime import ii_migration as migration
from cahokia.runtime.ii_health import describe

HERE = Path(__file__).resolve().parent


def selection(rows):
    required = [r for r in rows if r["required"]]
    tp = sum(r["called"] for r in required)
    fp = sum(r["called"] and not r["required"] for r in rows)
    p, n = len(required), len(rows)-len(required)
    totals = {k: sum(int(r[k]) for r in rows) for k in ("called", "ok", "correct", "exact", "terminated")}
    successes = Counter()
    for r in rows:
        if r["correct"] and not (r["called"] and r["ok"] and r["required"]):
            raise ValueError("correct value without successful required execution")
        if not r["exact"]:
            continue
        if not r["terminated"]:
            raise ValueError("unterminated exact answer")
        if r["correct"]:
            successes["joint"] += 1
        elif not r["called"]:
            successes["guess" if r["required"] else "direct"] += 1
        elif not r["ok"]:
            successes["failed_execution"] += 1
        else:
            successes["wrong_value" if r["required"] else "unnecessary"] += 1
    relation = Counter(r["relation"] for r in required if r["correct"])
    if (successes.total() != totals["exact"] or relation.total() != totals["correct"]
            or set(relation)-{"canonical", "shorter_min", "counterexample", "finite_only"}):
        raise ValueError("inconsistent outcome")
    return dict(**totals, n=len(rows), required=p, true_calls=tp, false_calls=fp,
                failed_calls=totals["called"]-totals["ok"], missed=p-tp, joint=successes["joint"],
                exact_routes=successes, correct_tapes=relation, recall=tp/p if p else None,
                false_rate=fp/n if n else None, precision=tp/(tp+fp) if tp+fp else None,
                specificity=(n-fp)/n if n else None, accuracy=(tp+n-fp)/len(rows),
                balanced=(tp/p+(n-fp)/n)/2 if p and n else None,
                mean_probability=mean(r["probability"] for r in rows), median_margin=median(r["margin"] for r in rows))


def paired_wording(rows):
    """Separate selection changes from execution differences on common calls."""
    variants = {}
    for (root, family, extended, paraphrase), cases in ii_crossed.crossed():
        if family != "add":
            continue
        for clock, case in enumerate(cases):
            variants[root, extended, clock, paraphrase] = case
    pairs = {}
    for key, row in zip(variants, rows, strict=True):
        pairs.setdefault(key[:3], {})[key[3]] = row
    counts = Counter()
    common_roots = set()
    for key, pair in pairs.items():
        a, b = (variants[(*key, j)] for j in (0, 1))
        if ((a.clock, a.program, a.answer) != (b.clock, b.program, b.answer)
                or strict_literals(a.text) != strict_literals(b.text)):
            raise ValueError("unmatched addition contrast")
        x, y = pair[0], pair[1]
        counts["pairs"] += 1
        if x["called"] and y["called"]:
            counts["both_called"] += 1
            common_roots.add(key[0])
            counts["original_correct"] += x["correct"]
            counts["paraphrase_correct"] += y["correct"]
            counts["both_correct"] += x["correct"] and y["correct"]
        else:
            counts["original_only" if x["called"] else "paraphrase_only" if y["called"] else "neither"] += 1
    return dict(counts, common_roots=len(common_roots))


def split_decisions(rows, events):
    groups = defaultdict(list)
    panel = list(protocol.generation_cases(support.action_pairs()))
    for (label, case), r in zip(panel, rows, strict=True):
        if (r["cell"], r["required"]) != (label, bool(case.program)):
            raise ValueError("action panel order changed")
        groups[label].append(r)
        prefix = label.split("/")[0]
        groups[prefix].append(r)
        if prefix == "action":
            groups["actions/"+label.split("/")[-1]].append(r)
    output = {k: selection(v) for k, v in groups.items()}
    for k, saved in events.items():
        record = output["original" if k == "all" else "original/"+k]
        for a, b in (("cases", "n"), ("required", "required"), ("calls", "called"), ("false_calls", "false_calls"),
                     ("correct_value", "correct"), ("execution_ok", "ok"), ("exact", "exact"), ("terminated", "terminated")):
            if saved[a] != record[b]:
                raise ArithmeticError("supplement disagrees with autonomous observations")
    pairs = Counter()
    for read, compute in zip(groups["actions/read"], groups["actions/compute"], strict=True):
        key = (("neither", "correct"), ("reversed", "both"))[int(read["called"])][int(compute["called"])]
        pairs[key] += 1
        pairs["higher_on_compute"] += compute["probability"] > read["probability"]
        pairs["margin_gain"] += compute["margin"]-read["margin"]
    return dict(groups=output, paired_actions=pairs, paired_addition=paired_wording(groups["crossed/add"]))


def readouts(rows):
    cells = defaultdict(Counter)
    for r in rows:
        key = r["cell"]
        if not key.startswith(("support/", "numbers/", "places/", "contrast/")) and key not in ("crossed", "signed"):
            raise ValueError("unknown numerical condition")
        fields = ("integer", "exact", "terminated", "matched_digits", "digits", "sign_errors", "magnitude",
                  "short", "empty", "tokens", "nll")
        metrics = Counter({k: r[k] for k in fields})
        metrics["n"] = 1
        metrics["sign_correct"] = r["integer"]-r["sign_errors"]
        if "margin" in r:
            metrics.update(margin=r["margin"], prefer=int(r["margin"] > 0))
        for j, match in enumerate(r["places"]):
            metrics[f"place_{j}_n"] += 1
            metrics[f"place_{j}_right"] += int(match)
        cells[key].update(metrics)
        if key.startswith("numbers/"):
            cells["numbers/"+key.split("/")[-1]].update(metrics)
    if (cells["numbers/natural"]["n"] != 80 or cells["signed"]["n"] != 22
            or cells["crossed"]["n"] != 128 or cells["places/reserved/natural"]["n"] != 64):
        raise ValueError("incorrect readout totals")
    return cells


def review(rows):
    panel, = [r["supplement"] for r in rows if "supplement" in r]
    events, = [r["events"] for r in rows if "events" in r and r["depth"] == 2]
    timing, = [r for r in rows if "execution_profile" in r]
    if (panel["depth"] != 2 or panel["summary"]["panel_sha256"] != protocol.PANEL
            or panel["summary"]["history_sha256"] != protocol.HISTORY
            or panel["confirmation"] != confirmation.CONFIRMATION or panel["audit"] != protocol.AUDIT
            or len(panel["repositories"]) != 64):
        raise ValueError("unverified repository comparison")
    measure = runpy.run_path(str(HERE/"ii-evidence.py"))["review_metric"](timing)
    result = dict(**split_decisions(panel["decisions"], events), readout=readouts(panel["numbers"]),
                  code=summarize_language(panel["repositories"]), **measure)
    movement = panel["reader_change"]
    if movement is not None:
        if len(movement["by_column"]) != 31:
            raise ValueError("incorrect reader change")
        result["new_columns"] = movement
    return result, panel["summary"], panel["repositories"]


def recency(rows, history, state):
    """All shifted ordinary targets. Event steps do not consume an index."""
    text = [r for r in rows if r["stream"] == "text"]
    if any(r["cursor"] != j*4096 for j, r in enumerate(text)):
        raise ValueError("noncontiguous text exposure")
    runpy.run_path(str(HERE/"audit-dynamics.py"))["source_counts"](state, text)
    observations = []
    for event in history["evaluations"]:
        step = int(event["update"])
        end = event["text_targets"]//4096
        sample = text[:end]
        last = rows[max(0, step-100):step]
        scores = dict(update=step, domains=event["domains"], pooled=event["bits_per_original_byte"],
                      text_cursor=event["text_targets"], learning_rate=last[-1]["lr_fraction"],
                      since_event=next((j for j, r in enumerate(reversed(last)) if r["stream"]=="events"), None),
                      since_code=next((j for j, r in enumerate(reversed(sample)) if r["source_counts"]["code"]), end))
        for n in (10, 25, 50, 100, 250):
            if end >= n:
                scores[str(n)] = {k: sum(r["source_counts"][k] for r in sample[-n:])/(4096*n)
                                  for k in ("code", "educational", "encyclopedic")}
        for stream in ("text", "events"):
            block = [r for r in last if r["stream"] == stream]
            if block:
                scores[stream] = dict(n=len(block), clipped=sum(r["clip_scale"] < 1 for r in block),
                                      norm=median(r["gradient_norm"] for r in block),
                                      scale=median(r["clip_scale"] for r in block))
        observations.append(scores)
    return observations


def dynamics(rows):
    result = describe(rows)
    for name in ("gradient_norm", "clip_scale", "recurrent_grad_norm", "gate_grad_norm"):
        q = quantiles([r[name] for r in rows], n=100, method="inclusive")
        result[name].update({f"p{i}": q[i-1] for i in (5, 25, 75, 90, 99)})
    return result


def assess(ledger, before, after):
    compare = runpy.run_path(str(HERE/"ii-compare.py"))
    home = artifact_home()
    a, first = compare["receipt"](home, ledger, before, "ii-pre-refinement", False)
    b, last = compare["receipt"](home, ledger, after, "ii-2h", False)
    if any(first[k] != last[k] for k in ("evaluator", "review_sha256")):
        raise ValueError("different supplementary evaluator")
    left, prior, x = review(a)
    right, endpoint, y = review(b)
    if prior != endpoint or prior["protocol"] != support.PROTOCOL:
        raise ValueError("different training cutoff or panel")
    state = json.loads((home/"milestones/cahokia-ii/ii-2h/state.json").read_bytes())
    if endpoint["cursor"] != state["next_event_cursor"]:
        raise ValueError("incorrect exposure boundary")
    collect = runpy.run_path(str(HERE/"ii-evidence.py"))["collect"]
    rows, history = collect(last["update"], ledger, periodic=True)
    subset = rows[migration.UPDATE:]
    events = [r for r in subset if r["stream"] == "events"]
    if (len(events)*16 != endpoint["cursor"]-START
            or sum(r["required_calls"] for r in events) != endpoint["consumed"]["calls"]
            or sum(r["useful_targets"] for r in events) != endpoint["targets"]
            or sum(r["program_fields"] for r in events) != endpoint["fields"]):
        raise ValueError("generated support differs from applied exposure")
    doc, = [r["language"] for r in a if "language" in r and r["depth"] == 2]
    history["evaluations"].append(dict(update=first["update"], text_targets=sum(
            r["useful_targets"] for r in rows[:first["update"]] if r["stream"] == "text"),
            domains={k: v["bits_per_original_byte"] for k, v in doc["by_domain"].items()},
            bits_per_original_byte=doc["bits_per_original_byte"]))
    history["evaluations"].sort(key=lambda e: e["update"])
    return dict(before=first, after=last, exposure=endpoint, observations=[left, right],
                confirmation=confirmation.CONFIRMATION, audit=protocol.AUDIT,
                code=confirmation.paired(x, y, True), recency=recency(rows, history, state),
                streams={s: dynamics([r for r in subset if r["stream"] == s]) for s in ("text", "events")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=int, required=True)
    parser.add_argument("--after", type=int, required=True)
    args = parser.parse_args()
    with closing(sqlite3.connect(f"{(artifact_home()/'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as db:
        print(json.dumps(assess(db, args.before, args.after), allow_nan=False, separators=(",", ":")))
