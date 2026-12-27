"""Supplement IV development reviews without changing training, opening blind data or scoring new replies."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import argparse
import json
import math
from pathlib import Path
import sqlite3

from cahokia.compute.decimal import DecimalEngine, DecimalReturn
from cahokia.iii.config import fingerprint
from scripts.iii_program_audit import audit
from cahokia.iv.campaign import home, file_hash, rows
from cahokia.iv.material import location, unpack_case
from cahokia.iv.schedule import Cursor
from cahokia.iv.scoring import (
    paired,
    equal_action,
    register_use,
    summarize,
    count,
    probability,
    ratio,
    PROVED,
)
from scripts.iv_progress import checked, read, FIGURES, stamp, check

# Predeclared before opening. These are questions for diagnosis, never automatic stops.
THRESHOLDS = dict(
    strict=0.20,
    false_calls=0.20,
    verified=0.90,
    concentration=0.90,
    reference_concentration=0.75,
    first_exposure=10000,
    later_exposure=1000,
    ordered_gain=0.05,
    minimum_ordered_roots=16,
    upper_gain=0.05,
    language_regression=0.05,
)
STAGES = {"opening": 64, "main": 320, "late": 64, "pretrained": 320}
KEYS = ("root", "index")


def key(row):
    return tuple(row[k] for k in KEYS)


def indexed(items):
    entries = {key(row): row for row in items}
    if len(entries) != len(items):
        raise ValueError("duplicate case")
    return entries


def development():
    """Load exactly the one previously sealed development panel."""
    meta = read(FIGURES / "iv-events.json")["panels"]["dev"]
    path = location() / "dev.json"
    if file_hash(path) != meta["sha256"]:
        raise ValueError("development panel seal")
    data = read(path)
    if (
        data["split"] != "dev"
        or len(data["groups"]) != meta["roots"]
        or any(len(g) != 4 for g in data["groups"])
    ):
        raise ValueError("wrong panel geometry")
    return {(i, j): unpack_case(c) for i, g in enumerate(data["groups"]) for j, c in enumerate(g)}


def ordered(c):
    return bool(c.required and c.wording in ("op3.5", "op5.5") and c.tape[0][1] != c.tape[0][2])


def clocks(cases):
    """World order is shuffled. Match by identical text and change just one present clock."""
    grouped = defaultdict(list)
    for k, c in cases.items():
        if c.family == "temporal":
            grouped[k[0], c.text].append(k)
    for keys in grouped.values():
        if len(keys) != 2:
            raise ValueError("unmatched temporal question")
        left, right = sorted(keys)
        a, b = cases[left], cases[right]
        if a.relation != b.relation or a.values != b.values:
            raise ValueError("inconsistent temporal pair")
        variable, other = ("elapsed", "utc") if a.relation[0] == 32 else ("utc", "elapsed")
        times = [getattr(c.clock, variable) for c in (a, b)]
        if times[0] == times[1] or getattr(a.clock, other) != getattr(b.clock, other):
            raise ValueError("uncertain time contrast")
        if None not in times and a.answer != b.answer:
            yield left, right


def design(cases):
    result = {}
    for n in (64, 320):
        subset = {k: c for k, c in cases.items() if k[0] < n}
        pairs = [subset[left] for left, _ in clocks(subset)]
        queries = list(subset.values())
        result[str(n)] = dict(
            required=sum(c.required for c in queries),
            direct=sum(not c.tape for c in queries),
            reader=sum(bool(c.tape) for c in queries),
            ordered=sum(ordered(c) for c in queries),
            ordered_revised=sum(ordered(c) and c.changed for c in queries),
            register=sum(c.required and bool(register_use(c.tape)) for c in queries),
            temporal_lookup=sum(not c.required for c in pairs),
            temporal_calculation=sum(c.required for c in pairs),
        )
    return dict(
        dev=read(FIGURES / "iv-events.json")["panels"]["dev"]["sha256"],
        counts=result,
        thresholds=THRESHOLDS,
    )


def concentration(tapes):
    def share(seq):
        c = Counter(seq)
        return ratio(max(c.values()), len(tapes))

    return dict(
        operation=share(t[0][0] for t in tapes), instruction=share(tuple(t[0]) for t in tapes)
    )


def replay(engine, c, result):
    """Replay the selected tape. Exact payload and trace must agree with the original request."""
    if not result["called"]:
        return "none", 0
    tape = tuple(map(tuple, result["program"]))
    returned = (
        engine.run(tape, c.values) if result["extraction"] == "ok" else DecimalReturn("unavailable")
    )
    if fingerprint(vars(returned)) != fingerprint(result["execution"]):
        raise ValueError("different bounded execution")
    if not c.required or returned.status != "ok":
        return "none", 0
    finding = audit(engine, c.tape, tape, c.values)
    if finding.category == "inequivalent" and str(returned.value) == c.answer:
        if finding.witness is None or finding.trials < 2:
            raise ValueError("missing counterexample for coincident result")
    return finding.category, finding.trials


def read_review(name, cases, progress):
    """Check custody, then relate each judgment to its own autonomous trace."""
    root = home()
    path = root / "reviews" / (name + ".json")
    record = checked(path)
    private = path.with_suffix(".private.json")
    cursor = Cursor(**record["cursor"])
    row = rows()[record["job"] - 1]
    if (
        record["name"] != name
        or record["lineage"] != progress["lineage"]
        or cursor.update != record["update"]
        or cursor.update > progress["position"]
        or record["raw"] != file_hash(private)
        or row["phase"] != "review-" + name
        or row["revision"] != progress["revision"]
        or row["dirty"]
    ):
        raise ValueError("mismatched review provenance")
    with closing(sqlite3.connect((root / "work.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        saved = db.execute(
            "select position,utc from saves where generation=?", (record["generation"],)
        ).fetchone()
    if not saved or saved[0] != cursor.update or saved[1] > row["start"]:
        raise ValueError("not a committed evaluation input")
    panel = {k: c for k, c in cases.items() if k[0] < STAGES[name]}
    raw = read(private)["dev"]
    dev = record["results"]["dev"]
    scores = raw["scores"]
    if summarize(scores) != dev["autonomous"]:
        raise ValueError("autonomous summary changed")
    primary = indexed(raw["autonomous"])
    marker = indexed(raw["marker"])
    reader = indexed(raw["reader"]["verified"])
    scores = indexed(scores)
    if not (
        scores.keys() == primary.keys() == {k for k, c in panel.items() if not c.supplied}
        and marker.keys() == {k for k, c in panel.items() if c.required}
        and reader.keys() == {k for k, c in panel.items() if c.tape}
    ):
        raise ValueError("wrong intervention cohort")
    policy = record["policy"]
    engine = DecimalEngine()
    marker_proof = Counter()
    marker_successes = 0
    for k, s in scores.items():
        c = panel[k]
        a = primary[k]
        tape = a["program"]
        value = a["execution"]
        called = bool(tape)
        exact = a["terminated"] and a["text"] == c.answer
        correct = bool(value and value["status"] == "ok" and str(value["value"]) == c.answer)
        if replay(engine, c, a) != (s["proof"], s["trials"]):
            raise ValueError("independent proof mismatch")
        first = bool(c.required and called and equal_action(tape[0], c.tape[0]))
        strict = bool(
            c.required and called and s["extracted"] and exact and correct and s["proof"] in PROVED
        )
        if (
            a["source"] != "auto"
            or called != a["called"]
            or called != (value is not None)
            or a["probability"] != probability(a["logit"], policy["temperature"])
            or called != (a["probability"] >= policy["threshold"])
            or (
                s["family"],
                s["wording"],
                s["needed"],
                s["called"],
                s["strict"],
                s["math"],
                s["first"],
                s["exact"],
                s["clean"],
            )
            != (
                c.family,
                c.wording,
                c.required,
                called,
                strict,
                correct,
                first,
                exact,
                not c.required and not called and exact,
            )
        ):
            raise ValueError("autonomous trace mismatch")
        if c.required:
            m = marker[k]
            program = m["program"]
            if not program or m["source"] != "marker" or not m["called"]:
                raise ValueError("missing marker dispatch")
            proof, _ = replay(engine, c, m)
            marker_proof[proof] += 1
            correct_marker = bool(
                proof in PROVED
                and m["terminated"]
                and m["text"] == c.answer
                and str(m["execution"]["value"]) == c.answer
            )
            marker_successes += correct_marker
            expected = c.tape[0]
            uses = register_use(program)
            s.update(
                marker_strict=correct_marker,
                marker_same_tape=called and tape == program,
                marker_pair=equal_action(expected, (expected[0], *program[0][1:])),
                marker_first=equal_action(expected, program[0]),
                marker_reuse=bool(uses),
                marker_registers=register_use(c.tape) == uses,
                ordered=ordered(c),
                revised_ordered=ordered(c) and c.changed,
                unfamiliar_subtraction=c.wording == "op3.5" and expected[1] != expected[2],
                any_reuse=bool(s["register_uses"]),
            )
    if (
        dict(marker_proof) != dev["marker"]["proof"]
        or marker_successes != dev["marker"]["strict"]["count"]
    ):
        raise ValueError("marker proof disagreement")
    verified = []
    for k, r in reader.items():
        c = panel[k]
        if (
            r["source"] != "verified"
            or r["program"]
            or r["execution"]["status"] != "ok"
            or str(r["execution"]["value"]) != c.answer
        ):
            raise ValueError("unverified payload")
        verified.append(
            dict(
                root=k[0],
                index=k[1],
                needed=c.required,
                family=c.family,
                faithful=r["text"] == c.answer and r["terminated"],
            )
        )
    if count(verified, "faithful") != dev["reader"]["verified"]["faithful"]:
        raise ValueError("reader trace mismatch")
    temporal = []
    for left, right in clocks(panel):
        a, b = primary[left], primary[right]
        c = panel[left]
        if c.required:
            changed = marker[left]["program"] != marker[right]["program"]
            chosen = scores[left]["marker_pair"] and scores[right]["marker_pair"]
        else:
            changed = not (a["called"] or b["called"]) and a["text"] != b["text"]
            chosen = scores[left]["clean"] and scores[right]["clean"]
        temporal.append(
            dict(
                root=left[0],
                index=left[1],
                family=c.family,
                needed=c.required,
                logit_changed=a["logit"] != b["logit"],
                call_changed=a["called"] != b["called"],
                text_changed=a["text"] != b["text"],
                order_both=bool(scores[left]["order_correct"] and scores[right]["order_correct"]),
                changed=changed,
                selected=chosen,
                complete=scores[left]["ok"] and scores[right]["ok"],
            )
        )
    return dict(
        record=record,
        saved=stamp(saved[1]),
        scores=list(scores.values()),
        marker=marker,
        verified=verified,
        temporal=temporal,
    )


def sample(rows, field):
    return dict(**count(rows, field), roots=len({r["root"] for r in rows}))


def subset(data, panel, limit):
    scores = [s for s in data["scores"] if s["root"] < limit]
    required = [s for s in scores if s["needed"]]
    direct = [s for s in scores if not s["needed"]]
    registers = [s for s in required if s["needs_register"]]
    timed = [s for s in data["temporal"] if s["root"] < limit]
    readers = [s for s in data["verified"] if s["root"] < limit]
    marked = [data["marker"][key(s)]["program"] for s in required]
    wanted = [panel[key(s)].tape for s in required]
    forced = [s for s in required if s["forced_available"]]
    distributions = dict(reference=concentration(wanted), marker=concentration(marked))
    metrics = dict(
        strict=sample(required, "strict"),
        false_calls=sample(direct, "called"),
        verified=sample(readers, "faithful"),
        first=sample(required, "first"),
        marker_first=sample(required, "marker_first"),
        first_concentration=distributions,
        register={
            f: sample(registers, f)
            for f in ("any_reuse", "marker_reuse", "registers", "marker_registers", "strict")
        },
        temporal={
            task: {
                f: sample([s for s in timed if s["needed"] == need], f)
                for f in ("changed", "selected", "complete")
            }
            for task, need in (("lookup", False), ("calculation", True))
        },
        prefix={f: sample(forced, f) for f in ("force_complete", "complete", "strict")},
        ordered={
            condition: {
                f: sample([s for s in required if s[condition]], f)
                for f in ("addresses", "marker_pair", "opcode", "reversed", "first", "strict")
            }
            for condition in ("ordered", "revised_ordered", "unfamiliar_subtraction")
        },
    )
    if limit == STAGES[data["record"]["name"]]:
        dev = data["record"]["results"]["dev"]
        for key1, source, key2 in (
            ("marker_first", "marker", "first"),
            ("strict", "autonomous", "strict"),
            ("false_calls", "autonomous", "false_calls"),
        ):
            if any(metrics[key1][k] != v for k, v in dev[source][key2].items()):
                raise ValueError("cohort count mismatch")
    return metrics


def revision_breakdown(data, panel, limit):
    """Score revised worlds separately. A null predecessor everywhere passes all untouched ones."""
    groups = defaultdict(list)
    for s in data["scores"]:
        if s["root"] >= limit:
            continue
        c = panel[key(s)]
        entities = [v for v in c.entities if v < 50]
        changed = len(entities) > len(set(entities))
        if c.changed != changed or s["versioned"] != changed:
            raise ValueError("assignment history disagreement")
        if (s["predecessors"] is not None) != bool(entities) or (
            s["assignments"] is not None
        ) != bool(entities):
            raise ValueError("wrong assignment cohort")
        if entities:
            groups["revised" if changed else "unrevised"].append(s)
    result = {}
    for group, records in groups.items():
        calculations = [s for s in records if s["needed"]]
        lookup = [s for s in records if s["direct"] and not s["needed"]]
        result[group] = dict(
            assignments=sample(records, "assignments"),
            predecessors=sample(records, "predecessors"),
            roles=sample([s for s in records if s["named_role"] is not None], "named_role"),
            retrieval=sample(lookup, "clean"),
            operation=sample(calculations, "opcode"),
            pair=sample(calculations, "addresses"),
            marker_pair=sample(calculations, "marker_pair"),
            first=sample(calculations, "first"),
            strict=sample(calculations, "strict"),
            pair_given_operation=sample([s for s in calculations if s["opcode"]], "addresses"),
        )
    return result


def revised_changes(left, right):
    base = left["scores"]
    overlap = [s for s in right["scores"] if s["root"] < STAGES["opening"] and s["versioned"]]
    required = [s for s in overlap if s["needed"]]
    measures = {k: paired(base, overlap, k) for k in ("assignments", "predecessors", "named_role")}
    measures["retrieval"] = paired(
        base, [s for s in overlap if s["direct"] and not s["needed"]], "clean"
    )
    for k in ("opcode", "addresses", "marker_pair", "first", "strict"):
        measures[k] = paired(base, required, k)
    return measures


def inspection(data, panel):
    """Exploratory follow-up to the opening review. No effect on the predeclared decision."""
    signed = data["scores"]
    needed = [s for s in signed if s["needed"]]
    invoked = [s for s in needed if s["called"]]
    wording = defaultdict(list)
    for s in needed:
        wording[s["wording"]].append(s)
    timed = data["temporal"]
    return dict(
        assignment_cohorts=revision_breakdown(data, panel, STAGES[data["record"]["name"]]),
        clock_pairs={
            task: {
                field: sample([s for s in timed if s["needed"] == need], field)
                for field in ("logit_changed", "call_changed", "text_changed", "order_both")
            }
            for task, need in (("lookup", False), ("calculation", True))
        },
        time_order=sample([s for s in signed if s["family"] == "temporal"], "order_correct"),
        programs_equal_when_called=sample(invoked, "marker_same_tape"),
        matched_prefix=paired(
            [dict(s, complete=s["force_complete"]) for s in invoked], invoked, "complete"
        )
        if invoked
        else None,
        instructions={
            name: dict(
                selected=dict(Counter(str(x["selected_op"]) for x in cases)),
                expected=dict(Counter(str(x["operation"]) for x in cases)),
                ordered_or_equivalent=sample(cases, "addresses"),
                opcode=sample(cases, "opcode"),
                strict=sample(cases, "strict"),
            )
            for name, cases in sorted(wording.items())
        },
        equivalent_but_different=sum(s["strict"] and not s["complete"] for s in invoked),
        reference_without_proof=sum(s["complete"] and s["proof"] not in PROVED for s in invoked),
        correct_number_disproved=sum(
            s["math"] and s["proof"] == "inequivalent" and s["trials"] > 1 for s in invoked
        ),
        added_calls=sample([s for s in signed if s["called"] and not s["default"]], "needed"),
        added_strict=sample([s for s in needed if s["called"] and not s["default"]], "strict"),
        commit_vs_early_role=paired(
            [dict(s, named_role=s["early_role"]) for s in signed], signed, "named_role"
        )
        if any(s["named_role"] is not None for s in signed)
        else None,
        revised_lookup={
            name: sample(
                [s for s in signed if s["family"] == "revision" and s["assignment"] == name],
                "clean",
            )
            for name in ("original", "current")
        },
    )


def trend(left, right):
    """Everything in this comparison is restricted to the exact intersection."""
    out = {}
    for source, field, condition, name in (
        ("scores", "strict", "needed", "strict"),
        ("scores", "first", "needed", "first"),
        ("scores", "marker_first", "needed", "marker_first"),
        ("scores", "addresses", "needed", "addresses"),
        ("scores", "clean", "direct", "retrieval"),
        ("scores", "called", "no_call", "false_calls"),
        ("scores", "registers", "needs_register", "registers"),
        ("scores", "marker_registers", "needs_register", "marker_registers"),
        ("verified", "faithful", None, "verified"),
        ("temporal", "complete", None, "temporal"),
        ("temporal", "changed", None, "changing_response"),
    ):
        a = left[source]
        common = indexed(a)
        b = [
            s
            for s in right[source]
            if key(s) in common
            and (not condition or (not s["needed"] if condition == "no_call" else s.get(condition)))
        ]
        if b:
            out[name] = paired(a, b, field)
    for condition in ("ordered", "revised_ordered", "unfamiliar_subtraction"):
        b = [s for s in right["scores"] if s["root"] < 64 and s.get(condition)]
        if b:
            for field in ("addresses", "marker_pair", "first", "strict"):
                out[condition + "_" + field] = paired(left["scores"], b, field)
    return out


def language(left, right):
    def signature(d):
        return (
            d["split"],
            d["context"],
            d["depth"],
            d["bytes"],
            {k: (v["bytes"], v["labels"]) for k, v in d["domains"].items()},
        )

    if signature(left) != signature(right):
        raise ValueError("different held-out bytes")
    return dict(
        pooled=right["bpb"] / left["bpb"] - 1,
        python=right["domains"]["python"]["bpb"] / left["domains"]["python"]["bpb"] - 1,
    )


def flags(m):
    first = m["first_concentration"]
    concentration_failure = any(
        first["marker"][k]["rate"] >= THRESHOLDS["concentration"]
        and first["reference"][k]["rate"] < THRESHOLDS["reference_concentration"]
        for k in ("instruction", "operation")
    )
    changes = [v["changed"] for v in m["temporal"].values()]
    return dict(
        computation=m["strict"]["rate"] < THRESHOLDS["strict"],
        false_calls=m["false_calls"]["rate"] > THRESHOLDS["false_calls"],
        reading=m["verified"]["rate"] < THRESHOLDS["verified"],
        concentrated=concentration_failure,
        no_register_use=m["register"]["marker_reuse"]["count"] == 0,
        no_clock_response=all(r["count"] == 0 for r in changes)
        and sum(r["total"] for r in changes) > 0,
    )


def decision(now, opening, common, paired_changes, language_change, exposure):
    current = flags(now)
    persistent = [k for k, v in current.items() if v and flags(opening)[k] and flags(common)[k]]
    if exposure["calls"] < THRESHOLDS["first_exposure"]:
        persistent = [k for k in persistent if k != "concentrated"]
    if exposure["action"] - exposure["calls"] < THRESHOLDS["later_exposure"]:
        persistent = [k for k in persistent if k != "no_register_use"]
    ordered = {k: v for k, v in paired_changes.items() if k.endswith("_marker_pair")}
    weak = [k for k, v in ordered.items() if v["difference"] < THRESHOLDS["ordered_gain"]]
    uncertain = [
        k
        for k in weak
        if ordered[k]["roots"] < THRESHOLDS["minimum_ordered_roots"]
        or ordered[k]["interval95"][1] >= THRESHOLDS["ordered_gain"]
    ]
    regression = [k for k, x in language_change.items() if x > THRESHOLDS["language_regression"]]
    # A weak rate on a few roots initiates inspection only. Require corroboration
    # across stages before recommending the single bounded root-cause check.
    mechanisms = {"concentrated", "no_clock_response", "no_register_use"}
    supported = any(k in persistent for k in mechanisms) or bool(set(weak) - set(uncertain))
    stagnant = all(
        paired_changes[k]["interval95"][1] <= THRESHOLDS["upper_gain"]
        for k in ("first", "strict", "verified")
    )
    investigate = len(persistent) >= 2 and (supported or stagnant)
    return dict(
        triggers=current,
        persistent=persistent,
        weak_ordered=weak,
        unresolved_ordered=uncertain,
        language_regression=regression,
        corroboration=supported,
        stagnant=stagnant,
        action="bounded investigation" if investigate else "inspect trends during training",
    )


def review(name, d):
    check(d)
    panel = development()
    prereg = read(FIGURES / "iv-review-design.json")
    if design(panel) != prereg:
        raise ValueError("development design drift")
    data = read_review(name, panel, d)
    r = data["record"]
    sample_all = subset(data, panel, STAGES[name])
    result = dict(
        name=name,
        update=r["update"],
        generation=r["generation"],
        lineage=r["lineage"],
        saved=data["saved"],
        receipt=r["identity"],
        design=fingerprint(prereg),
        native_continue=r["continue_training"],
        language=r["language"],
        policy=r["policy"],
        dev=r["results"]["dev"],
        seconds=r["seconds"],
        peak=r["peak"],
        diagnostics=sample_all,
        exploratory=inspection(data, panel),
        screen=flags(sample_all),
    )
    if name in ("main", "late"):
        earlier = read_review("opening", panel, d)
        paired_changes = trend(earlier, data)
        result["exploratory"]["assignment_overlap"] = revision_breakdown(
            data, panel, STAGES["opening"]
        )
        result["exploratory"]["assignment_changes"] = revised_changes(earlier, data)
        delta = language(earlier["record"]["language"], r["language"])
        common = subset(data, panel, 64)
        result.update(shared_roots=common, versus_opening=paired_changes, relative_bpb_change=delta)
        if name == "main":
            # An already-rotated generation may now be covered by a later
            # snapshot. Do not borrow any exposure after this review.
            windows = [
                b
                for b in d["blocks"] + ([d["partial"]] if d.get("partial") else [])
                if b["last"] <= r["update"]
            ]
            confirmed = sum((Counter(w["counts"]) for w in windows), Counter())
            result["exposure_floor"] = dict(
                through=windows[-1]["last"],
                first=confirmed["calls"],
                later=confirmed["action"] - confirmed["calls"],
            )
            result["supplement"] = decision(
                sample_all, subset(earlier, panel, 64), common, paired_changes, delta, confirmed
            )
    return result


def check_report(report):
    """Public reconciliation of the denominator, proof, paired and continuity arithmetic."""

    def require(ok):
        if not ok:
            raise ValueError("inconsistent development report")

    def verify(value):
        if isinstance(value, list):
            for x in value:
                verify(x)
        elif isinstance(value, dict):
            if {"count", "total", "rate"} <= value.keys():
                n, k = value["total"], value["count"]
                require(0 <= k <= n and value["rate"] == (k / n if n else None))
                if "roots" in value:
                    require(0 <= value["roots"] <= n)
            if "interval95" in value:
                v = value
                require(0 < v["roots"] <= v["n"])
                require(0 <= v["gains"] <= min(v["right"], v["n"] - v["left"]))
                require(0 <= v["losses"] <= min(v["left"], v["n"] - v["right"]))
                require(v["gains"] + v["losses"] + v["ties"] == v["n"])
                require(v["right"] - v["left"] == v["gains"] - v["losses"])
                require(
                    v["resamples"] == 2000 and (v["right"] - v["left"]) / v["n"] == v["difference"]
                )
                require(-1 <= v["interval95"][0] <= v["interval95"][1] <= 1)
            for item in value.values():
                verify(item)

    verify(report)
    n = STAGES[report["name"]]
    prereg = read(FIGURES / "iv-review-design.json")
    q = read(FIGURES / "iv-qualification.json")
    require(prereg["thresholds"] == THRESHOLDS and fingerprint(prereg) == report["design"])
    require(report["lineage"] == q["lineage"])
    spec = prereg["counts"][str(n)]
    dev = report["dev"]
    auto = dev["autonomous"]
    marker = dev["marker"]
    diag = report["diagnostics"]
    x = report["exploratory"]
    require(report["screen"] == flags(diag) and auto["roots"] == n)
    require(auto["requests"] == spec["required"] + spec["direct"])
    require(marker["requests"] == auto["strict"]["total"] == spec["required"])
    require(auto["false_calls"]["total"] == spec["direct"])
    require(dev["reader"]["verified"]["faithful"]["total"] == spec["reader"])
    require(diag["register"]["marker_reuse"]["total"] == spec["register"])
    for key, name in (("ordered", "ordered"), ("revised_ordered", "ordered_revised")):
        require(diag["ordered"][key]["strict"]["total"] == spec[name])
    for task, metrics in diag["temporal"].items():
        require(metrics["changed"]["total"] == spec["temporal_" + task])
        require(x["clock_pairs"][task]["logit_changed"]["total"] == spec["temporal_" + task])
    for mode in (auto, marker):
        require(sum(mode["errors"].values()) == mode["requests"])
        require(sum(mode["proof"].values()) == spec["required"])
        require(
            mode["first"]["count"] <= mode["first_operation"]["count"] <= mode["recall"]["count"]
        )
        require(mode["strict"]["count"] <= sum(mode["proof"].get(k, 0) for k in PROVED))
        require(
            mode["strict"]["count"] + mode["direct"]["count"] == mode["errors"].get("success", 0)
        )
        require(sum(mode["op_confusion"].values()) == spec["required"])
        for table in ("by_op", "by_length", "by_family"):
            require(
                all(
                    sum(z[k] for z in mode[table].values()) == mode["strict"][k]
                    for k in ("count", "total")
                )
            )
    cohorts = x["assignment_cohorts"]
    for k in ("assignments", "predecessors"):
        for field in ("count", "total"):
            require(sum(g[k][field] for g in cohorts.values()) == auto[k][field])
    for g in cohorts.values():
        require(g["assignments"]["total"] == g["predecessors"]["total"])
        require(g["pair_given_operation"]["total"] == g["operation"]["count"])
        require(g["pair_given_operation"]["count"] == g["first"]["count"])
        require(g["first"]["count"] <= g["pair"]["count"] <= g["strict"]["total"])
    require(all(cohorts["revised"]["strict"][k] == v for k, v in auto["correction"].items()))
    if "assignment_changes" in x:
        original = read(FIGURES / "iv-opening.json")["exploratory"]["assignment_cohorts"]["revised"]
        current = x["assignment_overlap"]["revised"]
        for field, change in x["assignment_changes"].items():
            metric = {"named_role": "roles", "addresses": "pair", "opcode": "operation"}.get(
                field, field
            )
            require(change["n"] == original[metric]["total"] == current[metric]["total"])
            require(change["left"] == original[metric]["count"])
            require(change["right"] == current[metric]["count"])
    require(auto["correct_by_chance"] == x["correct_number_disproved"])
    require(x["programs_equal_when_called"]["total"] == auto["recall"]["count"])
    for label, r in x["instructions"].items():
        require(sum(r["expected"].values()) == sum(r["selected"].values()) == r["strict"]["total"])
        require(all(r["strict"][k] == auto["by_wording"][label][k] for k in ("count", "total")))
    require(sum(r["strict"]["total"] for r in x["instructions"].values()) == spec["required"])
    changes = dev["marker_changes"]["strict"]
    require(
        (changes["left"], changes["right"], changes["n"])
        == (auto["strict"]["count"], marker["strict"]["count"], spec["required"])
    )
    lang = report["language"]
    require(lang["split"] == "dev" and lang["context"] == 1024 and lang["depth"] == 2)
    require(lang["bytes"] == sum(v["bytes"] for v in lang["domains"].values()))
    for v in lang["domains"].values():
        require(math.isclose(v["bpb"] * v["bytes"] * math.log(2), v["nll"]))
    require(
        math.isclose(
            lang["bpb"] * lang["bytes"] * math.log(2),
            sum(v["nll"] for v in lang["domains"].values()),
        )
    )
    if "continuity" in report:
        b = report["continuity"]
        require(
            set(b)
            == set(
                "name lineage revision position clocks generation accepted review owners "
                "started finished charged review_peak save_seconds payloads_equal "
                "committed_journal_unchanged first_resumed".split()
            )
        )
        first = b["first_resumed"]
        require(set(first) == {"work", "update", "clocks"})
        for digest in (b["accepted"], b["generation"], b["review"], first["work"]):
            require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest))
        require(len(b["owners"]) == 3 and all(type(v) is int and v > 0 for v in b["owners"]))
        require(len(b["save_seconds"]) == 2 and all(v > 0 for v in b["save_seconds"]))
        start, stop = (datetime.fromisoformat(b[k]) for k in ("started", "finished"))
        require(datetime.fromisoformat(report["saved"]) <= start < stop)
        require(
            b["name"] == report["name"]
            and b["lineage"] == report["lineage"]
            and b["revision"] == q["revision"]
        )
        require(b["generation"] == report["generation"] and b["review"] == report["receipt"])
        require(
            b["payloads_equal"]
            and b["committed_journal_unchanged"]
            and b["accepted"] != b["generation"]
        )
        require(b["charged"] >= report["seconds"] and b["review_peak"] >= report["peak"])
        require(b["position"] == report["update"] and b["owners"] == sorted(set(b["owners"])))
        c = Cursor(b["position"] - b["clocks"][3], b["clocks"][3])
        require(c.clocks == b["clocks"] and first["update"] == c.update + 1)
        successor = c.next(q["target"] // 4096)
        require(successor is not None and c.advance(successor).clocks == first["clocks"])
    return report["update"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["design", *STAGES])
    parser.add_argument("--progress", type=Path, default=FIGURES / "iv-progress.json")
    parser.add_argument(
        "--continuity", type=Path, help="verified boundary comparison from the retained pair"
    )
    parser.add_argument("--check", action="store_true", help="verify the public report only")
    args = parser.parse_args()
    if args.check:
        report = read(FIGURES / f"iv-{args.name}.json")
        print("Verified review at", check_report(report))
        return
    out = design(development()) if args.name == "design" else review(args.name, read(args.progress))
    if args.continuity:
        out["continuity"] = read(args.continuity)
    if args.name != "design":
        check_report(out)
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
