"""Supplement IV development reviews without changing training, opening blind data or scoring new replies."""

from collections import Counter, defaultdict
from contextlib import closing
import argparse
import json
from pathlib import Path
import sqlite3

from cahokia.iii.config import fingerprint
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
    for k, s in scores.items():
        c = panel[k]
        a = primary[k]
        tape = a["program"]
        value = a["execution"]
        called = bool(tape)
        exact = a["terminated"] and a["text"] == c.answer
        correct = bool(value and value["status"] == "ok" and str(value["value"]) == c.answer)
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
            expected = c.tape[0]
            uses = register_use(program)
            s.update(
                marker_pair=equal_action(expected, (expected[0], *program[0][1:])),
                marker_first=equal_action(expected, program[0]),
                marker_reuse=bool(uses),
                marker_registers=register_use(c.tape) == uses,
                ordered=ordered(c),
                revised_ordered=ordered(c) and c.changed,
                unfamiliar_subtraction=c.wording == "op3.5" and expected[1] != expected[2],
                any_reuse=bool(s["register_uses"]),
            )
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
        screen=flags(sample_all),
    )
    if name in ("main", "late"):
        earlier = read_review("opening", panel, d)
        paired_changes = trend(earlier, data)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["design", *STAGES])
    parser.add_argument("--progress", type=Path, default=FIGURES / "iv-progress.json")
    args = parser.parse_args()
    out = design(development()) if args.name == "design" else review(args.name, read(args.progress))
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
