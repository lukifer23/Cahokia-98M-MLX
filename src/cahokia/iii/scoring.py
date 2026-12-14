"""Private presentation evidence and root-level scoring. MLX independent."""

import math
from collections import Counter, defaultdict
import re

from .batch import operands
from .config import CALL, fingerprint
from .execution import support

INTEGER = re.compile(r"(?:0|-?[1-9][0-9]*)")
VALID = ("reference", "structural", "probed")
AGREEMENT = (*VALID, "accidental", "untested")
PRIMARY = (
    "copy",
    "echo",
    "substitution",
    "actions",
    "computation",
    "edited",
    "joint_edits",
    "registers",
    "joint_registers",
    "transition",
    "missing",
    "invariance",
    "integrated",
)


def decimal_score(target, predicted):
    """Fixed target places from the right. No stripping or reparsing malformed answers."""
    if not INTEGER.fullmatch(target):
        return None
    canonical = bool(INTEGER.fullmatch(predicted))
    want = target.removeprefix("-")
    got = predicted.removeprefix("-") if canonical else ""
    return dict(
        signed=target.startswith("-"),
        polarity="negative" if target.startswith("-") else "zero" if target == "0" else "positive",
        width=len(want),
        formatted=canonical,
        sign=canonical and target.startswith("-") == predicted.startswith("-"),
        length=len(want) == len(got),
        magnitude=want == got,
        places=[i < len(got) and v == got[-1 - i] for i, v in enumerate(reversed(want))],
    )


def writer_counts(reference, program):
    """Score actual invoked writers. Missing instructions count as failures through reference HALT."""
    recorded = []
    for i, (opcode, left, right) in enumerate((*reference, (0, -1, -1))):
        observed = (
            program[i] if i < len(program) else (0, -1, -1) if i == len(program) else (-1, -1, -1)
        )
        recorded.append(
            dict(
                opcode=opcode,
                chosen=observed[0],
                left=observed[1] == left if opcode else None,
                right=observed[2] == right if opcode > 1 else None,
            )
        )
    return recorded


def grade(event, response, engine, *, expected=None):
    condition = response.condition
    auto = condition == "autonomous"
    target = event.answer if expected is None else expected
    if expected is not None and condition not in ("swapped", "opposite"):
        raise ValueError("only a verified alternative can change the target")
    actual = response.execution
    requested = auto and response.first == CALL
    if (actual is not None) != (requested or condition == "marker"):
        raise ValueError("call and execution provenance disagree")
    status = actual.result.status if actual else None
    valid = status == "ok"
    computed = bool(event.required and valid and str(actual.result.value) == event.answer)
    equivalence = (
        support(engine, event.program, actual.program, operands(event)) if computed else None
    )
    exact = response.stop == "turn" and response.text == target
    joint = bool(auto and requested and computed and exact)
    return dict(
        member=event.member,
        condition=condition,
        required=event.required,
        called=requested,
        valid=valid,
        status=status,
        computed=computed,
        writer=(
            writer_counts(event.program, actual.program)
            if actual is not None and event.required
            else None
        ),
        tape=fingerprint(actual.program) if actual is not None else None,
        equivalent=equivalence,
        robust=computed and equivalence in VALID,
        exact=exact,
        joint=joint,
        clean=exact and auto and not requested,
        stopped=response.stop == "turn",
        stop=response.stop,
        control=response.control,
        output=fingerprint([response.tokens, response.stop, response.control]),
        marker=response.marker_probability,
        margin=response.marker_margin,
        turn=response.turn_probability,
        seconds=response.seconds,
        numeric=decimal_score(target, response.text),
    )


def root_scores(family, rows):
    observations = {(r["condition"], r["member"]): r for r in rows}
    if len(observations) != len(rows):
        raise ValueError("duplicate presentation")
    auto = {m: r for (cond, m), r in observations.items() if cond == "autonomous"}
    flags = {}
    if family == "copy":
        flags["copy"] = next(iter(auto.values()))["clean"]
    elif family == "echo":
        verified, swapped = (
            next(r for r in rows if r["condition"] == k) for k in ("verified", "swapped")
        )
        flags["echo"] = verified["exact"]
        flags["substitution"] = (
            verified["exact"] and swapped["exact"] and verified["output"] != swapped["output"]
        )
    elif family == "familiar":
        flags["familiar_actions"] = not auto["get0"]["called"] and auto["use0"]["called"]
        flags["familiar_joint"] = auto["use0"]["joint"] and auto["use0"]["robust"]
    elif family == "fork":
        flags["novel_execution"] = all(auto[k]["robust"] for k in ("base", "edit"))
        flags["novel_joint"] = flags["novel_execution"] and all(
            auto[k]["joint"] for k in ("base", "edit")
        )
    elif family == "action":
        flags["actions"] = not auto["get0"]["called"] and auto["use0"]["called"]
        flags["computation"] = auto["use0"]["joint"] and auto["use0"]["robust"]
    elif family in ("edit", "register"):
        pair = [auto[k] for k in ("base", "edit")]
        key = "edited" if family == "edit" else "registers"
        suffix = "edits" if family == "edit" else "registers"
        flags[key] = all(r["robust"] for r in pair)
        flags["joint_" + suffix] = all(r["robust"] and r["joint"] for r in pair)
    elif family == "time":
        flags["transition"] = all(auto[k]["clean"] for k in ("before", "equal", "after"))
        flags["missing"] = auto["missing"]["clean"]
    elif family == "invariance":
        flags["invariance"] = all(
            r["joint"] if r["required"] else r["clean"] for r in auto.values()
        )
    elif family == "integrated":
        flags["integrated"] = (
            all(auto[m]["joint"] and auto[m]["robust"] for m in ("before", "equal", "after"))
            and auto["missing"]["clean"]
        )
    return flags


def ratio(a, b):
    if not 0 <= a <= b:
        raise ValueError("invalid numerator or denominator")
    return dict(hits=a, total=b, rate=a / b if b else None)


def total(rows, field):
    return ratio(sum(r[field] for r in rows), len(rows))


def writer_summary(rows):
    programs = [r["writer"] for r in rows if r["writer"] is not None]
    slots = defaultdict(list)
    for fields in programs:
        for i, r in enumerate(fields):
            slots[i].append(r)

    def count(items):
        return dict(
            opcode=ratio(sum(x["opcode"] == x["chosen"] for x in items), len(items)),
            confusion=dict(Counter(f"{x['opcode']}/{x['chosen']}" for x in items)),
            halt=total([dict(ok=x["chosen"] == 0) for x in items if x["opcode"] == 0], "ok"),
            left=total([x for x in items if x["left"] is not None], "left"),
            right=total([x for x in items if x["right"] is not None], "right"),
        )

    return dict(
        invocations=len(programs),
        all=count([x for f in programs for x in f]),
        by_slot={str(k): count(v) for k, v in slots.items()},
    )


def aggregate(rows):
    auto = [r for r in rows if r["condition"] == "autonomous"]
    calls = [r for r in auto if r["required"]]
    direct = [r for r in auto if not r["required"]]
    numeric = [r["numeric"] for r in rows if r["numeric"]]
    places = [v for r in numeric for v in r["places"]]

    def preference(items):
        return dict(
            n=len(items),
            marker=math.fsum(x["marker"] for x in items) / len(items) if items else None,
            margin=math.fsum(x["margin"] for x in items) / len(items) if items else None,
            turn=math.fsum(x["turn"] for x in items) / len(items) if items else None,
        )

    return dict(
        exact=total(rows, "exact"),
        termination=total(rows, "stopped"),
        call_recall=total(calls, "called"),
        false_calls=total(direct, "called"),
        call_precision=total([r for r in auto if r["called"]], "required"),
        marker_when_required=preference(calls),
        marker_when_direct=preference(direct),
        writer=writer_summary(rows),
        autonomous_joint=total(calls, "joint"),
        valid_execution=total([r for r in rows if r["status"] is not None], "valid"),
        computation=total(
            [r for r in rows if r["required"] and r["condition"] in ("autonomous", "marker")],
            "computed",
        ),
        correct_direct=total(direct, "clean"),
        direct_including_calls=total(direct, "exact"),
        correct_direct_on_false_call=total([r for r in direct if r["called"]], "exact"),
        support={k: sum(r["equivalent"] == k for r in rows) for k in AGREEMENT},
        sign=total(numeric, "sign"),
        length=total(numeric, "length"),
        magnitude=total(numeric, "magnitude"),
        places=ratio(sum(places), len(places)),
        by_place={
            str(i): ratio(
                sum(bool(v["places"][i]) for v in numeric if v["width"] > i),
                sum(v["width"] > i for v in numeric),
            )
            for i in range(max((v["width"] for v in numeric), default=0))
        },
        seconds=sum(r["seconds"] for r in rows),
    )


def language_summary(documents):
    domains = defaultdict(list)
    for d in documents:
        domains[d["domain"]].append(d)
        domains["pooled"].append(d)
    summary = {}
    for key, items in domains.items():
        nll = math.fsum(d["nll"] for d in items)
        byte_count = sum(d["bytes"] for d in items)
        labels = sum(d["labels"] for d in items)
        if nll < 0 or not math.isfinite(nll) or min(byte_count, labels) < 1:
            raise ArithmeticError("invalid natural evidence")
        summary[key] = dict(
            groups=len(items),
            bpb=nll / byte_count / math.log(2),
            nll=nll,
            bytes=byte_count,
            labels=labels,
            perplexity=math.exp(nll / labels),
        )
    return summary


def competency(roots):
    # Fixed longitudinal challenge with nested taught-width diagnostics.
    scores = defaultdict(list)
    for r in roots:
        if r["family"] not in ("copy", "echo"):
            continue
        primary = root_scores(r["family"], r["rows"])
        for k, value in primary.items():
            scores[k].append((r["rows"][0]["numeric"], value))
    out = {}
    for k, items in scores.items():
        solved = [n for n, ok in items if ok]

        def widths(lo, hi):
            cases = [v for n, v in items if lo <= n["width"] <= hi]
            return ratio(sum(cases), len(cases))

        out[k] = dict(
            core=widths(1, 3),
            longer=widths(4, 5),
            carry_beyond=widths(6, 10),
            by_width={
                str(i): widths(i, i) for i in range(1, 11) if any(n["width"] == i for n, _ in items)
            },
            lengths_solved=len({n["width"] for n in solved}),
            solved={
                p: sum(n["polarity"] == p for n in solved) for p in ("negative", "zero", "positive")
            },
        )
    return out


def edits(roots):
    """Stratify edited roots by identifiability and count actual program changes."""
    counts = defaultdict(Counter)
    for root in roots:
        if root["family"] not in ("register", "edit", "fork"):
            continue
        group = "changed" if root["changed_target"] else "same"
        for mode in ("autonomous", "marker"):
            by_name = {r["member"]: r for r in root["rows"] if r["condition"] == mode}
            base, change = by_name["base"], by_name["edit"]
            both = base["tape"] is not None and change["tape"] is not None
            entry = counts["/".join([root["family"], group, mode])]
            entry.update(
                roots=1,
                both_invoked=int(both),
                changed_tape=int(both and base["tape"] != change["tape"]),
                both_computed=int(base["computed"] and change["computed"]),
                both_robust=int(base["robust"] and change["robust"]),
                both_exact=int(base["exact"] and change["exact"]),
            )
    return {k: dict(v) for k, v in sorted(counts.items())}


def readout(roots):
    """Top-rank and paired preference at the first differing target, on identical histories."""
    contrasts = [r["contrast"] for r in roots if r["family"] == "echo"]
    if not contrasts:
        return None

    def decision(c, key):
        return c[key]["nll"][c["decision"]]

    def wins(c):
        return decision(c, "genuine") < decision(c, "foil") and decision(
            c, "substituted"
        ) < decision(c, "original")

    n = len(contrasts)
    return dict(
        roots=n,
        prefix=dict(Counter(str(c["decision"]) for c in contrasts)),
        both_preferred=ratio(sum(wins(c) for c in contrasts), n),
        both_rank_one=ratio(
            sum(
                all(c[k]["ranks"][c["decision"]] == 1 for k in ("genuine", "substituted"))
                for c in contrasts
            ),
            n,
        ),
        both_sequence_preferred=ratio(
            sum(c["genuine_margin"] > 0 and c["swapped_margin"] > 0 for c in contrasts), n
        ),
        conditional={
            k: dict(
                mean_decision_rank=math.fsum(c[k]["ranks"][c["decision"]] for c in contrasts) / n,
                mean_decision_probability=math.fsum(math.exp(-decision(c, k)) for c in contrasts)
                / n,
                mean_turn_probability=math.fsum(math.exp(-c[k]["nll"][-1]) for c in contrasts) / n,
            )
            for k in ("genuine", "substituted", "original", "foil")
        },
    )


def summarize(roots, documents):
    flags = defaultdict(list)
    sections = defaultdict(list)
    margins = []
    times = 0.0
    for root in roots:
        family = root["family"]
        for key, value in root_scores(family, root["rows"]).items():
            flags[key].append(value)
        for row in root["rows"]:
            sections[(family, row["condition"])].append(row)
            sections[("all", row["condition"])].append(row)
            times += row["seconds"]
        if family == "echo":
            margins.append(root["contrast"]["discrimination"])
    return dict(
        language=language_summary(documents),
        competency=competency(roots),
        edited_targets=edits(roots),
        echo_preference=readout(roots),
        presentations=sum(len(r["rows"]) for r in roots),
        decoding_seconds=times,
        primary={key: ratio(sum(v), len(v)) for key, v in flags.items()},
        discrimination=math.fsum(margins) / len(margins) if margins else None,
        by_condition={f"{a}/{b}": aggregate(v) for (a, b), v in sorted(sections.items())},
    )
