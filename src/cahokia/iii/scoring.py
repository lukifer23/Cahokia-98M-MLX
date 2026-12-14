"""Private presentation evidence and root-level scoring. MLX independent."""

import math
from collections import defaultdict
from dataclasses import asdict
import re

from .batch import operands
from .config import CALL, fingerprint
from .execution import support
from .schedule import FAMILIES

INTEGER = re.compile(r"(?:0|-?[1-9][0-9]*)")
VALID = ("reference", "structural", "probed")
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
        width=len(want),
        formatted=canonical,
        sign=canonical and target.startswith("-") == predicted.startswith("-"),
        length=len(want) == len(got),
        magnitude=want == got,
        places=[i < len(got) and v == got[-1 - i] for i, v in enumerate(reversed(want))],
    )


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
        flags["substitution"] = verified["exact"] and swapped["exact"]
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


def aggregate(rows):
    auto = [r for r in rows if r["condition"] == "autonomous"]
    calls = [r for r in auto if r["required"]]
    direct = [r for r in auto if not r["required"]]
    numeric = [r["numeric"] for r in rows if r["numeric"]]
    places = [v for r in numeric for v in r["places"]]
    outcomes = ("reference", "structural", "probed", "accidental", "untested")
    return dict(
        exact=total(rows, "exact"),
        termination=total(rows, "stopped"),
        call_recall=total(calls, "called"),
        false_calls=total(direct, "called"),
        autonomous_joint=total(calls, "joint"),
        valid_execution=total([r for r in rows if r["status"] is not None], "valid"),
        computation=total(
            [r for r in rows if r["required"] and r["condition"] in ("autonomous", "marker")],
            "computed",
        ),
        correct_direct=total(direct, "clean"),
        direct_including_calls=total(direct, "exact"),
        correct_direct_on_false_call=total([r for r in direct if r["called"]], "exact"),
        support={k: sum(r["equivalent"] == k for r in rows) for k in outcomes},
        sign=total(numeric, "sign"),
        length=total(numeric, "length"),
        magnitude=total(numeric, "magnitude"),
        places=ratio(sum(places), len(places)),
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
        decoding_seconds=times,
        primary={key: ratio(sum(v), len(v)) for key, v in flags.items()},
        discrimination=math.fsum(margins) / len(margins) if margins else None,
        by_condition={f"{a}/{b}": aggregate(v) for (a, b), v in sorted(sections.items())},
    )
