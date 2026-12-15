"""Aggregate real managed decoder responses. No model loader or evaluation admission."""

from collections import Counter, defaultdict
from statistics import fmean
import math

from cahokia.iii.artifacts import sign, check
from cahokia.iii.protocol import ROOTS, TOKENS, intervals, validate
from cahokia.iii.scoring import INTEGER, decimal_score, grade

from .binding import CONDITIONS, VERSION, panel


def continuation(target, text, stop):
    """Free generation only. Count decisions reached on a still-correct prefix."""
    if not INTEGER.fullmatch(target) or stop not in ("turn", "length", "invalid"):
        raise ValueError("integer target and explicit decoder stop required")
    want = target.lstrip("-")
    got = text.removeprefix("-")
    minus = target.startswith("-")
    signed = minus == text.startswith("-")
    boundary = (len(want) > 1 and set(want[1:]) == {"0"} and want[0] == "1") or set(want) == {
        "9"
    }
    c = Counter(n=1, turn=int(stop == "turn"), exact=int(text == target and stop == "turn"))
    numeric = decimal_score(target, text)
    for key in ("formatted", "sign", "length", "magnitude"):
        c[key] = int(numeric[key])
    for i, hit in enumerate(numeric["places"]):
        c[f"place/{i}"] += 1
        c[f"place_correct/{i}"] += hit
    for trait, present in (
        ("negative", minus),
        ("nonnegative", not minus),
        ("boundary", boundary),
        ("repeated", len(set(want)) < len(want)),
        ("internal_zero", "0" in want[1:-1]),
        ("width" + str(len(want)), True),
    ):
        if present:
            c[trait] += 1
            c["exact/" + trait] += c["exact"]
    if not text and minus:
        c["first/" + ("premature" if stop == "turn" else stop)] += 1
        return c
    if not signed:
        c["first/sign"] += 1
        return c
    for i, digit in enumerate(want):
        remaining = len(want) - i
        c[f"reached/{remaining}"] += 1
        if i == len(got):
            c["first/" + ("premature" if stop == "turn" else stop)] += 1
            return c
        if got[i] != digit:
            c[f"first/digit{i+1}"] += 1
            c["repeated_previous"] += int(i > 0 and got[i] == got[i - 1])
            return c
        c[f"correct/{remaining}"] += 1
    c["reached/0"] += 1
    if len(got) > len(want):
        c["first/overrun"] += 1
        c["repeated_previous"] += int(got[len(want)] == want[-1])
    elif stop == "turn":
        c["correct/0"] += 1
    else:
        c["first/" + stop] += 1
    return c


def addresses(reference, program):
    """A missing instruction is a field miss. A duplicate is conditional on a binary operation."""
    if len(reference) != 1 or reference[0][0] != 3:
        raise ValueError("expected single subtraction")
    _, left, right = reference[0]
    op, a, b = program[0] if program else (0, -1, -1)
    return dict(
        invoked=1,
        empty=int(not program),
        extra=int(len(program) > 1),
        opcode=int(op == 3),
        left=int(a == left),
        right=int(op > 1 and b == right),
        ordered=int(op > 1 and (a, b) == (left, right)),
        binary=int(op > 1),
        duplicate=int(op > 1 and a == b),
        single=int(len(program) == 1),
    )


def root_metrics(plan, responses, engine, *, observations=None):
    """One root in one condition. Never mix routing, forced calls or forced results."""
    cells = defaultdict(Counter)
    margins = defaultdict(list)
    for (index, mode, other), response in zip(plan.requests, responses, strict=True):
        if other is not None or mode != response.condition:
            raise ValueError("misaligned intervention")
        e = plan.events[index]
        score = grade(e, response, engine)
        if not (0 <= score["marker"] <= 1 and math.isfinite(score["margin"])):
            raise ValueError("invalid routing evidence")
        if observations is not None:
            program = response.execution.program if response.execution is not None else None
            observations.append(dict(index=index, program=program, **score))
        name = mode if e.required else "direct"
        a = cells[name]
        a.update(continuation(e.answer, response.text, response.stop))
        if mode == "autonomous":
            a["calls"] += score["called"]
            margins[name].append(score["margin"])
            a["p_call_sum"] += score["marker"]
        if not e.required:
            a["clean"] += score["clean"]
        elif mode != "verified":
            if response.execution is not None:
                a.update(addresses(e.program, response.execution.program))
            a["valid"] += score["valid"]
            a["value"] += score["computed"]
            if score["computed"]:
                a["agreement/" + score["equivalent"]] += 1
            a["supported"] += score["robust"]
            a["value_exact"] += score["computed"] and score["exact"]
            a["supported_exact"] += score["robust"] and score["exact"]
            direction = "forward" if e.program[0][1] < e.program[0][2] else "reverse"
            a[direction] += 1
            a[direction + "_supported"] += score["robust"]
            a[direction + "_joint"] += score["robust"] and score["exact"]
    if set(cells) != {"autonomous", "direct", "marker", "verified"} or any(
        s["n"] != 4 for s in cells.values()
    ):
        raise ValueError("incomplete binding root")
    for key in ("marker", "autonomous"):
        a = cells[key]
        if a["forward"] != 2 or a["reverse"] != 2:
            raise ValueError("lost display or query reversal")
        for field in ("supported", "supported_exact"):
            a["all_four_" + field] = int(a[field] == 4)
    for key, values in margins.items():
        cells[key]["mean_margin"] = fmean(values)
    return {k: dict(v) for k, v in cells.items()}


def measure(model, tok, engine, *, guard, binding):
    """Keep individual decisions private for paired checks on the same prompt."""
    from cahokia.iii.inference import intervention

    if not callable(guard):
        raise ValueError("managed guard required")
    records = []
    for condition, plan in panel(model.config, tok, engine):
        guard()
        responses = (
            intervention(
                model, tok, engine, plan.events[i], mode, depth=2, limit=TOKENS, guard=guard
            )
            for i, mode, _ in plan.requests
        )
        observations = []
        scores = root_metrics(plan, responses, engine, observations=observations)
        records.append(
            dict(
                condition=condition,
                index=plan.index,
                scenario=plan.identity,
                scores=scores,
                observations=observations,
            )
        )
    return sign(dict(protocol=VERSION, binding=binding, records=records))


def paired_change(before, after, name, mode, field):
    """Each independent root contributes a proportion, including misses on uncalled rows."""
    denom = (
        1
        if field.startswith("all_four_")
        else 2 if field in ("forward_supported", "reverse_supported") else 4
    )
    if (
        len(before) != ROOTS
        or len(after) != ROOTS
        or any(type(r[field]) is not int or not 0 <= r[field] <= denom for r in before + after)
    ):
        raise ValueError("bad paired numerator or sample size")
    deltas = [(v[field] - u[field]) / denom for u, v in zip(before, after, strict=True)]
    if field == "calls" and mode == "direct":
        deltas = [-d for d in deltas]
        field = "false_calls_avoided"
    return field, dict(
        intervals(deltas, f"{VERSION}/{name}/{mode}/{field}"),
        improved=sum(d > 0 for d in deltas),
        regressed=sum(d < 0 for d in deltas),
        unchanged=sum(d == 0 for d in deltas),
    )


def compare(left, right):
    """Pair by semantic root within each condition. Return only aggregate counts and intervals."""
    for report in (left, right):
        if check(report)["protocol"] != VERSION or len(report["records"]) != ROOTS * len(
            CONDITIONS
        ):
            raise ValueError("wrong diagnostic protocol or size")
    for key in ("config", "tokenizer", "evaluator", "data", "run"):
        if left["binding"][key] != right["binding"][key]:
            raise ValueError("incompatible comparison")
    result = {}
    for j, name in enumerate(CONDITIONS):
        samples = []
        for arm in (left, right):
            rows = arm["records"][j :: len(CONDITIONS)]
            if any(r["condition"] != name or r["index"] != i for i, r in enumerate(rows)):
                raise ValueError("panel order changed")
            samples.append(rows)
        a, b = samples
        ids = [r["scenario"] for r in a]
        if len(set(ids)) != ROOTS or ids != [r["scenario"] for r in b]:
            raise ValueError("not paired by root")
        result[name] = {}
        for mode in ("autonomous", "direct", "marker", "verified"):
            x, y = ([r["scores"][mode] for r in arm] for arm in samples)
            for row in x + y:
                if row["n"] != 4 or any(not math.isfinite(v) for v in row.values()):
                    raise ValueError("condition denominator or score changed")
                if mode in ("marker", "autonomous"):
                    if (
                        row["forward"] != 2
                        or row["reverse"] != 2
                        or row["forward_supported"] + row["reverse_supported"]
                        != row["supported"]
                        or not (
                            0
                            <= row["supported_exact"]
                            <= row["supported"]
                            <= row["value"]
                            <= row["valid"]
                            <= 4
                        )
                        or any(
                            row["all_four_" + k] != int(row[k] == 4)
                            for k in ("supported", "supported_exact")
                        )
                    ):
                        raise ValueError("inconsistent program evidence")

            def totals(rows):
                counter = Counter()
                for row in rows:
                    counter.update(row)
                if "mean_margin" in counter:
                    counter["mean_margin"] /= ROOTS
                return dict(counter)

            program = [
                "all_four_supported",
                "all_four_supported_exact",
                "supported_exact",
                "forward_supported",
                "reverse_supported",
            ]
            fields = {
                "direct": ["clean", "calls"],
                "verified": ["exact"],
                "marker": program,
                "autonomous": [*program, "calls"],
            }[mode]
            paired = dict(paired_change(x, y, name, mode, k) for k in fields)
            result[name][mode] = dict(before=totals(x), after=totals(y), paired=paired)
    return result


def routing(record):
    """Read an existing public-development protocol receipt. Return no observation identifiers."""
    if check(record)["settings"]["split"] != "development":
        raise ValueError("only development evidence")
    validate(record)
    groups = defaultdict(list)
    for root in record["roots"]:
        for x in root["rows"]:
            if x["condition"] != "autonomous":
                continue
            if not math.isfinite(x["margin"]):
                raise ValueError("missing call margin")
            for name in ("all", root["family"]):
                groups[name, x["required"]].append(x)
    return {
        name
        + ("/required" if required else "/direct"): dict(
            n=len(xs),
            calls=sum(x["called"] for x in xs),
            clean=sum(x["clean"] for x in xs if not required),
            mean_probability=fmean(x["marker"] for x in xs),
            mean_margin=fmean(x["margin"] for x in xs),
            near_tie=sum(abs(x["margin"]) < 1 for x in xs),
            misses_by_one_or_more=sum(required and x["margin"] <= -1 for x in xs),
        )
        for (name, required), xs in groups.items()
    }
