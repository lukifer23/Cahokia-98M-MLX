"""Recount matched depth and display effects on retained native invocations."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import fmean, median

from cahokia.iii.config import fingerprint
from scripts import iii_native_cases as native
from scripts.confluence_analysis import behavior, standard

MODES = ("original", "swapped")
ROLES = ("lhs", "rhs")


def pair(trace, phase):
    return tuple(trace[a][phase] for a in ROLES)


def address(trace):
    if not trace["tape"]:
        return "halt"
    if len(trace["tape"]) != 1:
        return "multiple"
    op, a, b = trace["tape"][0]
    if op < 2 or max(a, b) > 2:
        return "other"
    return str(a) + str(b)


def check_trace(t, expected, row=None):
    op, lhs, rhs = expected
    if row is not None and (
        row["output"] != t["response_id"]
        or fingerprint(t["tape"]) != row["tape"]
        or any(
            row[k] != t[key]
            for k, key in (
                ("margin", "margin"),
                ("exact", "exact"),
                ("valid", "valid"),
                ("robust", "supported"),
            )
        )
    ):
        raise ValueError("different program from matched replay")
    if (
        len(t["tape"]) != t["instruction_count"]
        or t["expected_op"] != op
        or t["supported_exact"] != (t["supported"] and t["exact"])
        or any(
            t[side]["final"] != (t[side]["post"] == wanted)
            or t[side]["original"] != (t[side]["pre"] == wanted)
            or t[side]["changed"] != (t[side]["pre"] != t[side]["post"])
            or not -1 <= t[side]["gate"] <= 1
            for side, wanted in zip(ROLES, (lhs, rhs), strict=True)
        )
    ):
        raise ValueError("unmatched writer observation")
    if t["selected_op"] >= 2 and list(pair(t, "post")) != list(t["tape"][0][1:]):
        raise ValueError("wrong selected address")


def moves(t, expected):
    op, lhs, rhs = expected
    (obsolete,) = {0, 1, 2} - {lhs, rhs}

    def acceptable(p):
        return p == (lhs, rhs) or (op == 2 and p == (rhs, lhs))

    before, after = pair(t, "pre"), pair(t, "post")
    raw, final = map(acceptable, (before, after))
    return dict(
        n=1,
        raw=int(raw),
        selected=int(final),
        repaired=int(final and not raw),
        harmed=int(raw and not final),
        changed=int(before != after),
        wrong_unchanged=int(not raw and after == before),
        raw_stale=int(obsolete in before),
        selected_stale=int(obsolete in after),
        correct_opcode=int(t["operation"]),
        correct_operation_wrong_address=int(t["operation"] and not final),
        exact=int(t["supported_exact"]),
        read_wrong_value=int(t["wrong_value"] and t.get("read_exact", False)),
    )


def reversal(record, endpoint, probe):
    """Join the supplied marker to both free decisions, then count all literal pairs privately."""
    source = {
        g["root"]: g["observed"]
        for g in endpoint["contrasts"]["records"]
        if g["family"] == "records"
    }
    response = {(r["root"], r["member"]): r for r in probe["response"]}
    if len(response) != 128 or len(source) != 64:
        raise ValueError("incomplete order trace")
    choices, switches, attribution = (defaultdict(Counter) for _ in range(3))
    details, distance = (defaultdict(list) for _ in range(2))
    for root, events, rows in native.joined(record, "development"):
        if root["family"] != "records":
            continue
        identity = root["scenario"]
        for event in events:
            if not event.required:
                continue
            name = event.member
            contrast = source[identity][name]
            r = response.pop((identity, name))
            a, b = (r[mode] for mode in MODES)
            op, left, right = event.program[0]
            original = (op, left, right)
            swapped = (op, *[(1 - i if i < 2 else i) for i in (left, right)])
            check_trace(a, original, rows[name, "marker"])
            check_trace(b, swapped)
            first, second = map(address, (a, b))
            both_call = contrast["called"] and contrast["swapped_call"]
            if (
                contrast["original"] != (contrast["called"] and a["supported_exact"])
                or contrast["swapped"] != (contrast["swapped_call"] and b["supported_exact"])
                or contrast["both"] != (both_call and a["supported_exact"] and b["supported_exact"])
                or contrast["same_tape"] != (both_call and a["tape"] == b["tape"])
                or contrast["fixed_slots"] != (both_call and first == second == "02")
            ):
                raise ValueError("autonomous display decision differs from marker replay")
            if both_call:
                choices[name + "/calls"][first + "/" + second] += 1
            choices[name + "/marker"][first + "/" + second] += 1
            # The address grid is a diagnostic of first-slot selection, not of arithmetic support.
            for mode, t, target in zip(MODES, (a, b), (original, swapped), strict=True):
                details[name + "/" + mode].append(t)
                attribution[name + "/" + mode].update(moves(t, target))
            for k in ("pre", "post"):
                u, v = pair(a, k), pair(b, k)
                remapped = tuple(1 - i if i < 2 else i for i in u)
                switches[name + "/" + k].update(
                    n=1,
                    flat=int(u == v),
                    follows_display=int(remapped == v and remapped != u),
                    swaps_equivalent_addends=int(op == 2 and remapped[::-1] == v and remapped != v),
                    both_supported=int(a["supported_exact"] and b["supported_exact"]),
                )
            for layer, value in zip(
                ("prompt1", "prompt2", "marker1"), r["relative_distance"], strict=True
            ):
                if not isfinite(value) or value < 0:
                    raise ValueError("invalid representation distance")
                distance[name + "/" + layer].append(value)
    if response:
        raise ValueError("unmatched reversal")
    return dict(
        addresses=dict(choices),
        switches=dict(switches),
        attribution=dict(attribution),
        writer={k: behavior.summarize(v) for k, v in details.items()},
        relative_distance={
            k: dict(n=len(v), mean=fmean(v), median=median(v), zero=v.count(0), maximum=max(v))
            for k, v in distance.items()
        },
    )


def program_paths(probe, record):
    """Join the cached programs to every Standard invocation, including routing misses.

    A reference to a written register can occur in a dead branch. Use the dependencies
    of the final expression for coverage. This diagnostic makes no equivalence claim.
    """
    from cahokia.compute.program import OPS
    from cahokia.iii.batch import operands
    from cahokia.iii.execution import expression
    from scripts.iii_program_audit import literals

    out = defaultdict(Counter)
    observations = iter(probe["programs"]["observations"])
    for index, (root, events, rows) in enumerate(native.joined(record, "development")):
        for e in events:
            if not e.required:
                continue
            item = next(observations)
            t = item["trace"]
            auto, marker = rows[e.member, "autonomous"], rows[e.member, "marker"]
            used = auto if auto["called"] else marker
            tape = t["tape"]
            n = len(operands(e))
            actual = set(literals(expression(tape, n)[0])) if tape else set()
            want = set(literals(expression(e.program, n)[0]))
            if (
                (item["root"], item["member"]) != (index, e.member)
                or t["called"] != auto["called"]
                or fingerprint(tape) != used["tape"]
                or t["response_id"] != used["output"]
                or t["instruction_count"] != len(tape)
                or t["selected_op"] != (tape[0][0] if tape else -1)
                or t["expected_op"] != e.program[0][0]
                or t["operation"] != (t["selected_op"] == t["expected_op"])
                or t["wrong_value"] != (used["valid"] and not used["computed"])
                or any(used[k] != marker[k] for k in ("tape", "output", "valid", "exact", "robust"))
            ):
                raise ValueError("unmatched cached program")
            label = OPS[t["selected_op"]] if tape else "halt"
            keys = ["all", root["family"]]
            if root["family"] in ("records", "reduction"):
                keys.append(root["family"] + "/" + e.member)
            for k in keys:
                s = out[k]
                s["first/" + label] += 1
                s["length/" + str(len(tape))] += 1
                s.update(
                    n=1,
                    calls=int(auto["called"]),
                    opcode=int(t["operation"]),
                    fewer_writes=int(len(tape) < len(e.program)),
                    prior_register=int(
                        any(
                            32 <= a < 32 + j
                            for j, (op, u, v) in enumerate(tape)
                            for a in ((u, v) if op > 1 else (u,))
                        )
                    ),
                    covers=int(want <= actual),
                    same_dependencies=int(want == actual),
                    wrong=int(t["wrong_value"]),
                    faithful_wrong=int(t["wrong_value"] and t.get("read_exact", False)),
                    autonomous_wrong=int(auto["called"] and t["wrong_value"]),
                    autonomous_faithful_wrong=int(
                        auto["called"] and t["wrong_value"] and t.get("read_exact", False)
                    ),
                )
    if next(observations, None) is not None:
        raise ValueError("unexpected cached program")
    return dict(out)


def verify_paths(cells, programs):
    sizes = {
        "all": 1408,
        "records": 128,
        "integrated": 192,
        "reduction": 256,
        **{"reduction/" + k: 64 for k in ("base", "edit", "sum", "span")},
        "records/sum": 64,
        "records/difference": 64,
    }
    for k, n in sizes.items():
        if cells[k]["n"] != n:
            raise ValueError("wrong trace denominator")
    for k, s in cells.items():
        if (
            any(
                sum(v for key, v in s.items() if key.startswith(prefix)) != s["n"]
                for prefix in ("first/", "length/")
            )
            or any(type(v) is not int or not 0 <= v <= s["n"] for v in s.values())
            or not s["autonomous_faithful_wrong"] <= s["faithful_wrong"] <= s["wrong"]
            or not s["autonomous_faithful_wrong"]
            <= s["autonomous_wrong"]
            <= min(s["wrong"], s["calls"])
            or s["same_dependencies"] > s["covers"]
        ):
            raise ValueError("inconsistent cached program counts")
        if "/" not in k:
            for mode in ("marker", "autonomous"):
                group = k + "/" + mode
                # behavior.development emits an autonomous group only for actual calls.
                # Check absence against both independent counts, never invent an empty row.
                if mode == "autonomous" and s["calls"] == 0:
                    if group in programs or programs[k + "/marker"]["counts"]["called"] != 0:
                        raise ValueError("unexpected autonomous program")
                    continue
                if group not in programs:
                    raise ValueError("missing invoked program group")
                actual = programs[group]["counts"]
                if actual["called"] != s["calls"]:
                    raise ValueError("wrong autonomous count")
                prefix = "autonomous_" if mode == "autonomous" else ""
                if (
                    s["calls" if prefix else "n"] != actual["n"]
                    or s[prefix + "wrong"] != actual.get("wrong_value", 0)
                    or s[prefix + "faithful_wrong"] != actual.get("read_wrong_result_faithfully", 0)
                ):
                    raise ValueError("different program replay")
    for family in ("reduction", "records"):
        combined = Counter()
        for k, s in cells.items():
            if k.startswith(family + "/"):
                combined.update(s)
        if combined != Counter(cells[family]):
            raise ValueError("missing program subgroup")


def depth(probe, record):
    """Compare matched autonomous requests. The depth panel does not store the individual tapes."""
    groups = defaultdict(list)
    for r in probe["cases"]["rows"]:
        groups[r["key"]].append(r)
    summaries = defaultdict(list)
    pairs = defaultdict(Counter)
    roots = defaultdict(set)
    effects = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for root in record["roots"]:
        if root["index"] >= 8:
            continue
        for native_row in root["rows"]:
            if native_row["condition"] != "autonomous":
                continue
            key = fingerprint([root["scenario"], native_row["member"]])
            if key not in groups:
                continue
            a, b, c = groups.pop(key)
            if (
                [v["depth"] for v in (a, b, c)] != [1, 2, 3]
                or any(
                    v["family"] != root["family"]
                    or v["required"] != native_row["required"]
                    or v["root"] != root["scenario"]
                    or v["seconds"] <= 0
                    for v in (a, b, c)
                )
                or (
                    b["call"],
                    b["valid"],
                    b["supported"],
                    b["margin"],
                    b["probability"],
                    b["success"],
                )
                != (
                    native_row["called"],
                    native_row["valid"],
                    native_row["robust"],
                    native_row["margin"],
                    native_row["marker"],
                    (native_row["robust"] and native_row["exact"])
                    if b["required"]
                    else native_row["clean"],
                )
            ):
                raise ValueError("incorrect depth join")
            f = root["family"]
            roots[f].add(root["scenario"])
            labels = ("all", f, "required" if b["required"] else "direct")
            for category in labels:
                for v in (a, b, c):
                    summaries[category + "/" + str(v["depth"])].append(v)
                for u, v in ((a, b), (b, c), (a, c)):
                    name = category + "/" + str(u["depth"]) + str(v["depth"])
                    held = u["call"] and v["call"]
                    pairs[name].update(
                        n=1,
                        gains=int(v["success"] and not u["success"]),
                        losses=int(u["success"] and not v["success"]),
                        switch_call=int(u["call"] != v["call"]),
                        both_call=int(held),
                        support_change_on_call=int(held and u["supported"] != v["supported"]),
                        both_supported=int(u["supported"] and v["supported"]),
                        read_gain=int(
                            u["supported"] and v["supported"] and not u["success"] and v["success"]
                        ),
                        read_loss=int(
                            u["supported"] and v["supported"] and u["success"] and not v["success"]
                        ),
                    )
                    effects[name][f][root["scenario"]].append(int(v["success"]) - int(u["success"]))
    if groups or len(roots) != 9 or any(len(v) != 8 for v in roots.values()):
        raise ValueError("unmatched depth panel")
    estimates = {
        k: standard.clustered(
            {f: [(sum(v), len(v)) for v in g.values()] for f, g in families.items()},
            ["deliberation-depth", k],
        )
        for k, families in effects.items()
        if k.startswith("all/")
    }
    data = {
        k: dict(
            n=len(values),
            calls=sum(r["call"] for r in values),
            valid=sum(r["valid"] for r in values),
            supported=sum(r["supported"] for r in values),
            success=sum(r["success"] for r in values),
            mean_seconds=fmean(r["seconds"] for r in values),
            median_seconds=median(r["seconds"] for r in values),
            probability=fmean(r["probability"] for r in values),
            margin=fmean(r["margin"] for r in values),
        )
        for k, values in summaries.items()
    }
    return dict(measured=data, changes=dict(pairs), paired=estimates)
