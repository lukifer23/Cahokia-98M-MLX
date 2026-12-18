"""Recount the independent research panel using only existing private observations."""

from collections import Counter, defaultdict
from itertools import product
from math import isfinite
from statistics import fmean, median

from cahokia.iii.config import fingerprint
from cahokia.iii.execution import expression
from scripts.iii_program_audit import literals
from cahokia.iii.protocol import DRAWS
from cahokia.iii.schedule import rng
from scripts.deliberation import panel, score, release
from scripts.iii_deliberation_report import require


PARTS = ("raw", "blend", "final")
CONDITIONS = ("autonomous", "marker", "verified")
OPERATIONS = ("sum", "difference")
REVISIONS = ("left", "right", "unrelated")
OFFSETS = ("far_below", "below", "equal", "above", "far_above", "missing")


def describe(values):
    require(values and all(isfinite(v) for v in values), "nonfinite observation")
    return dict(
        n=len(values),
        mean=fmean(values),
        median=median(values),
        minimum=min(values),
        maximum=max(values),
    )


def requests(groups, table):
    """Verify actual mode, population and call provenance before reducing to aggregates."""
    if len(groups) != 192 or len(table) != 7488:
        raise ValueError("incorrect independent research set")
    for i, g in enumerate(groups):
        for e in g:
            records = [
                table[i, e.member, k] for k in (CONDITIONS if e.required else CONDITIONS[:1])
            ]
            r = records[0]
            for q in records:
                s = q["score"]
                if (
                    q["identity"] != e.root
                    or s["required"] != e.required
                    or q["member"] != e.member
                    or s["member"] != e.member
                    or q["condition"] != s["condition"]
                    or q["mode"] != "primary"
                    or q["depth"] != 3
                    or any(s[k] != r["score"][k] for k in ("margin", "marker", "turn"))
                    or (q["program"] is not None) != (s["tape"] is not None)
                    or (s["tape"] is not None and fingerprint(q["program"]) != s["tape"])
                    or (s["exact"] and not s["stopped"])
                ):
                    raise ValueError("inconsistent supplied or autonomous observation")
            if e.required:
                a, b, c = records
                if (
                    c["program"] is not None
                    or c["returned"] is not None
                    or b["program"] is None
                    or a["score"]["called"]
                    and any(
                        a["score"][k] != b["score"][k]
                        for k in ("tape", "computed", "robust", "output", "exact", "stop")
                    )
                ):
                    raise ValueError("inconsistent forced execution")
            yield i, e, records


def whole_root(left, right, mode):
    """Reconstruct all six state decisions by root. Retain frequency tables, never root IDs."""
    strata = [[], []]
    for i in range(32):

        def cell(t, rev, op):
            obs = [
                t[i, f"{rev}.{flip}.{name}.{op}", mode] for name, flip in product((0, 1), repeat=2)
            ]
            return all(
                r["finding"]["category"] in ("reference", "structural")
                and (mode == "marker" or r["score"]["called"] and r["score"]["exact"])
                for r in obs
            )

        delta = sum(
            int(cell(right, rev, op)) - int(cell(left, rev, op))
            for op, rev in product((2, 3), range(3))
        )
        strata[i % 2].append(delta)
    source = rng(panel.SPACE, "paired", mode)
    draws = Counter(str(sum(sum(source.choices(g, k=16)) for g in strata)) for _ in range(DRAWS))
    return dict(changes=[dict(Counter(map(str, g))) for g in strata], draws=dict(draws))


def paired(v, histogram):
    delta = []
    for cells in histogram["changes"]:
        values = expand(cells, 6)
        require(len(values) == 16, "wrong numerical stratum")
        delta.extend(values)
    draws = expand(histogram["draws"], 192)
    require(
        len(delta) == v["n"] == 32
        and v["cells"] == 192
        and len(draws) == v["draws"] == DRAWS == 2000
        and v["interval"] == [draws[50] / 192, draws[1950] / 192]
        and v["delta"] == sum(delta) / 192
        and v["root_gains"] == sum(d > 0 for d in delta)
        and v["root_losses"] == sum(d < 0 for d in delta)
        and v["root_ties"] == delta.count(0)
        and v["after"] - v["before"] == sum(delta) == v["gains"] - v["losses"]
        and v["gains"] + v["losses"] + v["ties"] == 192
        and 0 <= v["gains"] <= min(v["after"], 192 - v["before"])
        and 0 <= v["losses"] <= min(v["before"], 192 - v["after"]),
        "incorrect paired whole-root result",
    )


def expand(freq, bound):
    if not all(
        type(n) is int and 0 < n <= DRAWS and str(int(k)) == k and abs(int(k)) <= bound
        for k, n in freq.items()
    ):
        raise ValueError("invalid histogram")
    return sorted(int(k) for k, n in freq.items() for _ in range(n))


def selection(row, event):
    """Accept reversed addends. Keep exact addresses and program proof separate."""
    ((op, left, right),) = event.program
    trace = row["trace"]
    score_row = row["score"]
    out = Counter(n=1)
    for name in PARTS:
        t = trace[name]
        a, b = (t[k]["choice"] for k in ("left", "right"))
        out[name + "/ordered"] += int((a, b) == (left, right))
        out[name + "/correct"] += int(
            (a, b) == (left, right) or op == 2 and (a, b) == (right, left)
        )
        out[name + "/latest"] += int(3 in (a, b))
        out[name + "/same"] += int(a == b)
    for before, after in zip(PARTS, PARTS[1:]):
        prior, now = out[before + "/correct"], out[after + "/correct"]
        out[after + "/repaired"] += int(now and not prior)
        out[after + "/harmed"] += int(prior and not now)
    first = score_row["writer"][0]
    # A halt still has address logits and a load ignores its right field.
    # Tie each address that actually participates to the executed tape.
    tape = row["program"]
    chosen = first["chosen"]
    a, b = (trace["final"][k]["choice"] for k in ("left", "right"))
    require(
        first["opcode"] == op
        and chosen == (tape[0][0] if tape else 0)
        and (not chosen or tape[0][1] == a)
        and (chosen < 2 or tape[0][2] == b),
        "address trace differs from execution",
    )
    out["first_op/" + str(chosen)] += 1
    out.update(
        binary=int(chosen >= 2),
        opcode_and_addresses=int(chosen == op and out["final/correct"]),
        opcode=int(first["chosen"] == op),
        valid=int(score_row["valid"]),
        supported=int(score.proven(row)),
        exact=int(score.proven(row) and score_row["exact"]),
    )
    return out


def choices(groups, table):
    cells = defaultdict(Counter)
    slots = defaultdict(Counter)
    direct = defaultdict(Counter)
    full = Counter()
    margins = defaultdict(list)
    for i, g in enumerate(groups[:32]):
        for e in g:
            rev, flip, name, operation = e.member.split(".")
            side = REVISIONS[int(rev)]
            a = table[i, e.member, "autonomous"]
            if not e.required:
                old = operation.startswith("original")
                affected = int(operation[-1]) == int(rev)
                tag = ("original" if old else "current") + (
                    "/revised" if affected else "/unchanged"
                )
                s = a["score"]
                for key in ("all", tag, "unfamiliar" if int(name) else "familiar"):
                    direct[key].update(
                        n=1, exact=int(s["exact"]), clean=int(s["clean"]), called=int(s["called"])
                    )
                continue
            op = OPERATIONS[int(operation) - 2]
            q = table[i, e.member, "marker"]
            row = selection(q, e)
            row.update(
                called=int(a["score"]["called"]),
                autonomous=int(score.success(a)),
                verified=int(score.success(table[i, e.member, "verified"])),
            )
            for k in (
                "all",
                op,
                side + "/" + op,
                "reversed" if int(flip) else "original",
                "unfamiliar" if int(name) else "familiar",
                "held_suffix" if i % 2 else "small",
            ):
                cells[k].update(row)
            for part in PARTS:
                t = q["trace"][part]
                x, y = (t[k]["choice"] for k in ("left", "right"))
                slots[op + "/" + part][f"{x}/{y}"] += 1
                for role in ("left", "right"):
                    margins[op + "/" + part + "/" + role].append(t[role]["margin"])
        for rev, op, condition in product(range(3), (2, 3), ("autonomous", "marker")):

            def correct(f, n):
                return score.success(table[i, f"{rev}.{f}.{n}.{op}", condition])

            full[condition + "/familiar"] += int(correct(0, 0) and correct(1, 0))
            full[condition + "/unfamiliar"] += int(correct(0, 1) and correct(1, 1))
            full[condition + "/all"] += int(
                all(correct(f, n) for f, n in product((0, 1), repeat=2))
            )
    return dict(
        marker=dict(cells),
        direct=dict(direct),
        slots=dict(slots),
        paired_displays=full,
        margins={k: describe(v) for k, v in margins.items()},
    )


def boundaries(groups, table):
    counts = defaultdict(Counter)
    observed = defaultdict(list)
    flips = Counter()
    for i, g in enumerate(groups):
        f = g[0].family
        if f not in ("threshold", "elapsed"):
            continue
        elapsed = f == "elapsed"
        by = {e.member: table[i, e.member, "autonomous"] for e in g}
        first = next(e for e in g if e.member == "0.0.2")
        if elapsed:
            seconds = first.clock.elapsed
            band = next(
                label
                for lo, hi, label in (
                    (5, 52, "seconds"),
                    (60, 950, "minutes"),
                    (1800, 8000, "hours"),
                    (30000, 76000, "long"),
                )
                if lo <= seconds <= hi
            )
        else:
            # The family index alternates the sign of the threshold and cycles powers of ten.
            j = i - 96
            band = ("positive" if j % 2 else "negative") + f"/10^{(j // 2) % 4}"
        for hi, mode in product(range(2), repeat=2):
            batch = [by[f"{hi}.{mode}.{k}"] for k in range(6 if elapsed else 5)]
            flags = list(map(score.success, batch))
            labels = [r["score"]["output"] for r in batch]
            tag = (
                "utc"
                if mode and elapsed
                else "no_utc"
                if elapsed
                else "reversed"
                if mode
                else "original"
            )
            row = Counter(
                n=1,
                complete=int(all(flags)),
                present=int(all(flags[:5])),
                crossed=int(all(flags[1:3])),
                changed=int(labels[1] != labels[2]),
                constant=int(len(set(labels[:5])) == 1),
                incorrect_calls=sum(r["score"]["called"] for r in batch),
            )
            row.update({part: int(v) for part, v in zip(OFFSETS, flags)})
            if elapsed:
                signed = [(1 if hi else -1) * r["trace"]["yes_minus_no"] for r in batch]
                row.update(
                    correct_direction=int(signed[1] < signed[2]),
                    margin_crossed=int(signed[1] < 0 < signed[2]),
                    tie_before=int(signed[1] == 0),
                    tie_equal=int(signed[2] == 0),
                    solved_tie_before=int(all(flags) and signed[1] == 0),
                    solved_tie_equal=int(all(flags) and signed[2] == 0),
                    solved_strict=int(all(flags) and signed[1] < 0 < signed[2]),
                    distinct=int(len(set(signed[1:4])) == 3),
                    positive_missing=int(batch[5]["trace"]["missing_margin"] > 0),
                )
                for k, v in zip(OFFSETS, signed, strict=True):
                    observed[k].append(v)
                observed["boundary_delta"].append(signed[2] - signed[1])
                observed["missing_advantage"].append(batch[5]["trace"]["missing_margin"])
                if mode == 0:
                    flips["utc_pairs"] += len(batch)
                    flips["utc_switches"] += sum(
                        r["score"]["output"] != by[f"{hi}.1.{j}"]["score"]["output"]
                        for j, r in enumerate(batch)
                    )
            for key in ("all", tag, band, "higher" if hi else "lower"):
                counts[f + "/" + key].update(row)
        for mode, k in product(range(2), range(6 if elapsed else 5)):
            u, v = (by[f"{h}.{mode}.{k}"] for h in (0, 1))
            if k == 5:
                continue
            flips[f + "/direction_pairs"] += 1
            flips[f + "/changed"] += int(u["score"]["output"] != v["score"]["output"])
            flips[f + "/solved"] += int(score.success(u) and score.success(v))
    return dict(
        groups=dict(counts),
        flips=flips,
        oriented_margin={k: describe(v) for k, v in observed.items()},
    )


def reductions(e, marker):
    """Field alignment is a reference-order diagnostic. Proof accepts valid alternatives."""
    actual = marker["program"]
    expected = e.program
    sources = []
    addressed = set()
    for j, (op, a, b) in enumerate(actual):
        for operand in (a,) if op == 1 else (a, b):
            if operand < 32:
                addressed.add(operand)
            elif 32 <= operand < 32 + j:
                sources.append(operand)
    exact = all(tuple(v) == w for v, w in zip(actual, expected)) and len(actual) == len(expected)
    support = score.proven(marker)
    # Follow the final value through registers. Mentioning a literal in a dead write
    # cannot supply that value. This describes dependency, not program equivalence.
    target = {x for _, a, b in expected for x in (a, b) if x < 32}
    require(target == set(range(len(target))), "incomplete chain reference")
    used = set(literals(expression(actual, len(target))[0])) if actual else set()
    require(used <= addressed <= target, "chain refers outside the input list")
    require(exact == (marker["finding"]["category"] == "reference"), "reference mismatch")
    return dict(
        n=1,
        **{f"writes/{len(actual)}": 1},
        reference=int(exact),
        first_opcode=int(bool(actual) and actual[0][0] == expected[0][0]),
        last_opcode=int(bool(actual) and actual[-1][0] == expected[-1][0]),
        proven=int(support),
        alternative=int(not exact and support),
        disproved=int(marker["finding"]["category"] == "inequivalent"),
        shorter=int(len(actual) < len(expected)),
        longer=int(len(actual) > len(expected)),
        any_dependency=int(bool(sources)),
        reused=int(len(sources) > len(set(sources))),
        correct_length=int(len(actual) == len(expected)),
        all_literals_mentioned=int(addressed == target),
        all_reach_last=int(used == target),
        mentioned_but_lost=int(addressed == target and used != target),
        at_most_one_literal=int(len(used) <= 1),
        probed_disproved=int(
            marker["score"]["equivalent"] == "probed"
            and marker["finding"]["category"] == "inequivalent"
        ),
        wrong_value=int(marker["score"]["valid"] and not marker["score"]["computed"]),
    )


def confusions(groups, table, tokenizer):
    """Attribute direct misses to observed alternatives. Keep every decoded string private."""
    from cahokia.iii.batch import operands

    cells = defaultdict(Counter)
    for i, group in enumerate(groups):
        defs = {e.member: e for e in group}
        for e in group:
            if e.required or e.family not in ("state", "threshold", "elapsed"):
                continue
            r = table[i, e.member, "autonomous"]
            s = r["score"]
            value = tokenizer.decode(r["tokens"], skip_special_tokens=False)
            require(
                s["exact"] == (s["stopped"] and value == e.answer), "different decoded response"
            )
            names = [e.family]
            if e.family == "state":
                rev, flip, name, query = e.member.split(".")
                original = query.startswith("original")
                revised = int(query[-1]) == int(rev)
                label = "original" if original else "current"
                names.append("state/" + label + ("/revised" if revised else "/unchanged"))
                xs = tuple(map(str, operands(e)))
                require(len(xs) == len(set(xs)) == 4 and e.answer in xs, "ambiguous state")
                alternate = ("current" if original else "original") + query[-1]
                other = defs[".".join((rev, flip, name, alternate))].answer
                require((other != e.answer) == revised, "different queried revision")
                if value == other and revised:
                    miss = "wrong_version"
                elif value == xs[-1]:
                    miss = "latest_unrelated"
                else:
                    miss = "other_record" if value in xs else "elsewhere"
            elif e.family == "threshold":
                direction, order, pos = map(int, e.member.split("."))
                names.append("threshold/" + OFFSETS[pos])
                other = defs[f"{1 - direction}.{order}.{pos}"].answer
                require(other != e.answer, "indistinguishable branches")
                xs = tuple(map(str, operands(e)))
                require(
                    len(xs) == 4
                    and {e.answer, other} == set(xs[:2])
                    and not set(xs[:2]).intersection(xs[2:]),
                    "ambiguous flag or threshold",
                )
                if value == other:
                    miss = "opposite"
                elif value in xs[2:]:
                    miss = (
                        "both_inputs"
                        if xs[2] == xs[3]
                        else "flag"
                        if value == xs[2]
                        else "threshold"
                    )
                else:
                    miss = "elsewhere"
            elif e.member.startswith("ignore."):
                names.append("elapsed/irrelevant")
                miss = "elsewhere"
            else:
                names.append("elapsed/" + OFFSETS[int(e.member.split(".")[-1])])
                if value == "unknown":
                    miss = "spurious_missing"
                elif value in ("yes", "no"):
                    miss = "missed_absence" if e.answer == "unknown" else "opposite"
                else:
                    miss = "elsewhere"
            category = (
                "call"
                if s["called"]
                else "bad_stop"
                if not s["stopped"]
                else "clean"
                if s["clean"]
                else miss
            )
            for k in names:
                cells[k][category] += 1
    return dict(cells)


def check_confusions(cells, summary, arm):
    expected = set()
    for family in ("state", "threshold", "elapsed"):
        members = Counter()
        for k, v in cells.items():
            if not k.startswith(family + "/"):
                continue
            size = 128
            if family == "state":
                size = 256 if k.endswith("/revised") else 512
            if k == "elapsed/irrelevant":
                size = 192
            require(
                sum(v.values()) == size and all(type(n) is int and n > 0 for n in v.values()),
                "incomplete direct contrast",
            )
            if family == "state":
                require(
                    v.get("clean", 0) == arm["state"]["direct"][k.removeprefix("state/")]["clean"],
                    "inconsistent direct count",
                )
            members.update(v)
            expected.add(k)
        expected.add(family)
        total = summary["cells"][family + "/direct"]
        require(
            Counter(cells[family]) == members
            and sum(members.values()) == total["n"]
            and members["clean"] == total["strict"]
            and members["call"] == total["called"],
            "inconsistent error totals",
        )
    require(len(expected) == 19 and set(cells) == expected, "incomplete error breakdown")


def analyze(groups, table, tokenizer):
    flow = defaultdict(Counter)
    chain = defaultdict(Counter)
    numbers = defaultdict(Counter)
    evidence = defaultdict(Counter)
    routing = defaultdict(list)
    latency = defaultdict(list)
    for i, e, records in requests(groups, table):
        a = records[0]
        s = a["score"]
        f = e.family
        for k in ("all", f):
            latency[k].append(s["seconds"])
        if f == "routing":
            act, cue = e.member.split(".")
            k = "/".join(
                (
                    "binary" if i < 64 else "reduction",
                    "direct" if act == "0" else "required",
                    "cue" if cue == "1" else "neutral",
                )
            )
            routing[k].append(a)
        if not e.required:
            continue
        _, m, v = records
        # The historical marker metric is program-only. Keep exact reading separate.
        for name in ("all", f):
            for row in (a, m):
                code = row["finding"]["category"]
                entry = evidence[name + "/" + row["condition"]]
                old = score.success(row, native=True)
                strict = score.success(row)
                entry.update(
                    n=1,
                    registered=int(old),
                    strict=int(strict),
                    both=int(old and strict),
                    removed=int(old and not strict),
                    added=int(strict and not old),
                    exact_with_proof=int(score.proven(row) and row["score"]["exact"]),
                )
                entry["all/" + code] += 1
                if old:
                    entry["historical/" + code] += 1
                    if row["score"]["equivalent"] == "probed":
                        entry["probed/" + code] += 1
        if not s["called"]:
            stage = "no_call"
        elif not s["valid"]:
            stage = "invalid_or_overflow"
        elif not s["computed"]:
            stage = "wrong_return"
        elif not score.proven(a):
            stage = "unproved_value"
        elif not s["exact"]:
            stage = "incorrect_readout"
        else:
            stage = "success"
        if f == "chain":
            size, op = e.member.split(".")
            counts = reductions(e, m)
            for name in ("all", "size/" + size, "op/" + op, f"{size}/{op}"):
                chain[name].update(counts)
                chain[name].update(
                    autonomous=int(score.success(a)),
                    called=int(s["called"]),
                    verified=int(score.success(v)),
                )
        for name in ("all", f):
            data = flow[name]
            data[stage] += 1
            data.update(
                n=1,
                marker=int(score.proven(m)),
                verified=int(score.success(v)),
                declined_but_proven_with_marker=int(not s["called"] and score.proven(m)),
                declined_but_solved_with_marker=int(
                    not s["called"] and score.proven(m) and m["score"]["exact"]
                ),
                verified_rescue=int(stage != "success" and score.success(v)),
                nominal_disproved=int(
                    score.success(a, native=True) and a["finding"]["category"] == "inequivalent"
                ),
                read_wrong_return=int(s["called"] and not s["computed"] and a["read"]),
                accidental=int(s["equivalent"] == "accidental" and s["exact"]),
            )
        n = v["score"]["numeric"]
        require(n and len(n["places"]) == n["width"], "missing numerical diagnostics")
        for key in ("all", n["polarity"], "width/" + str(n["width"])):
            z = numbers[key]
            z.update(
                n=1,
                exact=int(v["score"]["exact"]),
                correct_sign=int(n["sign"]),
                magnitude=int(n["magnitude"]),
                width=int(n["length"]),
                stopped=int(v["score"]["stopped"]),
                magnitude_without_stop=int(
                    n["sign"] and n["magnitude"] and not v["score"]["stopped"]
                ),
            )
            for pos, ok in enumerate(n["places"]):
                z["place/" + str(pos)] += int(ok)
                z["digits/" + str(pos)] += 1
    route = {
        k: dict(
            n=len(g),
            called=sum(r["score"]["called"] for r in g),
            success=sum(score.success(r) for r in g),
            probability=fmean(r["score"]["marker"] for r in g),
            margin=fmean(r["score"]["margin"] for r in g),
        )
        for k, g in routing.items()
    }
    # Join each toggle within its own scenario, retaining wrong-to-wrong changes.
    toggles = {}
    for key in ("binary/direct", "binary/required", "reduction/direct", "reduction/required"):
        rows = Counter()
        for a, b in zip(routing[key + "/neutral"], routing[key + "/cue"], strict=True):
            require(
                a["root"] == b["root"] and a["identity"] == b["identity"], "unpaired word toggle"
            )
            x, y = a["score"], b["score"]
            stay = x["called"] == y["called"]
            flip = x["output"] != y["output"]
            u, v = score.success(a), score.success(b)
            rows.update(
                n=1,
                new_calls=int(y["called"] and not x["called"]),
                lost_calls=int(x["called"] and not y["called"]),
                gains=int(v and not u),
                losses=int(u and not v),
                changed_reply=int(flip),
                fixed_route_changed_reply=int(stay and flip),
                fixed_route_changed_program=int(stay and x["tape"] != y["tape"]),
            )
        toggles[key] = dict(rows)
    return dict(
        toggles=toggles,
        audit=dict(evidence),
        state=choices(groups, table),
        confusions=confusions(groups, table, tokenizer),
        boundary=boundaries(groups, table),
        routing=route,
        chain=dict(chain),
        flow=dict(flow),
        verified=dict(numbers),
        seconds={k: describe(v) for k, v in latency.items()},
    )


def timing_effect(data, phases, i, member, old, new):
    """Join marker address changes to actual autonomous success on the very same example."""

    def observation(mode, stats):
        arm = phases[mode]
        a, b = (arm[i, member, condition] for condition in ("autonomous", "marker"))
        if a["score"]["called"]:
            require(
                a["program"] == b["program"]
                and a["score"]["output"] == b["score"]["output"]
                and score.success(a) == bool(stats["exact"]),
                "autonomous call differs from supplied marker",
            )
        return a["score"]["called"], score.success(a)

    called, x = observation("early", old)
    later, y = observation("primary", new)
    require(called == later, "different dispatch at fixed depth")
    a, b = old["final/correct"], new["final/correct"]
    category = ("kept" if a else "repaired") if b else ("lost" if a else "missed")
    data[category].update(
        n=1,
        called=int(called),
        before=int(x),
        after=int(y),
        gains=int(y and not x),
        losses=int(x and not y),
        opcode_gain=int(new["opcode"] and not old["opcode"]),
        opcode_loss=int(old["opcode"] and not new["opcode"]),
        program_gain=int(new["supported"] and not old["supported"]),
        program_loss=int(old["supported"] and not new["supported"]),
    )


def check_timing(changes):
    effects = changes["address_effects"]
    a = changes["pairs"]["state/autonomous"]
    b = changes["pairs"]["state/marker"]
    require(set(effects) == {"kept", "repaired", "lost", "missed"}, "missing address contrast")
    for v in effects.values():
        require(
            all(type(n) is int and 0 <= n <= v["n"] for n in v.values())
            and max(v["before"], v["after"]) <= v["called"]
            and v["before"] + v["gains"] == v["after"] + v["losses"] <= v["called"]
            and v["program_gain"] + v["program_loss"] <= v["n"]
            and v["opcode_gain"] + v["opcode_loss"] <= v["n"],
            "impossible timing effect",
        )
    total = Counter()
    for row in effects.values():
        total.update(row)
    require(
        total["n"] == a["n"] == b["n"] == 768
        and total["before"] == a["before"]
        and total["after"] == a["after"]
        and total["gains"] == a["gained"]
        and total["losses"] == a["lost"]
        and total["program_gain"] == b["gained"]
        and total["program_loss"] == b["lost"]
        and total["opcode_gain"] == b["opcode/gains"]
        and total["opcode_loss"] == b["opcode/losses"]
        and effects["repaired"]["n"] == b["final/correct/gains"]
        and effects["lost"]["n"] == b["final/correct/losses"]
        and effects["kept"]["n"] + effects["repaired"]["n"] == b["final/correct/after"],
        "different linked address and answer effects",
    )


def frozen(groups, new):
    phase = {k: score.index(v) for k, v in new.items()}
    if (
        set(phase) != {"early", "primary", "short"}
        or len(phase["early"]) != 4224
        or len(phase["short"]) != 2816
    ):
        raise ValueError("missing frozen writer comparisons")
    results = {}
    address_changes = {key: Counter() for key in ("kept", "repaired", "lost", "missed")}
    for key, before, after in (
        ("same_depth", "early", "primary"),
        ("extra_before", "short", "primary"),
        ("extra_after", "short", "early"),
    ):
        data = defaultdict(Counter)
        delays = defaultdict(list)
        for (i, member, mode), r in phase[before].items():
            q = phase[after][i, member, mode]
            event = next(e for e in groups[i] if e.member == member)
            s, t = r["score"], q["score"]
            delta = t["seconds"] - s["seconds"]
            for section in ("all", event.family):
                k = section + "/" + mode
                bucket = data[k]
                base, changed = score.success(r), score.success(q)
                bucket.update(
                    n=1,
                    before=int(base),
                    after=int(changed),
                    gained=int(changed and not base),
                    lost=int(base and not changed),
                    validity_increase=int(t["valid"] and not s["valid"]),
                    validity_loss=int(s["valid"] and not t["valid"]),
                    changed_output=int(s["output"] != t["output"]),
                    changed_tape=int(s["tape"] != t["tape"]),
                    route_changes=int(s["called"] != t["called"]),
                )
                delays[k].append(delta)
                if mode == "marker":
                    # A verified intervention directly supplies features and has no recorded
                    # autonomous Execution object. Compare its exact grade separately.
                    same = (
                        r["returned"] is not None
                        and r["returned"] == q["returned"]
                        and s["valid"]
                        and t["valid"]
                    )
                    bucket.update(
                        valid_same_features=int(same),
                        read_before=int(same and r["read"]),
                        read_after=int(same and q["read"]),
                        rescued_read=int(same and not r["read"] and q["read"]),
                        lost_read=int(same and r["read"] and not q["read"]),
                        both_supported=int(base and changed),
                        equivalent_change=int(base and changed and s["tape"] != t["tape"]),
                    )
                    if event.family == "state":
                        old, current = selection(r, event), selection(q, event)
                        if key == "same_depth" and section == "state":
                            timing_effect(address_changes, phase, i, member, old, current)
                        for part in (*[n + "/correct" for n in PARTS], "opcode", "exact"):
                            bucket[part + "/before"] += old[part]
                            bucket[part + "/after"] += current[part]
                            bucket[part + "/gains"] += int(not old[part] and current[part])
                            bucket[part + "/losses"] += int(old[part] and not current[part])
        results[key] = dict(
            pairs=dict(data), seconds_after_minus_before={k: describe(v) for k, v in delays.items()}
        )
    results["same_depth"]["address_effects"] = address_changes
    dynamics = defaultdict(list)
    for mode, table in phase.items():
        for (i, member, kind), row in table.items():
            if kind not in ("marker", "verified"):
                continue
            trace = row["trace"]
            p = mode + "/" + kind
            for j, values in enumerate(trace["passes"], 1):
                dynamics[p + f"/{j}/hidden"].append(values["hidden"])
                if values["message"] is not None:
                    dynamics[p + f"/{j}/message"].append(values["message"])
            if "bridge" in trace:
                dynamics[p + "/bridge"].append(trace["bridge"])
    return dict(results, signals={k: describe(v) for k, v in dynamics.items()})


def matched(groups, left, right):
    """Descriptive paired changes. These introduce no new tests or decision thresholds."""
    rows = defaultdict(Counter)

    def observation(key, a, b):
        rows[key].update(
            n=1,
            before=int(a),
            after=int(b),
            gains=int(b and not a),
            losses=int(a and not b),
            ties=int(a == b),
        )

    for i, g in enumerate(groups):
        family = g[0].family
        for e in g:
            for mode in CONDITIONS if e.required else CONDITIONS[:1]:
                k = (i, e.member, mode)
                a, b = left[k], right[k]
                if (a["identity"], a["member"], a["condition"]) != (
                    b["identity"],
                    b["member"],
                    b["condition"],
                ):
                    raise ValueError("unmatched task")
                if mode == "autonomous":
                    suffix = "required" if e.required else "direct"
                else:
                    suffix = mode
                observation(family + "/" + suffix, score.success(a), score.success(b))
        # Challenge denominators are whole scenarios or entire within-scenario contrasts.
        if family in ("threshold", "elapsed"):
            for side, context in product(range(2), repeat=2):
                names = [f"{side}.{context}.{k}" for k in range(6 if family == "elapsed" else 5)]
                observation(
                    family + "/groups",
                    *(
                        all(score.success(t[i, m, "autonomous"]) for m in names)
                        for t in (left, right)
                    ),
                )
            if family == "elapsed":
                observation(
                    "invariance",
                    *(
                        all(score.success(t[i, f"ignore.{k}", "autonomous"]) for k in range(6))
                        for t in (left, right)
                    ),
                )
        elif family == "chain":
            for length in (3, 4, 6, 8):
                observation(
                    "chain/" + str(length),
                    *(
                        all(
                            score.success(t[i, f"{length}.{op}", "autonomous"])
                            for op in (2, 6, 7, "adjust")
                        )
                        for t in (left, right)
                    ),
                )
        observation(
            family + "/whole",
            *(all(score.success(t[i, e.member, "autonomous"]) for e in g) for t in (left, right)),
        )
    return dict(rows)


def check_matched(rows, summaries):
    expected = {}
    for f, (n, m, p) in panel.COUNTS.items():
        expected[f + "/whole"] = n
        for k, count in (("required", p), ("direct", m - p), ("marker", p), ("verified", p)):
            if count:
                expected[f + "/" + k] = n * count
    expected.update(
        {
            "threshold/groups": 128,
            "elapsed/groups": 128,
            "invariance": 32,
            **{f"chain/{n}": 32 for n in (3, 4, 6, 8)},
        }
    )
    require(set(rows) == set(expected), "missing matched contrasts")
    for k, n in expected.items():
        v = rows[k]
        for arm, side in (("control", "before"), ("candidate", "after")):
            q = summaries[arm]
            total = q["cells"][k]["strict"] if k in q["cells"] else q["challenges"]["counts"][k]
            require(total == v[side], "paired margin changed")
        require(
            all(type(a) is int and 0 <= a <= n for a in v.values())
            and v["n"] == n == v["gains"] + v["losses"] + v["ties"]
            and v["after"] - v["before"] == v["gains"] - v["losses"]
            and v["gains"] <= min(v["after"], n - v["before"])
            and v["losses"] <= min(v["before"], n - v["after"]),
            "invalid paired changes",
        )


def collect(x, expected):
    from cahokia.iii.artifacts import root
    from cahokia.iii.corpus import Corpus

    run = x.parent.run
    tokenizer = Corpus(root("data", run["data_name"]), run["data"]).tokenizer
    groups = panel.unpack(x.prepared["research"])
    records = []
    observed = {}
    for job in ("research-control", "research-candidate"):
        data = release.evidence(x.history.done[job])["data"]
        require(data["research"] == x.prepared["summary"]["research"], "different research inputs")
        observed[job.removeprefix("research-")] = data["observed"]
        records.append(data["responses"])
    if score.compare(groups, *records) != expected:
        raise ValueError("research result does not replay")
    left, right = (score.index(r["primary"]) for r in records)
    result = dict(
        registered=expected,
        observed=observed,
        matched=matched(groups, left, right),
        histograms={k: whole_root(left, right, k) for k in ("autonomous", "marker")},
        control=analyze(groups, left, tokenizer),
        candidate=analyze(groups, right, tokenizer),
        sensitivity=frozen(groups, records[1]),
    )
    verify(result)
    return result


def verify(result):
    r = result["registered"]
    check_matched(result["matched"], r["summary"])
    require(r["trained_timing_isolated"] is False, "second trained arm not available")
    for mode in ("autonomous", "marker"):
        stat = r["paired"][mode]
        paired(stat, result["histograms"][mode])
        for arm, key in (("control", "before"), ("candidate", "after")):
            v = r["summary"][arm][mode]
            by = v["by_revision"]
            require(
                stat[key]
                == v["solved"]
                == sum(by.values())
                == result[arm]["state"]["paired_displays"][mode + "/all"]
                and v["n"] == 192
                and len(by) == 6
                and all(0 <= n <= 32 for n in by.values())
                and 0 <= v["whole"] * 6 <= v["solved"],
                "inconsistent revision or naming cells",
            )
    for arm in ("control", "candidate"):
        a = result[arm]
        s = r["summary"][arm]
        c = s["challenges"]
        check_confusions(a["confusions"], s, a)
        require(
            s["median_seconds"] == a["seconds"]["all"]["median"] > 0
            and a["seconds"]["all"]["n"] == 4672
            and a["state"]["direct"]["all"]["n"] == 1536
            and len(a["routing"]) == 8
            and all(v["n"] == 32 for v in a["routing"].values())
            and sum(v["called"] for k, v in a["routing"].items() if "/direct/" in k)
            == c["counts"]["false_calls"],
            "unmatched presentation counts",
        )
        for f, (n, m, p) in {"all": (1, 4672, 1408), **panel.COUNTS}.items():
            for kind in ("verified", "marker", "required", "direct"):
                den = n * (m - p if kind == "direct" else p)
                if den:
                    v = s["cells"][f + "/" + kind]
                    require(
                        den == v["n"]
                        and all(
                            0 <= v[key] <= den
                            for key in (
                                "called",
                                "computed",
                                "strict",
                                "historical",
                                "exact",
                                "stopped",
                                "valid",
                            )
                        )
                        and v["exact"] <= v["stopped"],
                        "invalid scoring cells",
                    )
            if p:
                for mode, kind in (("autonomous", "required"), ("marker", "marker")):
                    cell = a["audit"][f + "/" + mode]
                    score_cell = s["cells"][f + "/" + kind]
                    for category in (
                        "reference",
                        "structural",
                        "counterfactual",
                        "inequivalent",
                        "declined",
                        "unresolved",
                    ):
                        require(
                            cell.get("all/" + category, 0) == score_cell.get(category, 0)
                            and cell.get("probed/" + category, 0)
                            <= cell.get("historical/" + category, 0)
                            <= cell.get("all/" + category, 0),
                            "program evidence classification changed",
                        )
                    proofs = cell.get("all/reference", 0) + cell.get("all/structural", 0)
                    require(
                        cell["n"]
                        == n * p
                        == sum(v for k, v in cell.items() if k.startswith("all/"))
                        and cell["registered"]
                        == score_cell["historical"]
                        == cell["both"] + cell["removed"]
                        and cell["registered"]
                        == sum(v for k, v in cell.items() if k.startswith("historical/"))
                        and cell["strict"] == score_cell["strict"] == cell["both"] + cell["added"]
                        and cell["strict"]
                        == (cell["exact_with_proof"] if kind == "required" else proofs)
                        and 0 <= cell["exact_with_proof"] <= proofs <= n * p
                        and cell.get("historical/inequivalent", 0) <= cell["removed"],
                        "incorrect proof or credit counts",
                    )
                flow = a["flow"][f]
                require(
                    flow["n"]
                    == n * p
                    == sum(
                        flow.get(t, 0)
                        for t in (
                            "no_call",
                            "invalid_or_overflow",
                            "wrong_return",
                            "unproved_value",
                            "incorrect_readout",
                            "success",
                        )
                    )
                    and flow.get("success", 0) == s["cells"][f + "/required"]["strict"]
                    and flow["marker"] == s["cells"][f + "/marker"]["strict"]
                    and flow["verified"] == s["cells"][f + "/verified"]["exact"],
                    "incomplete supported pathway",
                )
        require(
            a["chain"]["all"]["n"] == 512
            and all(a["chain"][f"size/{n}"]["n"] == 128 for n in (3, 4, 6, 8))
            and a["verified"]["all"]["n"] == 1408
            and a["verified"]["all"]["exact"] == s["cells"]["all/verified"]["exact"],
            "lost returned number",
        )
        for key, effect in a["toggles"].items():
            ref = c["routing"][key]
            x, y = (a["routing"][key + "/" + kind] for kind in ("neutral", "cue"))
            require(
                all(type(n) is int and 0 <= n <= 32 for n in effect.values())
                and effect["n"] == 32
                and effect["gains"] + x["success"] == y["success"] + effect["losses"] <= 32
                and effect["new_calls"] == ref["new_calls"]
                and effect["lost_calls"] == ref["lost_calls"]
                and x["called"] == ref["neutral"]
                and y["called"] == ref["cue"]
                and effect["fixed_route_changed_reply"] <= effect["changed_reply"]
                and effect["fixed_route_changed_program"] <= min(x["called"], y["called"])
                and max(effect["fixed_route_changed_reply"], effect["fixed_route_changed_program"])
                + effect["new_calls"]
                + effect["lost_calls"]
                <= 32,
                "inconsistent paired lexical changes",
            )
        require(len(a["toggles"]) == len(c["routing"]) == 4, "missing word contrast")
        chain = a["chain"]
        for length in (3, 4, 6, 8):
            total = Counter()
            for op, title in (
                ("2", "sum"),
                ("6", "minimum"),
                ("7", "maximum"),
                ("adjust", "adjusted"),
            ):
                sub = chain[f"{length}/{op}"]
                require(
                    sub["n"] == 32 and sub["autonomous"] == c["counts"][f"chain/{length}/{title}"],
                    "wrong reduction size or operation",
                )
                total.update(sub)
            require(dict(total) == chain[f"size/{length}"], "chain component totals changed")
        for key, v in chain.items():
            require(
                v["n"] == (512 if key == "all" else 32 if key[0].isdigit() else 128)
                and sum(v.get(f"writes/{j}", 0) for j in range(9)) == v["n"]
                and v["shorter"] + v["longer"] + v["correct_length"] == v["n"]
                and v["reference"]
                <= min(v["first_opcode"], v["last_opcode"])
                <= max(v["first_opcode"], v["last_opcode"])
                <= v["n"]
                and v["reference"] + v["alternative"] == v["proven"]
                and v["proven"] <= v["all_reach_last"] <= v["all_literals_mentioned"] <= v["n"]
                and v["all_literals_mentioned"] - v["all_reach_last"] == v["mentioned_but_lost"]
                and v["probed_disproved"] <= v["disproved"] <= v["n"] - v["proven"],
                "inconsistent register dependency counts",
            )
        m = a["state"]["marker"]["all"]
        require(
            m["n"] == 768
            and all(
                sum(g.get(f"first_op/{i}", 0) for i in range(8)) == g["n"]
                for g in a["state"]["marker"].values()
            )
            and m["supported"] == s["cells"]["state/marker"]["strict"]
            and m["autonomous"] == s["cells"]["state/required"]["strict"]
            and all(sum(v.values()) == 384 for v in a["state"]["slots"].values())
            and all(
                m[right + "/correct"] - m[left + "/correct"]
                == m[right + "/repaired"] - m[right + "/harmed"]
                for left, right in zip(PARTS, PARTS[1:])
            ),
            "unmatched operand corrections",
        )
        for f in ("elapsed", "threshold"):
            z = a["boundary"]["groups"][f + "/all"]
            require(
                z["n"] == 128
                and 0 <= z["complete"] <= z["present"] <= z["crossed"] <= z["changed"] <= 128
                and all(
                    z[key] == c["counts"][f + "/" + k]
                    for key, k in (
                        ("complete", "groups"),
                        ("present", "present"),
                        ("crossed", "boundary"),
                    )
                )
                and a["boundary"]["flips"][f + "/direction_pairs"] == 320,
                "threshold direction mismatch",
            )
        t = a["boundary"]["groups"]["elapsed/all"]
        require(
            0 <= t["solved_strict"] <= min(t["complete"], t["margin_crossed"])
            and 0 <= t["solved_tie_before"] <= min(t["complete"], t["tie_before"])
            and 0 <= t["solved_tie_equal"] <= min(t["complete"], t["tie_equal"])
            and t["margin_crossed"] == c["timing"]["crossed"]
            and t["distinct"] == c["timing"]["distinct_around"]
            and t["correct_direction"] == c["timing"]["right_direction"]
            and t["positive_missing"] == c["timing"]["missing_highest"]
            and t["missing"] == c["counts"]["missing"]
            and a["boundary"]["flips"]["utc_pairs"] == 384,
            "changed clock observations",
        )
    for key in ("same_depth", "extra_before", "extra_after"):
        changes = result["sensitivity"][key]["pairs"]
        for condition, v in r["frozen"][key].items():
            z = changes["all/" + condition]
            require(
                v["n"] == 1408
                and all(
                    z[s] == v[s] for s in ("n", "before", "after", "gained", "lost", "changed_tape")
                )
                and z["after"] - z["before"] == z["gained"] - z["lost"],
                "different frozen observations",
            )
        if key == "same_depth":
            require(not changes["all/autonomous"]["route_changes"], "different pre-call decisions")
        if key == "extra_after":
            require(
                not changes["all/marker"]["changed_tape"], "downstream processing changed program"
            )
    check_timing(result["sensitivity"]["same_depth"])
    b, a = r["summary"]["control"], r["summary"]["candidate"]
    auto = r["paired"]["autonomous"]
    by = a["autonomous"]["by_revision"]
    gates = dict(
        gain=auto["delta"] >= 0.1,
        interval=auto["interval"][0] > 0,
        cells=auto["after"] >= 96,
        marker=r["paired"]["marker"]["interval"][0] > 0,
        irrelevant_sum=by["irrelevant/sum"] >= 16,
        irrelevant_difference=by["irrelevant/difference"] >= 16,
        reader=(b["cells"]["all/verified"]["exact"] - a["cells"]["all/verified"]["exact"]) / 1408
        <= 0.01,
        latency=a["median_seconds"] <= 1.1 * b["median_seconds"],
    )
    d = a["challenges"]["counts"]
    diagnostic = dict(
        routing=d["routing/whole"] >= 48 and d["false_calls"] == 0,
        numeric=d["threshold/groups"] >= 64,
        time=d["elapsed/groups"] >= 64,
        invariant=d["invariance"] >= 30,
        reductions=all(d[f"chain/{n}"] >= 16 for n in (3, 4, 6, 8)),
    )
    require(
        gates == r["checks"]
        and diagnostic == r["challenges"]
        and r["passed"] == all(gates.values()),
        "independent advancement rule changed",
    )
