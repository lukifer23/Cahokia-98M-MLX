"""Join archived native observations to their authenticated development and transfer scenarios."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import fmean, median

from cahokia.iii.events import scenario
from cahokia.iii.protocol import Review, arrange
from scripts.confluence_next.recipe import config
from scripts.confluence_analysis import standard
from scripts import iii_extension_analysis as extension

from scripts.iii_binding_coverage import KEYWORD, NAME as COVERAGE
from scripts.retention.development import publication

ORDERS = ("below", "at least")
PANELS = ("development", "transfer")


def joined(record, split):
    """Find the admitted retry, including the exact request order. Do not create new requests."""
    if split not in PANELS or record["protocol"] != Review(split=split).identity:
        raise ValueError("wrong native panel")
    cfg = config()
    spec = Review(split=split)
    seen = set()
    for root in record["roots"]:
        family, i = root["family"], root["index"]
        if (family, i) in seen:
            raise ValueError("duplicate root")
        seen.add((family, i))
        for attempt in range(128):
            events = scenario(cfg.seed, split, family, i, retry=attempt)
            plan = arrange(cfg, spec, family, i, events)
            if plan.identity == root["scenario"]:
                break
        else:
            raise ValueError("failed to recover admitted request")
        result = {}
        for (j, mode, _), r in zip(plan.requests, root["rows"], strict=True):
            e = events[j]
            if (e.member, mode, e.required) != (r["member"], r["condition"], r["required"]) or (
                e.member,
                mode,
            ) in result:
                raise ValueError("different presentation")
            result[e.member, mode] = r
        yield root, events, result
    if len(seen) != 768:
        raise ValueError("incomplete panel")


def preferences(group):
    """Use the original full-vocabulary marker logit gap, including ties."""
    out = {}
    for k, values in group.items():
        if any(
            not isfinite(r["margin"])
            or not 0 <= r["marker"] <= 1
            or (r["margin"] > 0 and not r["called"])
            or (r["margin"] < 0 and r["called"])
            for _, r in values
        ):
            raise ValueError("inconsistent first token")
        out[k] = dict(
            n=len(values),
            calls=sum(r["called"] for _, r in values),
            roots=len({i for i, _ in values}),
            call_roots=len({i for i, r in values if r["called"]}),
            probability=fmean(r["marker"] for _, r in values),
            margin=fmean(r["margin"] for _, r in values),
            median_margin=median(r["margin"] for _, r in values),
            tied=sum(r["margin"] == 0 for _, r in values),
        )
    return out


def direct(cells, family, r):
    correct, call = r["exact"], r["called"]
    for k in ("all", family):
        cells[k].update(
            n=1,
            clean=int(correct and not call),
            called_exact=int(correct and call),
            wrong_called=int(not correct and call),
            wrong_direct=int(not correct and not call),
            unterminated=int(not r["stopped"]),
        )


def computation(flow, stages, writer, family, event, r, marked, returned):
    # Keep correct output following the wrong arithmetic separate from supported success.
    label = extension.failure(r)
    marker_ok = marked["robust"] and marked["exact"]
    if r["called"] and any(
        r[k] != marked[k] for k in ("output", "tape", "valid", "writer", "exact", "robust")
    ):
        raise ValueError("a freely emitted call differs under the identical supplied marker")
    if not (r["margin"] == marked["margin"] == returned["margin"]):
        raise ValueError("different prompt at dispatch")
    for k in ("all", family):
        stages[k][label] += 1
        flow[k].update(
            n=1,
            correct_unassisted=int(not r["called"] and r["exact"]),
            unsupported_exact=int(r["called"] and not r["robust"] and r["exact"]),
            supported=int(r["robust"]),
            supported_exact=int(label == "success"),
            malformed=int(r["status"] == "invalid"),
            overflow=int(r["status"] == "overflow"),
            unavailable=int(r["status"] == "unavailable"),
            supplied_success=int(marker_ok),
            rescued_by_marker=int(not r["called"] and marker_ok),
            verified_exact=int(returned["exact"]),
            failed_but_reads=int(label != "success" and returned["exact"]),
            supplied_failure_but_reads=int(not marker_ok and returned["exact"]),
            supported_but_unterminated=int(
                r["robust"]
                and not r["stopped"]
                and r["numeric"]["sign"]
                and r["numeric"]["magnitude"]
            ),
        )
    # Address correctness is measured against the reference program, not functional equivalence.
    for mode, row in (("required", r), ("marker", marked)):
        if row["writer"] is None:
            if mode == "marker" or r["called"]:
                raise ValueError("missing invoked writer evidence")
            continue
        *body, halt = row["writer"]
        if halt["opcode"] != 0:
            raise ValueError("unrecognized stop")
        totals = writer[mode + "/" + family]
        totals.update(invocations=1, halt=int(halt["chosen"] == 0))
        for slot, ((op, lhs, rhs), field) in enumerate(zip(event.program, body, strict=True)):
            if op != field["opcode"]:
                raise ValueError("wrong instruction alignment")
            emitted = field["chosen"] > 0
            correct = field["chosen"] == op
            totals.update(
                instructions=1,
                missing=int(not emitted),
                wrong_op=int(emitted and not correct),
                opcode=int(correct),
            )
            for addr, side in ((lhs, "left"), (rhs, "right")):
                if field[side] is None:
                    continue
                tag = "literal" if addr < 32 else "intermediate" if addr < 32 + slot else "constant"
                totals[tag] += 1
                totals[tag + "_correct"] += int(field[side])
                totals[tag + "_wrong_on_right_op"] += int(correct and not field[side])


def time_root(counts, events, rows):
    (direction,) = [k for k in ORDERS if f" {k} " in events[0].text]
    seq = [rows[e.member, "autonomous"] for e in events]
    if [e.member for e in events] != ["before", "equal", "after", "missing"]:
        raise ValueError("different clock offsets")
    family = events[0].family
    hits = [r["robust"] and r["exact"] if r["required"] else r["clean"] for r in seq]
    a, b, c, z = (r["output"] for r in seq)
    counts[family + "/" + direction].update(
        roots=1,
        before=int(hits[0]),
        equal=int(hits[1]),
        after=int(hits[2]),
        missing=int(hits[3]),
        complete=int(all(hits)),
        present=int(all(hits[:3])),
        boundary=int(all(hits[:2])),
        changed=int(a != b),
        stable_after=int(b == c),
        constant_present=int(a == b == c),
        changed_missing=int(b != z),
        majority_pattern=int(a == b == c and not hits[0] and all(hits[1:])),
    )


def collect(record, split):
    groups, cells, flow, stages, writer, clock, digits = (defaultdict(Counter) for _ in range(7))
    routes = defaultdict(list)
    cases = Counter()
    for root, events, rows in joined(record, split):
        family = root["family"]
        i = root["scenario"]
        if family in ("time", "integrated"):
            time_root(clock, events, rows)
        for e in events:
            r = rows.get((e.member, "autonomous"))
            if r is None:
                continue
            cue = "keyword" if KEYWORD.search(e.text) else "absent"
            kind = standard.conditions(r)
            for label in ("all", family, "cue/" + cue, family + "/" + cue):
                routes[kind + "/" + label].append((i, r))
            if r["required"]:
                computation(
                    flow,
                    stages,
                    writer,
                    family,
                    e,
                    r,
                    rows[e.member, "marker"],
                    rows[e.member, "verified"],
                )
            else:
                direct(cells, family, r)
        for (_, mode), r in rows.items():
            d = r["numeric"]
            if d is None:
                continue
            key = standard.conditions(r)
            cases[key] += 1
            if key == "missing":
                groups[key].update(
                    n=1,
                    exact=int(r["exact"]),
                    formatted=int(d["formatted"]),
                    terminated=int(r["stopped"]),
                )
                continue
            groups[key][extension.classify_number(r)] += 1
            for j, ok in enumerate(d["places"]):
                digits[key + "/" + str(j)].update(n=1, correct=int(ok))
    result = dict(
        preferences=preferences(routes),
        direct=dict(cells),
        computation=dict(flow),
        stages=dict(stages),
        writer=dict(writer),
        clock=dict(clock),
        numerical=dict(groups),
        places_from_units=dict(digits),
        cases=dict(cases),
    )
    verify(result)
    routing_breakdown(result, split)
    return result


def routing_breakdown(d, split, historical=None):
    """Per-example evidence controls all intersections, even when a family has mixed outcomes."""
    scope = publication(COVERAGE)
    design = scope["panels"][split]
    p = d["preferences"]
    names = design["unmarked_required"]
    cells = {k: p["required/" + k + "/absent"] for k in names}
    absent, present = p["required/cue/absent"], p["required/cue/keyword"]
    if (
        {k: v["n"] for k, v in cells.items()} != names
        or sum(v["calls"] for v in cells.values()) != absent["calls"]
        or absent["n"] != design["keyword"]["False"]["call"]
        or present["n"] != design["keyword"]["True"]["call"]
        or p["direct/cue/absent"]["n"] != design["keyword"]["False"]["direct"]
        or "direct/cue/keyword" in p
    ):
        raise ValueError("different cue distribution in admitted panel")
    out = dict(
        calls_without={k: v["calls"] for k, v in cells.items()},
        calls_with=present["calls"],
        direct_calls=p["direct/all"]["calls"],
    )
    if historical is not None and out != scope["historical"][split][historical]:
        raise ValueError("observed historical routing disagrees with public recount")
    return out


def verify(d):
    p = d["preferences"]
    for route, n in (("direct", 1216), ("required", 1408)):
        base = p[route + "/all"]
        parts = [p.get(route + "/cue/" + k, {}) for k in ("absent", "keyword")]
        if base["n"] != n or any(
            sum(x.get(key, 0) for x in parts) != base[key] for key in ("n", "calls")
        ):
            raise ValueError("wrong keyword panel")
    for row in p.values():
        if not (
            0 <= row["call_roots"] <= row["roots"] <= row["n"]
            and row["call_roots"] <= row["calls"] <= row["n"]
            and 0 <= row["probability"] <= 1
            and isfinite(row["margin"])
            and isfinite(row["median_margin"])
        ):
            raise ValueError("invalid call contrast")
    for k, a in d["direct"].items():
        if (
            sum(a[label] for label in ("clean", "called_exact", "wrong_direct", "wrong_called"))
            != a["n"]
            or p["direct/" + k]["calls"] != a["called_exact"] + a["wrong_called"]
        ):
            raise ValueError("inconsistent direct partition")
    for k, a in d["computation"].items():
        v = d["stages"][k]
        if (
            sum(v.values()) != a["n"]
            or any(type(x) is not int or x < 0 or x > a["n"] for x in v.values())
            or v.get("declined", 0) + p["required/" + k]["calls"] != a["n"]
            or v.get("success", 0) != a["supported_exact"]
            or v.get("success", 0) + v.get("reader", 0) != a["supported"]
            or a["supplied_success"] != a["supported_exact"] + a["rescued_by_marker"]
            or a["supplied_failure_but_reads"] > a["failed_but_reads"]
        ):
            raise ValueError("inconsistent execution pathway")
    for family in ("integrated", "time"):
        for direction in ORDERS:
            row = d["clock"][family + "/" + direction]
            if row["roots"] != 32 or any(not 0 <= v <= 32 for v in row.values()):
                raise ValueError("wrong clock contrast")
    for k, n in d["cases"].items():
        if k != "missing" and sum(d["numerical"][k].values()) != n:
            raise ValueError("wrong numerical partition")
