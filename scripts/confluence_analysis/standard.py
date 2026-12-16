"""Paired, root-aware analysis of the original Standard development receipts."""

from collections import Counter, defaultdict
from math import log
from statistics import fmean

from cahokia.iii.protocol import DRAWS, Review, gates, intervals, validate
from cahokia.iii.schedule import rng
from cahokia.iii.scoring import root_scores
from scripts.iii_refine.audit import population


def conditions(row):
    if row["condition"] != "autonomous":
        return row["condition"]
    return "required" if row["required"] else "direct"


def section(rows):
    """Counts for a single condition. Correct direct answers exclude false calls."""
    count = Counter()
    for r in rows:
        count.update(
            n=1,
            calls=int(r["called"]),
            valid=int(r["valid"]),
            computed=int(r["computed"]),
            supported=int(r["robust"]),
            supported_exact=int(r["robust"] and r["exact"]),
            accidental=int(r["equivalent"] == "accidental"),
            exact=int(r["exact"]),
            terminated=int(r["stopped"]),
            wrong_read=int(r["robust"] and not r["exact"]),
            invalid=int(r["status"] in ("invalid", "overflow", "unavailable")),
        )
        if r["condition"] == "autonomous" and not r["required"]:
            count.update(clean=int(r["clean"]))
        if r["writer"]:
            first = r["writer"][0]
            operands = first["left"] and first["right"] is not False
            count.update(
                invoked=1,
                opcode=int(first["opcode"] == first["chosen"]),
                left=int(first["left"]),
                binary=int(first["right"] is not None),
                right=int(bool(first["right"])),
                operands=int(operands),
                instruction=int(operands and first["opcode"] == first["chosen"]),
                full_tape=int(r["equivalent"] == "reference"),
            )
    if rows:
        count["mean_call_margin"] = fmean(r["margin"] for r in rows)
        count["mean_call_probability"] = fmean(r["marker"] for r in rows)
    return dict(count)


def numbers(rows):
    """Every generated number is scored at the target width, including malformed replies."""
    out = defaultdict(Counter)
    for row in rows:
        n = row["numeric"]
        if not n:
            continue
        for key in (
            "all",
            n["polarity"],
            str(n["width"]),
            f'{n["width"]}/{n["polarity"]}',
        ):
            out[key].update(
                n=1,
                sign=int(n["sign"]),
                length=int(n["length"]),
                magnitude=int(n["magnitude"]),
                malformed=int(not n["formatted"]),
                terminated=int(row["stopped"]),
                places=sum(n["places"]),
                digits=len(n["places"]),
                exact=int(row["exact"]),
            )
    return dict(out)


def action_pairs(g):
    auto = {r["member"]: r for r in g["rows"] if r["condition"] == "autonomous"}
    flags = Counter()
    for i in ("0", "1"):
        a, b = auto["get" + i], auto["use" + i]
        if a["required"] or not b["required"]:
            raise ValueError("invalid action contrast")
        flags.update(
            n=1,
            split=int(not a["called"] and b["called"]),
            clean=int(a["clean"]),
            joint=int(b["joint"] and b["robust"]),
            complete=int(a["clean"] and b["joint"] and b["robust"]),
        )
    flags["both"] = int(flags["complete"] == 2)
    return flags


def summarize(record):
    summary = validate(record)
    if record["protocol"] != Review().identity:
        raise ValueError("expected native Standard development")
    return _summary(record, summary, gates(record, 0))


def transfer(record):
    """Keep transfer results separate from all eligible development records."""
    summary = validate(record)
    if (
        record["protocol"] != Review(split="transfer").identity
        or record["gate_protocol"]
    ):
        raise ValueError("expected native transfer")
    out = _summary(record, summary, None)
    del out["official"]
    return out


def _summary(record, summary, official):
    result = population(record["roots"])
    if (result["total"]["direct"], result["total"]["required"]) != (1216, 1408):
        raise ValueError("changed autonomous denominators")
    rows = defaultdict(list)
    temporal = defaultdict(Counter)
    action = Counter()
    for root in record["roots"]:
        family = root["family"]
        if family == "action":
            action.update(action_pairs(root))
        for r in root["rows"]:
            rows[conditions(r)].append(r)
            if (
                family in ("time", "integrated", "records")
                and r["condition"] == "autonomous"
            ):
                temporal[family + "/" + r["member"]].update(
                    n=1,
                    clean=int(not r["required"] and r["clean"]),
                    called=int(r["called"]),
                    exact=int(r["exact"]),
                    supported_exact=int(r["joint"] and r["robust"]),
                )
    if (
        action["n"] != 128
        or len(rows["marker"]) != 1408
        or len(rows["verified"]) != 1472
    ):
        raise ValueError("unexpected matched or intervention denominators")
    # Missing payload controls are kept separate, including accidental exact replies.
    return dict(
        identity=record["identity"],
        checkpoint=record["binding"]["checkpoint"],
        update=record["binding"]["update"],
        primary=summary["primary"],
        official=official,
        counts=result,
        action_pairs=dict(action),
        temporal_and_state=dict(temporal),
        conditions={k: section(v) for k, v in rows.items()},
        numeric={k: numbers(v) for k, v in rows.items() if k != "missing"},
        competency=summary["competency"],
        echo_preference=summary["echo_preference"],
        edited_targets=summary["edited_targets"],
        language=summary["language"],
        presentations=summary["presentations"],
        roots=len(record["roots"]),
    )


def aligned(before, after):
    for record in (before, after):
        validate(record)
        if record["protocol"] != Review().identity:
            raise ValueError("ineligible development protocol")
    if before["rehearsal"]["inputs"] != after["rehearsal"]["inputs"]:
        raise ValueError("changed rehearsal")
    _match(before, after)


def _match(before, after):
    for key in ("panel", "documents_id", "settings", "protocol", "tier"):
        if before[key] != after[key]:
            raise ValueError("unmatched " + key)
    for key in ("data", "tokenizer", "evaluator"):
        if before["binding"][key] != after["binding"][key]:
            raise ValueError("incompatible " + key)
    for a, b in zip(before["roots"], after["roots"], strict=True):
        if any(a[k] != b[k] for k in ("family", "index", "scenario", "requests")):
            raise ValueError("changed requests")
    for a, b in zip(before["documents"], after["documents"], strict=True):
        if any(
            a[k] != b[k] for k in ("domain", "document", "group", "bytes", "labels")
        ):
            raise ValueError("changed language support")


def changes(values, name):
    return dict(
        intervals(values, ["confluence-delta", name]),
        gains=sum(d > 0 for d in values),
        losses=sum(d < 0 for d in values),
        ties=values.count(0),
    )


def outcome(root):
    """Numerators and denominators cluster at a whole scenario."""
    flags = {}
    for k, v in root_scores(root["family"], root["rows"]).items():
        flags[k] = (int(v), 1)
    if root["family"] == "action":
        flags["action_pairs"] = (action_pairs(root)["complete"], 2)
    return flags


def clustered(cells, key):
    """Paired rate change. Resample roots within family, retaining fixed family sizes."""
    if not cells or any(
        n < 0 or abs(d) > n for roots in cells.values() for d, n in roots
    ):
        raise ValueError("invalid root counts")
    groups = [v for v in cells.values() if any(n for _, n in v)]
    flat = [item for g in groups for item in g]
    denom = sum(n for _, n in flat)
    if denom <= 0:
        raise ValueError("empty denominator")
    state = rng("confluence-stratified", key, DRAWS)
    obs = sum(d for d, _ in flat) / denom
    draws = []
    for _ in range(DRAWS):
        top = bottom = 0
        for g in groups:
            for d, n in state.choices(g, k=len(g)):
                top += d
                bottom += n
        if not bottom:
            raise ValueError("empty resampled denominator")
        draws.append(top / bottom)
    draws.sort()
    active = [d for d, n in flat if n]
    return dict(
        delta=obs,
        interval=[draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS)]],
        n=len(active),
        presentations=denom,
        constant_observations=draws[0] == draws[-1],
        gains=sum(d > 0 for d in active),
        losses=sum(d < 0 for d in active),
        ties=active.count(0),
    )


def paired(before, after):
    """Compare distinct authenticated lineages, never rewrite the production bindings."""
    aligned(before, after)
    return _paired(before, after)


def paired_transfer(before, after):
    for record in (before, after):
        transfer(record)
    _match(before, after)
    return _paired(before, after)


def _paired(before, after):
    by_flag = defaultdict(list)
    clusters = defaultdict(list)
    changes_by_family = defaultdict(Counter)
    for a, b in zip(before["roots"], after["roots"], strict=True):
        family = a["family"]
        left, right = outcome(a), outcome(b)
        for k, (x, n) in left.items():
            y, m = right[k]
            if n != m:
                raise ValueError("changed pair denominator")
            by_flag[k].append((y - x) / n)
        xy = Counter()
        totals = Counter()
        for u, v in zip(a["rows"], b["rows"], strict=True):
            name = conditions(u)
            if name == "required":
                measures = ("called", "robust", "supported_exact")
            elif name == "direct":
                measures = ("clean", "called")
            elif name in ("verified", "swapped", "opposite"):
                measures = ("exact",)
            elif name == "marker":
                measures = ("robust", "supported_exact")
            else:
                continue
            for measure in measures:

                def hit(row):
                    if measure == "supported_exact":
                        return row["robust"] and row["exact"]
                    return row[measure]

                k = name + "/" + measure
                d = int(hit(v)) - int(hit(u))
                xy[k] += d
                totals[k] += 1
                if (
                    measure in ("supported_exact", "clean", "called")
                    and name != "marker"
                ):
                    changes_by_family[family + "/" + k].update(
                        n=1,
                        gains=int(d == 1),
                        losses=int(d == -1),
                    )
        clusters[family].append((xy, totals))
    matched = defaultdict(dict)
    for family, groups in clusters.items():
        for k in sorted({k for _, totals in groups for k in totals}):
            matched[k][family] = [(xy[k], t[k]) for xy, t in groups]
    language = {}
    for domain, metric in before["summary"]["language"].items():
        pairs = [
            (a, b)
            for a, b in zip(before["documents"], after["documents"], strict=True)
            if domain == "pooled" or a["domain"] == domain
        ]
        values = [(b["nll"] - a["nll"]) / a["bytes"] / log(2) for a, b in pairs]
        if len(values) != metric["groups"]:
            raise ValueError("language denominator")
        language[domain] = dict(
            pooled_relative=after["summary"]["language"][domain]["bpb"] / metric["bpb"]
            - 1,
            group_mean=intervals(values, ["confluence-language", domain]),
            improved=sum(d < 0 for d in values),
            worse=sum(d > 0 for d in values),
            ties=values.count(0),
        )
    return dict(
        before=before["identity"],
        after=after["identity"],
        language=language,
        primary={k: changes(v, k) for k, v in by_flag.items()},
        rates={k: clustered(cells, k) for k, cells in matched.items()},
        by_family=dict(changes_by_family),
    )
