"""Same-request computation, whole-root paired uncertainty and practical outcomes."""

from collections import Counter, defaultdict
from statistics import fmean, median
import re

from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import expression
from cahokia.iii.protocol import DRAWS
from cahokia.iii.schedule import rng
from scripts.deliberation import score
from scripts.iii_program_audit import literals
from . import fresh


def interval(changes, n, key):
    """Use counts so the public can reproduce the draws without private root identities."""
    groups = []
    for name, freq in sorted(changes.items()):
        strata = sorted(int(k) for k, c in freq.items() for _ in range(c))
        if not strata or any(type(v) is not int or v <= 0 for v in freq.values()):
            raise ValueError("missing or invalid scenario stratum")
        groups.append(strata)
    if not groups or n < sum(map(len, groups)) or DRAWS != 2000:
        raise ValueError("invalid paired design")
    sampler = rng(fresh.SPACE, "paired", key)
    draws = sorted(sum(sum(sampler.choices(g, k=len(g))) for g in groups) / n for _ in range(DRAWS))
    return [draws[50], draws[1950]]


def paired(cells, key):
    """Each input holds the stratum and all paired binary responses for one root."""
    strata = defaultdict(Counter)
    counts = Counter()
    for group, items in cells:
        diff = 0
        if not items:
            raise ValueError("missing variants")
        for left, right in items:
            if left not in (0, 1) or right not in (0, 1):
                raise ValueError("nonbinary outcome")
            diff += int(right) - int(left)
            counts.update(
                n=1,
                before=int(left),
                after=int(right),
                gains=int(right and not left),
                losses=int(left and not right),
                ties=int(left == right),
            )
        strata[str(group)][str(diff)] += 1
        counts.update(
            roots=1, root_gains=int(diff > 0), root_losses=int(diff < 0), root_ties=int(diff == 0)
        )
    changes = {k: dict(v) for k, v in strata.items()}
    return dict(
        counts,
        key=key,
        delta=(counts["after"] - counts["before"]) / counts["n"],
        draws=DRAWS,
        changes=changes,
        interval=interval(changes, counts["n"], key),
    )


def exact(row):
    return row["score"]["exact"] if row["condition"] == "opposite" else score.success(row)


def index(rows):
    result = {}
    for r in rows:
        k = (r["root"], r["member"], r["condition"], r["depth"])
        if k in result:
            raise ValueError("duplicate observed request")
        result[k] = r
    return result


def comparison(groups, left, right, *, historical=False):
    """Aggregate variants together, including both displays of the primary contrast."""
    data = defaultdict(list)
    if left.keys() != right.keys():
        raise ValueError("unmatched requests")
    for i, g in enumerate(groups):
        f = g[0].family
        block = defaultdict(list)
        stratum = f
        if f == "revised":
            stratum += "/" + str(i // 16)
        if f == "state":
            stratum += "/" + str(i % 2)
        if f == "series":
            stratum += "/" + g[0].member.split(".")[0]
        for e in g:
            required = e.required
            for condition in ("autonomous", "marker", "verified") if required else ("autonomous",):
                a, b = [t[i, e.member, condition, 3] for t in (left, right)]
                if a["identity"] != e.root or b["identity"] != e.root:
                    raise ValueError("unmatched root")
                pair = exact(a), exact(b)
                name = (
                    condition
                    if condition != "autonomous"
                    else ("required" if required else "direct")
                )
                for group in ("all", f):
                    block[group + "/" + name].append(pair)
                if name == "direct":
                    block["all/false"].append((a["score"]["called"], b["score"]["called"]))
                if f == "revised" and ".difference." in e.member:
                    block["ordered/" + condition].append(pair)
                    if condition == "autonomous":
                        block["wording/" + str(i // 16)].append(pair)
                if f in ("chain", "series") and name == "required":
                    block["length/" + str(len(e.program))].append(pair)
                if f in ("state", "revised") and name == "required":
                    block["state_op/" + str(e.program[0][0])].append(pair)
                if f == "fare" and condition == "autonomous":
                    op = e.member.rsplit(".", 1)[-1]
                    block["downstream/" + ("missing" if e.clock.elapsed is None else op)].append(
                        pair
                    )
        if f == "revised":
            v = block["ordered/autonomous"]
            if len(v) != 4:
                raise ValueError("missing subtraction direction or display")
            block["ordered/whole"] = [(all(x for x, y in v), all(y for x, y in v))]
        if f == "fare":
            table = {
                e.member: (
                    exact(left[i, e.member, "autonomous", 3]),
                    exact(right[i, e.member, "autonomous", 3]),
                )
                for e in g
            }
            for op in (0, 2, 3, 4):
                for display in (0, 1):
                    v = [table[f"{display}.{k}.{op}"] for k in range(3)]
                    block[f"transition/{op}"].append((all(x for x, y in v), all(y for x, y in v)))
        for name, pairs in block.items():
            data[name].append((stratum, pairs))
    result = {k: paired(v, ("previous/" if historical else "fresh/") + k) for k, v in data.items()}
    primary = result["all/required"] if historical else result["ordered/autonomous"]
    if historical:
        if primary["n"] != 1408 or primary["roots"] != 128:
            raise ValueError("missing independent computation root")
    elif (
        primary["n"] != 256
        or primary["roots"] != 64
        or len(primary["changes"]) != 4
        or any(sum(g.values()) != 16 for g in primary["changes"].values())
    ):
        raise ValueError("different confirmatory contrast")
    return result


def selected(e, r):
    """Separate syntax and value agreement. Only semantic.classify determines proof."""
    s = r["score"]
    if r["program"] is None:
        return {}
    tape = tuple(map(tuple, r["program"]))
    target = e.program
    xs = operands(e)
    left = set(literals(expression(target, len(xs))[0]))
    right = set(literals(expression(tape, len(xs))[0])) if tape else set()
    v = Counter()
    v.update(
        invoked=1,
        valid=int(s["valid"]),
        invalid=int(not s["valid"]),
        value=int(s["computed"]),
        faithful=int(r["read"]),
        faithful_wrong=int(r["read"] and not s["computed"]),
        coincidental=int(s["computed"] and not score.proven(r)),
        exact_length=int(len(tape) == len(target)),
        inputs=int(left <= right),
        only_required_inputs=int(left == right),
        extra_input=int(bool(right - left)),
        same_opcodes=int([u[0] for u in target] == [u[0] for u in tape]),
        exact_addresses=int([u[1:] for u in target] == [u[1:] for u in tape]),
        register_reads=sum(
            32 <= u < 32 + i for i, row in enumerate(tape) for u in row[1 : 2 if row[0] == 1 else 3]
        ),
        initial_constants=sum(
            u >= 32 + i for i, row in enumerate(tape) for u in row[1 : 2 if row[0] == 1 else 3]
        ),
        required_registers=sum(32 <= u < 32 + i for i, row in enumerate(target) for u in row[1:]),
        correct_registers=sum(
            32 <= u < 32 + i and i < len(tape) and tape[i][j] == u
            for i, row in enumerate(target)
            for j, u in enumerate(row)
            if j
        ),
    )
    v["predicted/" + str(len(tape))] = 1
    op, a, b = target[0]
    chosen = tape[0][0] if tape else 0
    v[f"opcode/{op}/{chosen}"] += 1
    v["op_correct"] += int(chosen == op)
    pairs = {}
    for k in ("raw", "blend", "final"):
        stage = r["trace"][k]
        pair = tuple(stage[t]["choice"] for t in ("left", "right"))
        pairs[k] = pair
        v[k + "_ordered"] += int(pair == (a, b))
        v[k + "_pair"] += int(pair == (a, b) or op in (2, 4, 6, 7) and pair == (b, a))
        v[k + "_same"] += int(pair[0] == pair[1])
    pair = pairs["final"]
    if tape and (tape[0][1] != pair[0] or chosen >= 2 and tape[0][2] != pair[1]):
        raise ArithmeticError("recorded fields disagree with invoked program")
    v.update(
        both=int(v["final_pair"] and chosen == op),
        reversed_pair=int(a != b and pair == (b, a)),
        unordered_pair=int(set(pair) == {a, b}),
        same_target=int(a == b),
        helpful_ordered=int(not v["blend_ordered"] and v["final_ordered"]),
        harmful_ordered=int(v["blend_ordered"] and not v["final_ordered"]),
        helpful=int(not v["blend_pair"] and v["final_pair"]),
        harmful=int(v["blend_pair"] and not v["final_pair"]),
        selector_helpful=int(not v["raw_pair"] and v["blend_pair"]),
        selector_harmful=int(v["raw_pair"] and not v["blend_pair"]),
    )
    if e.family in ("state", "revised"):
        labels = re.findall(r"([a-z]+)(?:=| to )-?\d+", e.text)
        if len(labels) != 4 or labels[-1] not in labels[:3]:
            raise ValueError("missing revised address")
        stale = labels.index(labels[-1])
        v.update(
            newest_needed=int(3 in (a, b)),
            newest_used=int(3 in pair),
            irrelevant_newest=int(3 not in (a, b) and 3 in pair),
            stale=int(stale in pair),
            relevant_stale=int(3 in (a, b) and stale in pair),
        )
    return v


def annotate(e, r):
    s = r["score"]
    result = Counter(
        n=1,
        success=int(exact(r)),
        exact=int(s["exact"]),
        stopped=int(s["stopped"]),
        called=int(s["called"]),
        turn_after_call=int(s["called"] and s["stopped"]),
    )
    if r["finding"] is not None:
        result.update(selected(e, r))
        result["proof/" + r["finding"]["category"]] += 1
        result["proven"] += int(score.proven(r))
        result["historical"] += int(score.success(r, native=True))
        result["disproved_agreement"] += int(
            s["computed"] and r["finding"]["category"] == "inequivalent"
        )
    return result


def mechanisms(groups, rows):
    data = defaultdict(Counter)
    examples = {(i, e.member): e for i, g in enumerate(groups) for e in g}
    display = defaultdict(list)
    for r in rows:
        i = r["root"]
        if i >= len(groups):
            continue
        e = examples[i, r["member"]]
        if r["identity"] != e.root:
            raise ValueError("different request")
        v = annotate(e, r)
        f = e.family
        condition = r["condition"]
        k = condition if condition != "autonomous" else ("required" if e.required else "direct")
        if f == "revised" and ".difference." in e.member:
            data[f"depth/{r['depth']}/{k}"].update(v)
            if r["depth"] == 3:
                data[f"wording/{i // 16}/{k}"].update(v)
        if r["depth"] != 3:
            continue
        for group in ("all", f):
            data[group + "/" + k].update(v)
        if f in ("state", "revised"):
            code = str(e.program[0][0]) if e.required else e.member.split(".")[-1].rstrip("01")
            data[f"{f}/role/{code}/{k}"].update(v)
        if f in ("series", "chain"):
            data[f"{f}/length/{len(e.program)}/{k}"].update(v)
        if f == "fare":
            offset, op = e.member.split(".")[1:]
            data[f"fare/offset/{offset}/{op}/{k}"].update(v)
        if "display" in r:
            for name, values in r["display"].items():
                for metric, value in values.items():
                    display[f"{e.program[0][0]}/{name}/{metric}"].append(value)
    return dict(
        cells={k: dict(v) for k, v in data.items()},
        display={k: dict(n=len(v), mean=fmean(v), median=median(v)) for k, v in display.items()},
    )


def practical(examples, observed):
    rows = index(observed["rows"])
    cases = {}
    for e in examples:
        r = rows[160, e.member, "autonomous", 3]
        s = r["score"]
        cases[e.member] = dict(
            success=exact(r),
            required=e.required,
            call=s["called"],
            stopped=s["stopped"],
            exact=s["exact"],
            read=r["read"],
            verified=(exact(rows[160, e.member, "verified", 3]) if e.required else None),
            finding=r["finding"]["category"] if r["finding"] else None,
        )
    return dict(cases=cases, total=len(cases), success=sum(r["success"] for r in cases.values()))


def fresh_result(data, previous, candidate):
    groups, examples, _ = fresh.unpack(data)
    arms = [previous, candidate]
    left, right = [index(a["rows"]) for a in arms]
    for table in (left, right):
        for (i, member, kind, depth), r in table.items():
            if kind == "autonomous":
                continue
            auto = table[i, member, "autonomous", depth]["score"]
            if any(auto[k] != r["score"][k] for k in ("marker", "turn", "margin")):
                raise ValueError("prompt changed on intervention")
            if (
                kind == "marker"
                and auto["called"]
                and any(auto[k] != r["score"][k] for k in ("tape", "output", "computed", "exact"))
            ):
                raise ValueError("forced marker lost parity")
    effects = comparison(groups, left, right)
    return dict(
        paired=effects,
        claim=effects["ordered/autonomous"]["interval"][0] > 0,
        arms={
            name: dict(
                mechanisms=mechanisms(groups, arm["rows"]),
                practical=practical(examples, arm),
                movement=arm["displacement"],
                observations=fingerprint(arm),
            )
            for name, arm in zip(("previous", "candidate"), arms, strict=True)
        },
    )
