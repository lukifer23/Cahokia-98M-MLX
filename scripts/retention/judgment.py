"""Prospective matched retention criteria and paired whole-root comparisons."""

from collections import Counter, defaultdict
from cahokia.iii.config import fingerprint
from scripts.confluence_analysis import standard, supplement


def paired_count(before, after, key):
    rows = list(zip(before, after, strict=True))
    if not rows:
        raise ValueError("empty paired roots")
    return dict(
        before=sum(a for a, b in rows),
        after=sum(b for a, b in rows),
        paired=standard.clustered(
            {"root": [(int(b) - int(a), 1) for a, b in rows]}, ["retention", key]
        ),
    )


def facts(record):
    """Classify forced programs without assuming they are valid or use literal slots."""
    known = {
        fingerprint([[op, a, b]]): (op, a, b)
        for op in range(2, 8)
        for a in range(3)
        for b in range(3)
    }
    groups = []
    for root in record["roots"]:
        if root["family"] != "records":
            continue
        rows = {(r["condition"], r["member"]): r for r in root["rows"]}
        a, b = rows["autonomous", "base"], rows["autonomous", "edit"]
        same = a["output"] == b["output"]
        d = dict(
            changed=a["clean"],
            other=b["clean"],
            both=a["clean"] and b["clean"],
            repeated=same,
            latest_both=same and a["clean"],
            original_both=same and b["clean"],
        )
        for member, op in (("sum", 2), ("difference", 3)):
            auto = rows["autonomous", member]
            marker = rows["marker", member]
            selected = known.get(marker["tape"])
            writer = marker["writer"][0]
            if (
                writer["opcode"] != op
                or (selected and selected[0] != writer["chosen"])
                or auto["called"]
                and auto["tape"] != marker["tape"]
            ):
                raise ValueError("inconsistent program evidence")
            values = dict(
                called=auto["called"],
                joint=auto["robust"] and auto["exact"],
                marked=marker["robust"] and marker["exact"],
                verified=rows["verified", member]["exact"],
                ordered=writer["left"] and writer["right"],
                opcode=writer["chosen"] == op,
                multiply=writer["chosen"] == 4,
                classified=bool(selected),
                duplicate=bool(selected and selected[1] == selected[2]),
                updated=bool(selected and 2 in selected[1:]),
            )
            d.update({member + "_" + k: v for k, v in values.items()})
        groups.append(d)
    if len(groups) != 64:
        raise ValueError("wrong updated-record denominator")
    return groups


def records(before, after):
    standard.aligned(before, after)
    a, b = facts(before), facts(after)
    out = {k: paired_count([r[k] for r in a], [r[k] for r in b], k) for k in a[0]}
    out["computations"] = standard.clustered(
        {
            "records": [
                (
                    int(y["sum_joint"])
                    + int(y["difference_joint"])
                    - int(z["sum_joint"])
                    - int(z["difference_joint"]),
                    2,
                )
                for z, y in zip(a, b, strict=True)
            ]
        },
        "retention-current",
    )
    return out


def state_counts(groups):
    total = Counter()
    if len(groups) != 64 or len({r["root"] for r in groups}) != 64:
        raise ValueError("incomplete state contrasts")
    for g in groups:
        members = g["members"]
        if set(members) != {
            "current_changed",
            "current_other",
            "original_changed",
            "original_other",
        }:
            raise ValueError("incomplete historical contrast")
        for k, v in members.items():
            total[k] += int(v["clean"])
            total.update(
                n=1,
                calls=int(v["called"]),
                stopped=int(v["stopped"]),
                other_visible=int(v["other_visible"]),
                newest=int(v["newest"]),
            )
        total.update(
            both_current=int(all(members["current_" + z]["clean"] for z in ("changed", "other"))),
            all_four=int(all(r["clean"] for r in members.values())),
        )
    return dict(total)


def paired_states(before, after):
    result = {}
    for split, b in before.items():
        a = after[split]
        if [r["root"] for r in a] != [r["root"] for r in b]:
            raise ValueError("different state roots")

        def series(items, k):
            return [
                (
                    all(v["clean"] for v in r["members"].values())
                    if k == "all_four"
                    else r["members"][k]["clean"]
                )
                for r in items
            ]

        result[split] = {
            k: paired_count(series(b, k), series(a, k), "history/" + split + "/" + k)
            for k in (*b[0]["members"], "all_four")
        }
    return result


def targets(dev, probe, held):
    science = dev["standard"]
    total = science["counts"]["total"]
    fam = science["counts"]["family"]
    focus = dev["focus"]
    native = dev["longitudinal"]
    companion = dev["companion"]
    compared = dev["paired"]
    record = dev["records"]["elementary"]
    widths = [probe["arithmetic"]["counts"]["autonomous/width/" + str(w)] for w in (5, 6)]
    if (
        [r["n"] for r in widths] != [128, 272]
        or (total["direct"], total["required"]) != (1216, 1408)
        or fam["records"]["required"] != 128
        or fam["edit"]["required"] != 256
        or len(native["criteria"]) != 14
        or len(companion["checks"]) != 13
        or len(science["official"]["criteria"]) != 10
        or record["computations"]["n"] != 64
        or record["computations"]["presentations"] != 128
    ):
        raise ValueError("changed eligibility denominator")
    original = dict(
        foundation=science["official"]["passed"],
        elementary=native["passed"],
        companion=companion["passed"],
    )
    desired = dict(
        clean=total["clean"] >= 700,
        false_calls=total["false"] == 0,
        computations=total["joint"] >= 600,
        records=fam["records"]["joint"] >= 60,
        edits=fam["edit"]["joint"] >= 230,
        three_digits=companion["verified_long"] == 264,
        long_results=sum(r["supported_exact"] for r in widths) >= 300,
        **{
            d: compared["corrected"]["language"][d]["pooled_relative"] <= 0.02
            for d in ("pooled", "python")
        },
    )
    evidence = dict(
        clean=compared["elementary"]["rates"]["direct/clean"]["interval"][0] > 0,
        records=record["computations"]["interval"][0] > 0,
    )
    time = dev["patterns"]["time"]
    inv = dev["patterns"]["invariance"]
    roles = probe["roles"]["summary"]
    transfer = held["standard"]["counts"]["total"]
    history = state_counts(probe["state"]["development"])
    safeguards = dict(
        changed=record["changed"]["after"] >= 32,
        other=record["other"]["after"] >= 32,
        both=record["both"]["after"] >= 24,
        history=history["original_changed"] + history["original_other"] >= 64,
        current_sum=record["sum_joint"]["after"] >= 20,
        current_difference=record["difference_joint"]["after"] >= 20,
        repeats=focus["same3"]["counts"]["joint"] >= 150,
        distinct_equal=roles["equal"]["joint"] >= 96,
        invariant=fam["invariance"]["joint"] >= 144 and inv["identical"] >= 48,
        ordinary=focus["base3"]["counts"]["pairs"] >= 2100,
        renamed=focus["names3"]["counts"]["pairs"] >= 1600,
        five=widths[0]["supported_exact"] >= 80,
        six=widths[1]["supported_exact"] >= 180,
        register=fam["register"]["joint"] >= 32,
        transfer=transfer["clean"] >= 680 and transfer["joint"] >= 540 and transfer["false"] == 0,
    )
    challenges = dict(
        transitions=time["all_present"] >= 8,
        missing=time["missing_correct"] >= 48,
        deducted=roles["deducted"]["joint"] >= 39,
        away=roles["away"]["joint"] >= 39,
    )
    success = all(all(d.values()) for d in (original, desired, evidence))
    return dict(
        original=original,
        targets=desired,
        paired=evidence,
        safeguards=safeguards,
        challenges=challenges,
        matched=success,
        extended=success and all(safeguards.values()),
        composition=False,
    )


def comparison(a, b):
    """Equal-exposure comparison, after matching every arithmetic and role request."""
    matching = supplement.paired(a, b)
    groups = defaultdict(list)
    for left, right in zip(a["observations"], b["observations"], strict=True):
        diffs = defaultdict(list)
        for old, new in zip(left, right, strict=True):
            for label in ("all", str(old["width"]), "long" if old["width"] >= 5 else "short"):
                diffs[label].append(
                    int(new["autonomous"]["joint"]) - int(old["autonomous"]["joint"])
                )
        for k, v in diffs.items():
            groups[k].append((sum(v), len(v)))
    return dict(
        **matching,
        states=paired_states(a["state"], b["state"]),
        by_width={k: standard.clustered({"root": v}, "width/" + k) for k, v in groups.items()},
    )
