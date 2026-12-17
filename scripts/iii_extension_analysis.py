"""Post-training analyses of recorded development and transfer decisions. No inference."""

from collections import Counter, defaultdict
from cahokia.iii.config import fingerprint
from scripts.confluence_analysis import standard
from scripts.retention import judgment


def failure(r):
    """Partition a required request by the first unmet end-to-end condition."""
    if not r["called"]:
        return "declined"
    if not r["valid"]:
        return "invalid"
    if not r["computed"]:
        return "wrong_value"
    if not r["robust"]:
        return "accidental" if r["equivalent"] == "accidental" else "other_unsupported"
    return "success" if r["exact"] else "reader"


def classify_number(r):
    """Output evidence only. Suffix digit matches do not reveal the latent reader's decisions."""
    d = r["numeric"]
    if r["exact"]:
        return "exact"
    if not d["formatted"]:
        return "malformed"
    if not d["sign"]:
        return "sign"
    if not d["length"]:
        return "width"
    for i, ok in enumerate(reversed(d["places"])):
        if not ok:
            return f"digit_{i+1}"
    if r["stopped"]:
        raise ValueError("identical canonical digits and sign without exact match")
    return "stop"


def writer(rows):
    """Address and opcode comparisons for every reference position, including missing writes."""
    lengths = Counter()
    mismatch = Counter()
    initial = Counter()
    positions = defaultdict(Counter)
    for r in rows:
        if not r["writer"]:
            continue
        *steps, halt = r["writer"]
        if not steps or halt["opcode"] != 0:
            raise ValueError("missing reference program")
        size = len(steps)
        initial[str(steps[0]["chosen"])] += 1
        stop = next((j for j, op in enumerate(steps) if op["chosen"] == 0), None)
        relation = "short" if stop is not None else "same" if halt["chosen"] == 0 else "long"
        lengths.update({relation: 1, f"need_{size}": 1})
        first = None
        for j, op in enumerate(steps, 1):
            left, right = op["left"], op["right"]
            present = op["chosen"] > 0
            match = op["chosen"] == op["opcode"]
            correct = match and left and right is not False
            positions[str(j)].update(
                n=1,
                emitted=int(present),
                opcode=int(match),
                left=int(left),
                binary=int(right is not None),
                right=int(bool(right)),
                instruction=int(correct),
            )
            if first is None and not correct:
                reason = (
                    "missing"
                    if not present
                    else "operation" if not match else "left" if not left else "right"
                )
                first = f"{j}/{reason}"
        mismatch[first or ("match" if relation == "same" else "extra")] += 1
    return dict(
        lengths=dict(lengths),
        positions=dict(positions),
        first_mismatch=dict(mismatch),
        first_opcode=dict(initial),
    )


def conditionals(roots):
    """A constant correct branch must match both distinct requests for that branch."""
    result = Counter()
    for g in roots:
        if g["family"] != "conditional":
            continue
        by = {r["member"]: r for r in g["rows"] if r["condition"] == "autonomous"}
        a = [by[str(i)] for i in range(4)]
        clean = [r["clean"] for r in a]
        same = len({r["output"] for r in a}) == 1
        first = same and clean == [True, False, False, True]
        second = same and clean == [False, True, True, False]
        result.update(
            n=1,
            clean=sum(clean),
            complete=int(all(clean)),
            constant=int(same),
            then_only=int(first),
            else_only=int(second),
            constant_clean=sum(clean) if same else 0,
            condition_true=int(clean[0]) + int(clean[3]),
            condition_false=int(clean[1]) + int(clean[2]),
        )
    return dict(result)


def profile(record):
    roots = record["roots"]
    required = defaultdict(list)
    direct = defaultdict(Counter)
    numbers = defaultdict(Counter)
    outcomes = defaultdict(Counter)
    malformed = defaultdict(Counter)
    # As in judgment.facts, classify one literal instruction only. Keep unrecognized
    # instructions outside the address counts and report their denominator.
    slots = {
        fingerprint([[op, i, j]]): str(i) + str(j)
        for op in range(2, 8)
        for i in range(3)
        for j in range(3)
    }
    records = defaultdict(Counter)
    for root in roots:
        f = root["family"]
        for r in root["rows"]:
            kind = standard.conditions(r)
            if r["numeric"] and kind != "missing":
                numbers[kind][classify_number(r)] += 1
            if kind == "direct":
                direct[f + "/" + r["member"]].update(
                    n=1, clean=int(r["clean"]), false=int(r["called"]), stopped=int(r["stopped"])
                )
            if kind not in ("required", "marker"):
                continue
            if kind == "required":
                outcomes[f][failure(r)] += 1
                if not r["numeric"]["formatted"]:
                    malformed[f][failure(r)] += 1
                if f == "records":
                    records[r["member"]][
                        slots.get(r["tape"], "other") if r["called"] else "declined"
                    ] += 1
            if f in ("reduction", "register", "integrated", "edit"):
                required[f + "/" + kind].append(r)
                if f == "reduction":
                    required["reduction/" + kind + "/" + r["member"]].append(r)
    return dict(
        direct=dict(direct),
        pipeline=dict(outcomes),
        malformed=dict(malformed),
        addresses=dict(records),
        numerical=dict(numbers),
        conditional=conditionals(roots),
        programs={
            k: dict(section=standard.section(rows), **writer(rows)) for k, rows in required.items()
        },
    )


def compare(before, after):
    """Preserve within-scenario dependence and pair every individual gain and loss."""
    groups = defaultdict(list)
    losses = Counter()
    gains = Counter()
    for g, h in zip(before["roots"], after["roots"], strict=True):
        family = g["family"]
        if any(g[k] != h[k] for k in ("scenario", "family", "index", "requests")):
            raise ValueError("different evaluation roots")
        changes = defaultdict(list)
        for a, b in zip(g["rows"], h["rows"], strict=True):
            if any(a[k] != b[k] for k in ("condition", "member", "required")):
                raise ValueError("mismatched presentation")
            kind = standard.conditions(a)
            if kind == "required":
                left, right = map(failure, (a, b))
                delta = int(right == "success") - int(left == "success")
                if delta > 0:
                    gains[left] += 1
                elif delta < 0:
                    losses[right] += 1
            elif kind == "direct":
                delta = int(b["clean"]) - int(a["clean"])
            else:
                continue
            changes[kind].append(delta)
        for kind, values in changes.items():
            groups[family + "/" + kind].append((sum(values), len(values)))
    # Exploratory decomposition of the direct total. Every direct numerical reply
    # is outside the time and integrated families. Use only roots with such requests.
    numeric = {
        k: v
        for k, v in groups.items()
        if k.endswith("/direct") and k.split("/")[0] not in ("time", "integrated")
    }
    return dict(
        numeric_direct=standard.clustered(
            numeric, ["extension", before["protocol"], "numeric_direct"]
        ),
        gains=dict(gains),
        losses=dict(losses),
        paired={
            k: standard.clustered(
                {k: values},
                (
                    "retention-current"
                    if k == "records/required"
                    else ["extension", before["protocol"], k]
                ),
            )
            for k, values in groups.items()
        },
    )


def display_pairs(before, after):
    left, right = before["records"], after["records"]
    if (
        before["swapped"] != after["swapped"]
        or len(left) != 128
        or any(
            (a["family"], a["root"]) != (b["family"], b["root"])
            for a, b in zip(left, right, strict=True)
        )
    ):
        raise ValueError("different order or clock challenge")
    out = {}
    for name in ("base", "edit", "sum", "difference"):
        for mode in ("both", "fixed_slots", "swapped_stale"):
            if name in ("base", "edit") and mode != "both":
                continue

            def hits(records):
                return [r["observed"][name][mode] for r in records if r["family"] == "records"]

            key = name + "/" + mode
            out[key] = judgment.paired_count(hits(left), hits(right), key)
    return out


def crossed_pairs(before, after):
    """Pair identical arithmetic requests. Weight each request, resample its full magnitude pair."""
    groups = defaultdict(list)
    for left, right in zip(before, after, strict=True):
        root = defaultdict(list)
        for a, b in zip(left, right, strict=True):
            if any(a[k] != b[k] for k in ("op", "signs", "sign", "width", "order", "traits")):
                raise ValueError("different crossed treatment")
            for mode in ("autonomous", "marker", "verified", "opposite"):
                v, w = a[mode], b[mode]
                if (v is None) != (w is None):
                    raise ValueError("different sign inversion mask")
                if v is None:
                    continue
                metric = "exact" if mode in ("verified", "opposite") else "supported_exact"
                change = int(w[metric]) - int(v[metric])
                for key in ("all", str(a["width"]), "long" if a["width"] >= 5 else "short"):
                    root[mode + "/" + key].append(change)
        for key, differences in root.items():
            groups[key].append((sum(differences), len(differences)))
    return {
        k: standard.clustered({"magnitudes": cells}, ["extension", "crossed", k])
        for k, cells in groups.items()
    }


def prior_checks(native, transfer, state, crossed):
    """Replay measurable matched retention thresholds. A missing role probe is never a pass."""
    standard_dev = native["standard"]
    a = standard_dev["counts"]
    total = a["total"]
    family = a["family"]
    original = dict(
        foundation=standard_dev["official"]["passed"],
        elementary=native["longitudinal"]["passed"],
        companion=native["decision"]["passed"],
    )
    records = native["records"]["elementary"]
    f = native["focus"]
    held = transfer["counts"]["total"]
    counts = crossed["counts"]
    five, six = (counts["autonomous/width/" + i] for i in "56")
    history = state["development"]
    if (five["n"], six["n"], history["n"], held["direct"], held["required"]) != (
        128,
        272,
        256,
        1216,
        1408,
    ):
        raise ValueError("unmatched retention panel")
    targets = dict(
        clean=total["clean"] >= 700,
        false_calls=total["false"] == 0,
        computations=total["joint"] >= 600,
        records=family["records"]["joint"] >= 60,
        edits=family["edit"]["joint"] >= 230,
        three_digits=native["decision"]["verified_long"] == 264,
        long_results=five["supported_exact"] + six["supported_exact"] >= 300,
        **{
            k: native["paired"]["corrected"]["language"][k]["pooled_relative"] <= 0.02
            for k in ("pooled", "python")
        },
    )
    paired = dict(
        clean=native["paired"]["elementary"]["rates"]["direct/clean"]["interval"][0] > 0,
        records=records["computations"]["interval"][0] > 0,
    )
    safeguards = dict(
        changed=records["changed"]["after"] >= 32,
        other=records["other"]["after"] >= 32,
        both=records["both"]["after"] >= 24,
        history=history["original_changed"] + history["original_other"] >= 64,
        current_sum=records["sum_joint"]["after"] >= 20,
        current_difference=records["difference_joint"]["after"] >= 20,
        repeats=f["same3"]["counts"]["joint"] >= 150,
        distinct_equal=None,
        invariant=family["invariance"]["joint"] >= 144
        and native["patterns"]["invariance"]["identical"] >= 48,
        ordinary=f["base3"]["counts"]["pairs"] >= 2100,
        renamed=f["names3"]["counts"]["pairs"] >= 1600,
        five=five["supported_exact"] >= 80,
        six=six["supported_exact"] >= 180,
        register=family["register"]["joint"] >= 32,
        transfer=held["clean"] >= 680 and held["joint"] >= 540 and held["false"] == 0,
    )
    clock = native["patterns"]["time"]
    challenges = dict(
        transitions=clock["all_present"] >= 8,
        missing=clock["missing_correct"] >= 48,
        deducted=f["deducted"]["counts"]["joint"] >= 39,
        away=f["away"]["counts"]["joint"] >= 39,
    )
    return dict(
        original=original,
        targets=targets,
        paired=paired,
        safeguards=safeguards,
        challenges=challenges,
    )
