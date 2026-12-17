"""Fixed scientific tests. All calculations here operate on sealed rows, without inference."""

from collections import Counter, defaultdict

from cahokia.iii.admission import item
from cahokia.iii.artifacts import read_json, check
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import DRAWS, verify_scope, gates
from cahokia.iii.provenance import binding
from scripts import iii_extension_analysis as breakdown
from scripts.confluence_analysis import crossed, standard, supplement, transfer, completion
from scripts.retention import contrast, judgment
from . import custody as c, release


def load(d, sub, key):
    return check(read_json(item(d / sub, key)), key)


def records(x):
    i = x.history.done["review"]
    p = release.ticket(i)
    d = release.evidence(i, p)["data"]
    ctx = dict(binding(x.parent.run, x.trail.state), decision=p["identity"], ledger=i)
    dev = load(x.folder, "reviews", d["development"]["review"])
    held = load(x.folder, "transfer", d["transfer_review"])
    verify_scope(dev, x.matched.seal["data"]["development"])
    verify_scope(held, p["evaluation"]["transfer"])
    focus = check(read_json(x.folder / "focused" / f"{i}.json"))
    if (
        not (x.folder / "pins" / "endpoint").is_dir()
        or d["composition"] is not False
        or d["checkpoint"] != ctx["checkpoint"]
        or d["chain"] != x.trail.state["chain"]
        or any(r["binding"] != ctx for r in (dev, held, focus))
        or focus["measurement"] != d["development"]
        or standard.transfer(held) != d["transfer"]
        or standard.summarize(dev) != d["development"]["standard"]
        or gates(dev, 1, x.matched.origin.review) != d["development"]["longitudinal"]
        or crossed.summarize(d["observations"]) != d["arithmetic"]
        or contrast.summarize(d["contrasts"]["records"]) != d["contrasts"]["summary"]
        or d["contrasts"]["swapped"] != x.control.review_data["contrasts"]["swapped"]
        or {r["scenario"] for r in dev["roots"]} & {r["scenario"] for r in held["roots"]}
    ):
        raise ValueError("unmatched endpoint assessment")
    return d, dev, held


def pairs(before, after):
    """Report presentation changes and infer only from whole roots within family."""
    effects = breakdown.compare(before, after)
    targets = {"numeric": ("numeric_direct", 336, 896), "current": ("records/required", 64, 128)}
    counts = defaultdict(Counter)
    for a, b in zip(before["roots"], after["roots"], strict=True):
        family = a["family"]
        for r, s in zip(a["rows"], b["rows"], strict=True):
            key = standard.conditions(r)
            if key == "direct" and family not in ("time", "integrated"):
                k = "numeric"
                x, y = r["clean"], s["clean"]
            elif key == "required" and family == "records":
                k = "current"
                x, y = (breakdown.failure(row) == "success" for row in (r, s))
            else:
                continue
            counts[k].update(
                before=int(x),
                after=int(y),
                n=1,
                gains=int(y and not x),
                losses=int(x and not y),
                ties=int(x == y),
            )
    out = {}
    for k, (key, n, total) in targets.items():
        v = counts[k]
        result = effects[key] if k == "numeric" else effects["paired"][key]
        if (
            DRAWS != 2000
            or (result["n"], result["presentations"]) != (n, total)
            or result["delta"] != (v["after"] - v["before"]) / total
            or v["n"] != total
            or v["gains"] + v["losses"] + v["ties"] != total
            or result["gains"] + result["losses"] + result["ties"] != n
        ):
            raise ValueError("incorrect matched denominator")
        out[k] = dict(rows=dict(v), roots=result)
    return out


def check_probe(data, ref):
    if (
        data["source"]["checkpoint"] != ref["checkpoint"]
        or data["source"]["review"] != ref["development"]["review"]
        or len(data["objective"]) != 12
        or len(data["programs"]["observations"]) != 1408
        or len(data["response"]) != 128
        or data["numerical"]["all"]["n"] != 896
        or data["depth_effects"] != transfer.depth_effects(data["depth"], data["roles"]["summary"])
    ):
        raise ValueError("incomplete diagnostic evidence")
    for k, n in supplement.SIZES.items():
        rows = data["roles"]["observations"][k]
        v = data["roles"]["summary"][k]
        groups = Counter()
        for row in rows:
            groups[row["group"]] += int(row["joint"])
        if (
            len(rows) != n
            or len(groups) != 32
            or list(groups.values()) != v["hits"]
            or sum(groups.values()) != v["joint"]
            or fingerprint(list(groups)) != v["group_order"]
        ):
            raise ValueError("unmatched role panel")


def adjudicate(previous, candidate, diagnostic, paired, held, language):
    dev = candidate["development"]
    standard_counts = dev["standard"]
    transfer_counts = candidate["transfer"]["counts"]
    arithmetic = candidate["arithmetic"]["counts"]
    verified = standard_counts["conditions"]["verified"]
    display = candidate["contrasts"]["summary"]["display"]
    s = standard_counts["counts"]
    if (
        paired["numeric"]["rows"]["before"] != 553
        or paired["current"]["rows"]["before"] != 55
        or held["numeric"]["rows"]["before"] != 555
        or verified["n"] != 1472
        or previous["development"]["standard"]["counts"]["total"]["joint"] != 843
        or s["family"]["records"]["joint"] != paired["current"]["rows"]["after"]
        or any(display[k]["n"] != 64 for k in ("sum", "difference"))
        or any(
            a["family"][k]["required"] != 256
            for k in ("register", "edit")
            for a in (s, transfer_counts)
        )
    ):
        raise ValueError("incorrect baseline or panel sizes")
    old = judgment.targets(
        dev,
        dict(
            roles=diagnostic["roles"], state=candidate["state"], arithmetic=candidate["arithmetic"]
        ),
        dict(standard=candidate["transfer"]),
    )
    primary = {k: v["roots"]["interval"][0] > 0 for k, v in paired.items()}
    recovery = dict(
        numeric_direct=paired["numeric"]["rows"]["after"] >= 651,
        current=paired["current"]["rows"]["after"] >= 90,
        zero_false=s["total"]["false"] == 0,
        zero_transfer_false=transfer_counts["total"]["false"] == 0,
        sums=display["sum"]["both"] >= 32,
        differences=display["difference"]["both"] >= 54,
    )
    preserved = dict(
        transfer_numeric=held["numeric"]["rows"]["after"] >= 538,
        transfer_joint=transfer_counts["total"]["joint"] >= 870,
        joint=s["total"]["joint"] >= 816,
        register=s["family"]["register"]["joint"] >= 252,
        edit=s["family"]["edit"]["joint"] >= 252,
        transfer_register=transfer_counts["family"]["register"]["joint"] >= 252,
        transfer_edit=transfer_counts["family"]["edit"]["joint"] >= 252,
        crossed=arithmetic["autonomous/all"]["supported_exact"] >= 888,
        long=sum(arithmetic["autonomous/width/" + k]["supported_exact"] for k in ("5", "6")) >= 396,
        verified=verified["exact"] >= 1470,
        **{d: language[d]["pooled_relative"] <= 0.01 for d in ("pooled", "python")},
    )
    passed = old["extended"] and all(all(v.values()) for v in (primary, recovery, preserved))
    return dict(
        historical=old,
        primary=primary,
        recovery=recovery,
        preserved=preserved,
        passed=passed,
        composition=False,
    )


def compare(x, d, dev, held):
    old = x.control.review_data
    before = c.control_source(x.control).review
    test = load(x.control.folder, "transfer", old["transfer_review"])
    a, b = [
        release.evidence(x.history.done["probe-" + arm])["data"] for arm in ("control", "candidate")
    ]
    check_probe(a, old)
    check_probe(b, d)
    if [(v["key"], v["depth"]) for v in a["cases"]["rows"]] != [
        (v["key"], v["depth"]) for v in b["cases"]["rows"]
    ] or [(v["work"], v["text"]) for v in a["objective"]] != [
        (v["work"], v["text"]) for v in b["objective"]
    ]:
        raise ValueError("unmatched diagnostic inputs")
    paired = pairs(before, dev)
    transfer_pairs = pairs(test, held)
    standard_pairs = standard.paired(before, dev)
    record = judgment.records(before, dev)
    if record["computations"] != paired["current"]["roots"]:
        raise ValueError("inconsistent independent current contrasts")
    outcome = adjudicate(old, d, b, paired, transfer_pairs, standard_pairs["language"])
    return dict(
        outcome=outcome,
        paired=paired,
        transfer_pairs=transfer_pairs,
        draws=DRAWS,
        standard=standard_pairs,
        transfer=standard.paired_transfer(test, held),
        parent=standard.paired(x.control.parent.review, dev),
        records=record,
        states=judgment.paired_states(old["state"], d["state"]),
        display=breakdown.display_pairs(old["contrasts"], d["contrasts"]),
        arithmetic=breakdown.crossed_pairs(old["observations"], d["observations"]),
        continuations=completion.paired(a["continuations"]["rows"], b["continuations"]["rows"]),
    )
