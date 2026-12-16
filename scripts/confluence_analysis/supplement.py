"""Reconcile the three read-only restores and publish aggregate diagnostics only."""

import argparse
import json
from math import isclose, isfinite
from statistics import fmean

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json
from . import managed, report, standard, crossed, behavior

FORMAT = "confluence-diagnostics-v1"
SIZES = {
    "ordinary": 384,
    "ordinary_renamed": 384,
    "deducted": 384,
    "deducted_renamed": 384,
    "away": 384,
    "equal": 128,
    "repeat": 96,
}
EXPECTED = {"autonomous": 896, "marker": 896, "verified": 896, "opposite": 832}


def rates(before, after):
    """Resample whole magnitudes with their bound order, sign and operation changes."""
    pairs = {}
    for g, h in zip(before["observations"], after["observations"], strict=True):
        delta = {}
        for a, b in zip(g, h, strict=True):
            if any(
                a[k] != b[k]
                for k in ("op", "signs", "sign", "width", "order", "traits")
            ):
                raise ValueError("changed arithmetic case")
            for mode in EXPECTED:
                if (a[mode] is None) != (b[mode] is None):
                    raise ValueError("different return masks")
                if a[mode] is None:
                    continue
                for field in (
                    ("polarity", "exact", "supported_exact")
                    if mode in ("autonomous", "marker")
                    else ("polarity", "exact")
                ):
                    key = mode + "/" + field
                    delta.setdefault(key, []).append(
                        int(b[mode][field]) - int(a[mode][field])
                    )
        for k, values in delta.items():
            pairs.setdefault(k, []).append(fmean(values))
    if len(pairs) != 10 or any(len(v) != 64 for v in pairs.values()):
        raise ValueError("incomplete crossed roots")
    return {k: standard.changes(v, "crossed/" + k) for k, v in pairs.items()}


def paired(before, after):
    out = {}
    for k, n in SIZES.items():
        a, b = (x["roles"]["summary"][k] for x in (before, after))
        if (
            a["group_order"] != b["group_order"]
            or a["groups"] != 32
            or b["groups"] != 32
        ):
            raise ValueError("unpaired diagnostic roles")
        left, right = (x["roles"]["observations"][k] for x in (before, after))
        if any(
            any(i[t] != j[t] for t in ("group", "order", "roles"))
            for i, j in zip(left, right, strict=True)
        ):
            raise ValueError("changed role request")
        out[k] = standard.changes(
            [(y - x) * 32 / n for x, y in zip(a["hits"], b["hits"], strict=True)],
            "role/" + k,
        )
    return dict(arithmetic=rates(before, after), roles=out)


def focus_pairs(before, after):
    out = {}
    for k, a in before.items():
        b = after[k]
        if (
            a["order"] != b["order"]
            or a["groups"] != b["groups"]
            or a["counts"]["n"] != b["counts"]["n"]
        ):
            raise ValueError("different focused tasks")
        size = a["counts"]["n"] // a["groups"]
        out[k] = standard.changes(
            [(y - x) / size for x, y in zip(a["hits"], b["hits"], strict=True)],
            "control-focus/" + k,
        )
    return out


def public(row, challenge, expected, record):
    plan = managed.ticket(row)
    name = plan["job"].removeprefix("inspect-")
    proof = check(read_json(managed.home() / "restored" / f"{row}.json"))
    status = check(read_json(managed.home() / "progress" / f"{row}.json"))
    completed = check(read_json(managed.home() / "receipts" / f"{row}.json"))
    source = record["source"]
    if (
        source != expected
        or plan["references"][name] != source
        or plan["challenge"] != challenge
        or proof["decision"] != plan["identity"]
        or proof["ledger"] != row
        or proof["state"] != source["checkpoint"]
        or proof["tensors"] != source["tensors"]
        or status["decision"] != plan["identity"]
        or status["ledger"] != row
        or status["completed"] != record["costs"]
        or "verified" not in status["completed"]
    ):
        raise ValueError("inconsistent measured endpoint")
    return aggregate(record, source, plan, row, completed, proof, name)


def aggregate(record, source, plan, row, completed, proof, name):
    if crossed.summarize(record["observations"]) != record["arithmetic"]:
        raise ValueError("different signed aggregates")
    for key, rows in record["roles"]["observations"].items():
        summary = record["roles"]["summary"][key]
        if (
            behavior.summarize([r["trace"] for r in rows]) != summary["marker"]
            or sum(r["joint"] for r in rows) != summary["joint"]
            or sum(r["called"] for r in rows) != summary["calls"]
        ):
            raise ValueError("different cached role aggregates")
    roles = {
        k: report.select(v, "groups", "calls", "joint", "marker", "forward", "reverse")
        for k, v in record["roles"]["summary"].items()
    }
    depth = {
        k: report.select(v, "n", "calls", "joint", "groups")
        for k, v in record["depth"].items()
    }
    return dict(
        source=source,
        revision=plan["revision"],
        decision=plan["identity"],
        ledger=row,
        receipt=completed["identity"],
        seconds=completed["seconds"],
        restore=proof["identity"],
        roles=roles,
        depth=depth,
        standard=record["standard"]["summary"],
        **report.select(
            record,
            "costs",
            "device",
            "memory",
            "arithmetic",
            "derivatives",
            *(["displacement"] if name != "parent" else []),
        ),
    )


def gather(done, comparison):
    d = managed.evidence(done["audit"])["data"]
    challenge = d["crossed"]["material"]
    arms, raw = {}, {}
    for name, v in comparison["references"].items():
        row = done["inspect-" + name]
        data = managed.evidence(row)["data"]
        arms[name] = public(row, challenge, v, data)
        raw[name] = data
    return dict(
        version=FORMAT,
        challenge=challenge,
        arms=arms,
        control_focus=report.focus(raw["control"]["focus"]),
        control_delta=focus_pairs(raw["control"]["focus"], d["focus"]),
        paired={
            name: paired(raw[name], raw["confluence"]) for name in ("parent", "control")
        },
    )


def verify(data, comparison):
    report.verify(comparison)
    if (
        data["version"] != FORMAT
        or data["challenge"] != comparison["challenge"]["material"]
        or set(data["arms"]) != {"parent", "control", "confluence"}
    ):
        raise ValueError("unrecognized diagnostic")
    match = None
    for name, x in data["arms"].items():
        if x["source"] != comparison["references"][name]:
            raise ValueError("unmatched diagnostic source")
        raw = comparison["standard"][name]["conditions"]
        for mode, key in (("autonomous", "required"), ("marker", "marker")):
            observed = x["standard"]["all/" + mode]["counts"]
            expected = raw[key]
            if observed["n"] != expected["invoked"] or any(
                observed[k] != expected[k]
                for k in ("valid", "supported", "supported_exact", "accidental")
            ):
                raise ValueError("does not reproduce Standard")
        arithmetic = x["arithmetic"]
        groups = arithmetic["groups"]
        c = arithmetic["counts"]
        if groups != 64 or c["return_pair"]["n"] != 832:
            raise ValueError("different crossed scope")
        for mode, n in EXPECTED.items():
            total = c[mode + "/all"]
            if (
                total["n"] != n
                or c[mode + "/aligned"]["n"] != 416
                or c[mode + "/opposed"]["n"] != 416
            ):
                raise ValueError("unbalanced association")
            by_sign = [v for k, v in c.items() if k.startswith(mode + "/op/")]
            by_width = [v for k, v in c.items() if k.startswith(mode + "/width/")]
            if len(by_sign) != (4 if mode == "opposite" else 6) or len(by_width) != 6:
                raise ValueError("missing diagnostic stratum")
            for key, count in total.items():
                if not 0 <= count <= n or any(
                    sum(row[key] for row in panel) != count
                    for panel in (by_sign, by_width)
                ):
                    raise ValueError("inconsistent arithmetic numerator")
            if mode in ("autonomous", "marker") and not (
                0
                <= total["supported_exact"]
                <= total["supported"]
                <= total["valid"]
                <= total.get("calls", n)
                and total["supported_exact"] <= total["exact"]
                and total["supported"] + total["accidental"] <= total["valid"]
            ):
                raise ValueError("inconsistent execution credit")
            for cell in by_sign:
                if cell["n"] not in (32, 208):
                    raise ValueError("changed operation-sign cell")
            for w, denom in enumerate((128, 64, 160, 144, 128, 272), 1):
                if c[mode + "/width/" + str(w)]["n"] != denom - (
                    64 if mode == "opposite" and w == 1 else 0
                ):
                    raise ValueError("wrong width stratum")
        if (
            not isfinite(x["seconds"])
            or x["seconds"] <= 0
            or not 0 < x["memory"]["peak"] < 11 * (1 << 30)
        ):
            raise ValueError("invalid cost or memory")
        for form, n in SIZES.items():
            r = x["roles"][form]
            if (
                r["groups"] != 32
                or r["marker"]["counts"]["n"] != n
                or r["forward"]["counts"]["n"] + r["reverse"]["counts"]["n"] != n
                or not 0 <= r["joint"] <= r["calls"] <= n
            ):
                raise ValueError("changed role matrix")
        if set(x["depth"]) != {
            f"{k}/{d}" for k in ("ordinary", "deducted", "away") for d in (1, 2, 3)
        } or any(
            v["groups"] != 8 or v["n"] != 96 or not 0 <= v["joint"] <= v["calls"] <= 96
            for v in x["depth"].values()
        ):
            raise ValueError("changed depth probe")
        gradients = x["derivatives"]
        if [z["depth"] for z in gradients] != [1, 1, 2, 2, 3, 3]:
            raise ValueError("wrong derivative scope")
        batch = [z["matched"] for z in gradients]
        if len(set(batch)) != 6 or (match is not None and match != batch):
            raise ValueError("unmatched gradient examples")
        match = batch
        for row in gradients:
            if set(row["parts"]) != {
                "route",
                "fields",
                "reply",
                "places",
            } or not isclose(
                sum(v["loss"] for v in row["parts"].values()),
                row["loss"],
                rel_tol=0.002,
                abs_tol=0.002,
            ):
                raise ValueError("incomplete gradient contribution")
        if name != "parent" and sum(
            v["parameters"] for v in x["displacement"].values()
        ) != (79968063 if name == "confluence" else 79946240):
            raise ValueError("wrong displacement inventory")
    for name in ("parent", "control"):
        pair = data["paired"][name]
        for form, n in SIZES.items():
            delta = pair["roles"][form]
            arms = data["arms"]
            change = (
                arms["confluence"]["roles"][form]["joint"]
                - arms[name]["roles"][form]["joint"]
            )
            if delta["n"] != 32 or not isclose(
                delta["delta"], change / n, abs_tol=1e-12
            ):
                raise ValueError("changed role contrast")
        if (
            any(x["n"] != 64 for x in pair["arithmetic"].values())
            or len(pair["arithmetic"]) != 10
        ):
            raise ValueError("changed arithmetic contrast")
    for k, focus in comparison["focus"].items():
        c = data["control_focus"][k]["counts"]
        change = data["control_delta"][k]
        if (
            c["n"] != focus["counts"]["n"]
            or change["n"] != focus["groups"]
            or not isclose(
                change["delta"],
                (focus["counts"]["pairs"] - c["pairs"]) / c["n"],
                abs_tol=1e-12,
            )
        ):
            raise ValueError("changed control pair contrast")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for exclusive compute")
            _, _, done = managed.history(entries())
            base = report.comparison(done)
            result = gather(done, base)
            verify(result, base)
            print(
                json.dumps(
                    result, allow_nan=False, sort_keys=True, separators=(",", ":")
                )
            )
    else:
        base = read_json(report.FIGURES / "iii-confluence-matched.json")
        result = read_json(report.FIGURES / "iii-confluence-probes.json")
        verify(result, base)
        print(json.dumps(result["control_delta"], sort_keys=True))


if __name__ == "__main__":
    main()
