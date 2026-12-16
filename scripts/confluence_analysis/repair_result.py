"""Verify the full corrected development result using the original public predicates."""

import argparse
import json
from math import isclose, isfinite
from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.protocol import Review, validate, verify_scope
from scripts.confluence_next import admit
from . import managed, patterns, report, repair_training, repair_material, supplement


VERSION = "confluence-corrected-decision-v1"


def aggregate(name):
    return read_json(report.FIGURES / f"iii-confluence-{name}.json")


def collect(done, training):
    receipts = {}
    for job in admit.READ:
        i = done[job]
        p = managed.ticket(i)
        v = managed.evidence(i)["data"]
        r = repair_training.provenance(i)
        status = check(read_json(managed.home() / "progress" / f"{i}.json"))
        if (
            r["initial"] != training["checkpoint"]
            or r["run"] != training["lineage"]
            or p["boundary"]["continuity"] != training["chain"]
            or p["boundary"]["tail"]
            or p["updates"] != 0
            or p["review"]["protocol"] != Review().identity
            or status["decision"] != r["decision"]
            or status["ledger"] != i
            or status["checkpoint"] != training["checkpoint"]
            or status["completed"] != v["costs"]
        ):
            raise ValueError("unmatched assessment attempt")
        receipts[job] = dict(r, costs=v["costs"])
    first = managed.evidence(done["review-repair"])["data"]
    second = managed.evidence(done["verify-repair"])["data"]
    record = check(
        read_json(admit.folder() / "reviews" / (first["review"] + ".json")),
        first["review"],
    )
    validate(record)
    for job in admit.READ:
        verify_scope(record, managed.ticket(done[job])["review"])
    binding = record["binding"]
    exposure = second["exposure"]
    if (
        binding["checkpoint"] != second["verified"]
        or second["verified"] != training["checkpoint"]
        or binding["decision"] != receipts["review-repair"]["decision"]
        or binding["ledger"] != done["review-repair"]
        or binding["run"] != training["lineage"]
        or second["standard"]["identity"] != first["review"]
        or second["gradients"] != training["gradients"]
        or first["decision_result"]["counts"] != second["standard"]["counts"]
        or any(exposure["exposure"][k] != v for k, v in training["counts"].items())
    ):
        raise ValueError("unmatched verification or outcome")
    from . import endpoint, standard

    refs = endpoint.matched()[0]
    for name, src in refs.items():
        standard.aligned(src.review, record)
        if src.review["identity"] != second["paired"][name]["before"]:
            raise ValueError("unexpected contrast reference")
    return dict(
        patterns={
            **{name: patterns.summarize(src.review) for name, src in refs.items()},
            "corrected": patterns.summarize(record),
        },
        version=VERSION,
        receipts=receipts,
        panel=record["panel"],
        documents=record["documents_id"],
        protocol=record["protocol"],
        exposure=report.select(
            exposure, "applied", "natural", "work", "accepted", "chain"
        ),
        decision=report.select(
            first["decision_result"],
            "checks",
            "passed",
            "official",
            "verified_long",
            "joint_per_scenario",
        ),
        focus=report.focus(first["focus"]),
        **report.select(second, "standard", "paired", "focus_delta"),
    )


def check_pair(v, difference, n, *, scenario=False):
    a, b = ("better", "worse") if scenario else ("gains", "losses")
    lo, hi = v["interval"]
    if (
        v["n"] != n
        or n <= 0
        or v[a] + v[b] + v["ties"] != n
        or min(v[a], v[b], v["ties"]) < 0
        or not isfinite(lo)
        or not isfinite(hi)
        or lo > hi
        or not isclose(v["delta"], difference, abs_tol=1e-12)
    ):
        raise ValueError("invalid paired effect or support")


def compare(before, after, pair):
    report.verify_pair(before, after, pair)
    if set(before["language"]) != set(pair["language"]) or len(pair["rates"]) != 10:
        raise ValueError("incomplete comparisons")
    for d, x in pair["language"].items():
        n = before["language"][d]["groups"]
        if n != x["group_mean"]["n"] or n != x["improved"] + x["worse"] + x["ties"]:
            raise ValueError("group denominator")
    for metric, x in pair["rates"].items():
        section, label = metric.split("/")
        key = {
            "called": "calls",
            "robust": "supported",
            "clean": "clean",
            "exact": "exact",
            "supported_exact": "supported_exact",
        }[label]
        left, right = (a["conditions"][section] for a in (before, after))
        if (
            left["n"] != right["n"]
            or left["n"] != x["presentations"]
            or x["n"] > min(768, left["n"])
        ):
            raise ValueError("wrong paired scope")
        roots = dict(
            direct=464,
            required=432,
            marker=432,
            verified=496,
            swapped=64,
            opposite=left["n"],
        )
        check_pair(x, (right[key] - left[key]) / left["n"], roots[section])


def verify(data, training, material, base, previous):
    trial = data["standard"]
    rows = data["receipts"]
    r = data["exposure"]
    if (
        data["version"] != VERSION
        or data["protocol"] != Review().identity
        or data["panel"]
        != "a32d15f998be48515a0c87ecc814febb124cfc5626f3eaaff45adbcf67aaf4ff"
        or data["documents"]
        != "cd469c8a239e446b4b93391425b2c6f3d145761d6f19329d069bd04bffeb086a"
        or trial["checkpoint"] != training["checkpoint"]
        or trial["update"] != 28247
        or r["work"] != training["schedule"]
        or r["natural"] != material["natural"]
        or r["chain"] != training["chain"]
        or r["applied"] != 3072
        or set(rows) != set(admit.READ)
        or not training["attempts"][-1]["ledger"]
        < rows["review-repair"]["ledger"]
        < rows["verify-repair"]["ledger"]
        or set(data["paired"]) != set(base["references"])
        or set(data["focus_delta"]) != {"control", "confluence"}
    ):
        raise ValueError("inconsistent review provenance")
    for job, v in rows.items():
        if (
            v["job"] != job
            or v["initial"] != trial["checkpoint"]
            or v["start"] != 28247
            or v["tensors"] != training["tensors"]
            or v["run"] != training["lineage"]
            or v["loss"] != training["next_loss"]
            or not 0 < v["peak"] <= 11 * 2**30
            or not 0
            < max(v["costs"].values())
            < v["seconds"]
            <= managed.JOBS[job].limit
        ):
            raise ValueError("changed verified checkpoint or cost")
    contrast = dict(base["standard"], corrected=trial)
    if set(data["patterns"]) != set(contrast):
        raise ValueError("incomplete contrasts")
    for name, z in contrast.items():
        patterns.verify(data["patterns"][name], z)
    report.verify_standard(trial)
    report.verify_companion(trial, dict(data, native_focus=base["native_focus"]))
    for name, ref in base["standard"].items():
        pair = data["paired"][name]
        compare(ref, trial, pair)
        if name != "confluence":
            change = trial["counts"]["total"]["joint"] - ref["counts"]["total"]["joint"]
            check_pair(
                data["decision"]["joint_per_scenario"][name],
                change / 768,
                768,
                scenario=True,
            )
    for name, prior in (
        ("confluence", base["focus"]),
        ("control", previous["control_focus"]),
    ):
        for key, stat in prior.items():
            before = stat["counts"]
            after = data["focus"][key]["counts"]
            if (
                not 0 <= after["pairs"] <= min(after["joint"], after["clean"])
                or not after["joint"]
                <= after["supported"]
                <= after["valid"]
                <= after["required_call"]
                <= before["n"]
            ):
                raise ValueError("impossible focus counts")
            check_pair(
                data["focus_delta"][name][key],
                (after["pairs"] - before["pairs"]) / before["n"],
                stat["groups"],
            )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    base = aggregate("matched")
    previous = aggregate("probes")
    supplement.verify(previous, base)
    material = aggregate("repair-material")
    repair_material.verify(material, base)
    training = aggregate("repair-training")
    repair_training.verify(training, material, aggregate("repair-blocks"))
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute to close")
            data = collect(managed.history(entries())[2], training)
    else:
        data = aggregate("repair-result")
    verify(data, training, material, base, previous)
    print(
        json.dumps(
            data if args.private else data["decision"]["checks"],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
