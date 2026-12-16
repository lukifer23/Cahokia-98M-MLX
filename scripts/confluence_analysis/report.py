"""Public arithmetic and a bounded export from authenticated, closed evidence."""

import argparse
from math import isclose
import json
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import read_json
from cahokia.iii.protocol import minimums
from scripts import iii_confluence_report
from scripts.confluence import release
from . import managed
from .material import association

FIGURES = Path(__file__).resolve().parents[2] / "docs/figures"
FORMAT = "confluence-comparison-v1"


def select(data, *names):
    return {k: data[k] for k in names}


def focus(data):
    return {
        k: select(
            v,
            "counts",
            "by_width",
            "groups",
            "complete",
            *(["paired"] if "paired" in v else []),
        )
        for k, v in data.items()
    }


def comparison(done):
    row = done["audit"]
    obj = managed.evidence(row)
    p = managed.ticket(row)
    evidence = obj["data"]
    review = release.evidence("review")
    outcome = evidence["decision"]
    if (
        review["decision_result"] != outcome
        or review["review"] != evidence["standard"]["confluence"]["identity"]
    ):
        raise ValueError("different review decision")
    if any(
        evidence["standard"][arm]["checkpoint"] != v["checkpoint"]
        for arm, v in p["references"].items()
    ):
        raise ValueError("changed audit references")
    distributions = {}
    for name, distribution in evidence["distributions"].items():
        tables = dict(distribution["tables"])
        # Names are public generator constants. Only release the sorted count pairs.
        if "name_role" in tables:
            counts = tables.pop("name_role")
            tables["name_role"] = {
                str(i): row
                for i, row in enumerate(
                    sorted(
                        counts.values(),
                        key=lambda row: (row.get("lhs", 0), row.get("rhs", 0)),
                    )
                )
            }
        distributions[name] = dict(distribution, tables=tables)
    return dict(
        version=FORMAT,
        distributions=distributions,
        releases={
            "training": release.ticket(408)["revision"],
            "review": release.ticket(review["ledger"])["revision"],
            "audit": p["revision"],
        },
        audit=dict(row=row, receipt=obj["identity"], decision=p["identity"]),
        review=select(
            review,
            "identity",
            "ledger",
            "review",
            "decision",
            "seconds",
            "standard_seconds",
            "memory",
        ),
        references=p["references"],
        decision=select(
            outcome,
            "official",
            "passed",
            "checks",
            "verified_long",
            "joint_per_scenario",
        ),
        focus=focus(evidence["focus"]),
        challenge=select(
            evidence["crossed"], "groups", "n", "cells", "material", "version"
        ),
        **select(
            evidence,
            "training",
            "blocks",
            "standard",
            "paired",
            "native_focus",
            "natural",
            "gradients",
            "prior",
        ),
    )


def verify_denominators(arm, presentations):
    c = arm["counts"]["total"]
    f = arm["counts"]["family"]
    s = arm["conditions"]
    for k in (
        "required",
        "called",
        "valid",
        "supported",
        "joint",
        "clean",
        "direct",
        "false",
        "wrong_value",
        "accidental",
    ):
        if c[k] != sum(row.get(k, 0) for row in f.values()):
            raise ValueError("unreconciled family counts")
    if (
        arm["roots"] != 768
        or len(f) != 12
        or c["required"] != 1408
        or c["direct"] != 1216
        or c["clean"] + c["miss"] + c["false"] != c["direct"]
        or c["called"] + c["declined_exact"] + c["declined_wrong"] != c["required"]
        or c["supported"] + c["wrong_value"] + c["accidental"] + c["untested"]
        != c["valid"]
        or not 0 <= c["joint"] <= c["supported"] <= c["valid"] <= c["called"]
        or c["joint"] != s["required"]["supported_exact"]
        or c["clean"] != s["direct"]["clean"]
        or c["false"] != s["direct"]["calls"]
        or f["time"]["direct"] != 256
        or arm["action_pairs"]["n"] != 128
        or s["verified"]["n"] != 1472
        or s["marker"]["n"] != 1408
        or sum(r["n"] for r in s.values()) != arm["presentations"]
        or arm["language"]["pooled"]["groups"] != 168
        or arm["language"]["python"]["groups"] != 24
    ):
        raise ValueError("incorrect Standard denominator")
    for k, entry in arm["numeric"].items():
        n = entry["all"]["n"]
        if (
            n > s[k]["n"]
            or sum(v["n"] for key, v in entry.items() if key.isdigit()) != n
        ):
            raise ValueError("incorrect numeric strata")
        for field, value in entry["all"].items():
            for keys in (
                [k for k in entry if k.isdigit()],
                [k for k in entry if "/" in k],
                [k for k in entry if k in ("positive", "negative", "zero")],
            ):
                if sum(entry[k][field] for k in keys) != value:
                    raise ValueError("inconsistent numerical strata")
    if (
        arm["presentations"] != presentations
        or arm["language"]["pooled"]["labels"] != 209164
        or any(v["groups"] != 24 for k, v in arm["language"].items() if k != "pooled")
    ):
        raise ValueError("unmatched development support")


def verify_standard(arm):
    verify_denominators(arm, 5689)
    p = arm["primary"]
    minimum = minimums(0)
    criteria = {k: p[k]["hits"] >= v for k, v in minimum.items()}
    if any(v["total"] != 64 or not 0 <= v["hits"] <= 64 for v in p.values()):
        raise ValueError("changed primary root counts")
    taught = arm["competency"]

    def signs(k):
        return min(taught[k]["solved"][x] for x in ("positive", "negative")) > 0

    criteria.update(
        foundational_copy=taught["copy"]["core"]["total"] == 41
        and taught["copy"]["core"]["hits"] >= 31,
        foundational_echo=taught["echo"]["core"]["total"] == 40
        and taught["echo"]["core"]["hits"] >= 10,
        substitution_signs=signs("substitution"),
        substitution_lengths=taught["substitution"]["lengths_solved"] >= 2,
        both_signs=signs("echo"),
        several_lengths=taught["echo"]["lengths_solved"] >= 3,
        independent_groups=min(x["groups"] for x in arm["language"].values()) >= 24,
    )
    ok = all(criteria.values())
    if arm["official"] != dict(
        criteria=criteria, minimum=minimum, passed=ok, eligible=ok
    ):
        raise ValueError("changed foundation verdict")


def verify_training(report):
    train = report["training"]
    natural = report["natural"]
    if (
        sum(natural["domains"].values()) != natural["targets"]
        or natural["documents"] != 595182
        or natural["dev"] != 168
        or natural["targets"] != 944656384
        or report["challenge"]["groups"] != 64
        or report["challenge"]["n"] != 896
    ):
        raise ValueError("changed material support")
    for name, window in natural["windows"].items():
        if sum(d["targets"] for d in window.values()) != (
            natural["remaining"] if name == "remaining" else train["counts"]["natural"]
        ):
            raise ValueError("invalid exposure window")
    for arm, streams in report["gradients"].items():
        if sum(row["n"] for row in streams.values()) != 3072:
            raise ValueError("incorrect gradient window")
        for stream, row in streams.items():
            if (
                not 0 <= row["clipped"] <= row["n"]
                or row["post"]["p90"] > 1.000001
                or any(row[k]["n"] != row["n"] for k in ("pre", "post", "multiplier"))
                or not isclose(
                    sum(g["mean_squared_share"] for g in row["components"].values()),
                    1,
                    rel_tol=2e-5,
                )
            ):
                raise ValueError("incorrect gradient decomposition")
            if arm == "confluence":
                measured = train["streams"][stream]
                if (
                    row["clipped"] != measured["clipped"]
                    or row["pre"] != measured["global_norm"]
                    or row["multiplier"] != measured["multiplier"]
                ):
                    raise ValueError("different clipping history")
        if arm == "parent":
            continue
        d = report["distributions"][arm]
        c = d["counts"]
        if (
            d["batches"] != streams["event"]["n"]
            or streams["event"]["n"] != 256
            or streams["text"]["n"] != 2816
            or c["rows"] != 4096
            or c["routing"] + c["returns"] - c["calls"] != c["rows"]
            or any(
                c[k] != streams["event"]["labels"][k]
                for k in ("assistant", "fields", "routing", "places")
            )
        ):
            raise ValueError("different accepted exposure")
        for k, t in d["tables"].items():
            if any(
                not isclose(v, d["associations"][k][field], abs_tol=1e-12)
                for field, v in association(t).items()
            ):
                raise ValueError("inconsistent contingency table")
        if arm == "confluence" and any(
            c[k] != value for k, value in train["counts"].items() if k != "natural"
        ):
            raise ValueError("different Confluence work")


def verify(report):
    if report["version"] != FORMAT:
        raise ValueError("unknown comparison")
    training = report["training"]
    iii_confluence_report.verify(training)
    verify_training(report)
    arms = report["standard"]
    trial = arms["confluence"]
    if (
        not training["complete"]
        or training["checkpoint"] != trial["checkpoint"]
        or training["counts"]["natural"] != 11534336
        or training["counts"]["rows"] != 4096
        or report["review"]["review"] != trial["identity"]
        or report["natural"]["remaining"] != 944656384 - 106000384
    ):
        raise ValueError("incomplete experiment")
    for name, update in (("parent", 25175), ("control", 28247), ("confluence", 28247)):
        arm = arms[name]
        ref = report["references"][name]
        verify_standard(arm)
        if (ref["checkpoint"], ref["update"], ref["review"]) != (
            arm["checkpoint"],
            update,
            arm["identity"],
        ) or arm["update"] != update:
            raise ValueError("crossed checkpoint identity")
        if name == "confluence":
            continue
        pair = report["paired"][name]
        verify_pair(arm, trial, pair)
    verify_companion(trial, report)


def verify_pair(arm, trial, pair):
    if pair["before"] != arm["identity"] or pair["after"] != trial["identity"]:
        raise ValueError("wrong paired references")
    for domain, stat in pair["language"].items():
        if not isclose(
            stat["pooled_relative"],
            trial["language"][domain]["bpb"] / arm["language"][domain]["bpb"] - 1,
        ):
            raise ValueError("different language comparison")
    for measure, k, n in (
        ("required/supported_exact", "joint", 1408),
        ("required/robust", "supported", 1408),
        ("direct/clean", "clean", 1216),
        ("direct/called", "false", 1216),
    ):
        v = pair["rates"][measure]
        if v["presentations"] != n or not isclose(
            v["delta"],
            (trial["counts"]["total"][k] - arm["counts"]["total"][k]) / n,
        ):
            raise ValueError("different root-weighted change")


def verify_companion(trial, report):
    c = trial["counts"]["total"]
    family = trial["counts"]["family"]
    f = report["focus"]
    a = f["base3"]
    for name, n in dict(
        base3=2304, names3=2304, same3=192, short2=256, deducted=384, away=384
    ).items():
        v = f[name]
        if (
            v["counts"]["n"] != n
            or sum(x["n"] for x in v["by_width"].values()) != n
            or v["counts"]["pairs"]
            != v["counts"].get("forward", 0) + v["counts"]["reverse"]
            or v["groups"] != (32 if name in ("deducted", "away") else 64)
        ):
            raise ValueError("invalid focus denominator")
    long = [v for k, v in a["by_width"].items() if k.startswith("3")]
    correct = sum(v.get("verified", 0) for v in long)
    d = report["decision"]
    if (
        sum(v["n"] for v in long) != 264
        or correct != d["verified_long"]
        or d["official"] != trial["official"]
        or report["native_focus"]["base3"]["pairs"] != 335
    ):
        raise ValueError("incorrect numerical or parent anchor")
    checks = dict(
        official=trial["official"]["eligible"],
        language=max(
            report["paired"]["parent"]["language"][k]["pooled_relative"]
            for k in ("python", "pooled")
        )
        <= 0.02,
        retrieval=c["clean"] >= 626,
        false_calls=c["false"] == family["time"]["false"] == 0,
        edits=family["edit"]["joint"] >= 39,
        records=family["records"]["joint"] >= 28,
        computation=c["joint"] >= 208 and c["supported"] >= 241,
        directional=min(a["counts"][k] for k in ("forward", "reverse")) >= 200,
        repeats=f["same3"]["counts"]["joint"] >= 15,
        short=f["short2"]["counts"]["joint"] >= 116,
        visible=correct >= 66,
    )
    for key, name, threshold in (
        ("ordinary", "base3", 0.10),
        ("renamed", "names3", 0.05),
    ):
        p = f[name]["paired"]
        if (
            not isclose(
                p["delta"],
                (f[name]["counts"]["pairs"] - report["native_focus"][name]["pairs"])
                / 2304,
                abs_tol=1e-12,
            )
            or p["n"] != 64
            or p["better"] + p["worse"] + p["ties"] != 64
        ):
            raise ValueError("unmatched focus comparison")
        checks[key] = p["delta"] >= threshold and p["interval"][0] > 0
    if checks != d["checks"] or all(checks.values()) != d["passed"]:
        raise ValueError("changed companion decision")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--private", action="store_true", help="export the original closed comparison"
    )
    args = parser.parse_args()
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute to close")
            _, _, done = managed.history(entries())
            result = comparison(done)
            verify(result)
            print(
                json.dumps(
                    result, sort_keys=True, allow_nan=False, separators=(",", ":")
                )
            )
    else:
        public = read_json(FIGURES / "iii-confluence-matched.json")
        verify(public)
        print(json.dumps(public["decision"], sort_keys=True))


if __name__ == "__main__":
    main()
