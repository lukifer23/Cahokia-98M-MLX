"""Public audit of the correction after rejection, before any evaluation results."""

import argparse
import json
from math import isclose

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import fingerprint
from scripts.confluence import release
from scripts.confluence_next import admit, recipe
from . import managed, report
from .material import association

VERSION = "confluence-accepted-repair-v1"


def collect(done):
    i = done["seal-repair"]
    obj = managed.evidence(i)
    plan = managed.ticket(i)
    receipt = check(read_json(managed.home() / "receipts" / f"{i}.json"))
    mat = obj["data"]
    original = release.evidence("seal")
    ids = [v for v, o in zip(mat["work"], original["work"], strict=True) if v == o]
    alternate = [
        v for v, o in zip(mat["work"], original["work"], strict=True) if v != o
    ]
    d = mat["distribution"]
    if (
        len(ids) != 2816
        or fingerprint(ids) != plan["natural"]
        or mat["natural"] != original["natural"]
        or len(alternate) != 256
        or fingerprint(alternate) != d["work"]
        or len(mat["events"]) != 256
    ):
        raise ValueError("unmatched material scope")
    names = d["tables"].pop("name_role")
    d["tables"]["name_role"] = {
        str(j): pair
        for j, pair in enumerate(
            sorted(names.values(), key=lambda z: (z["lhs"], z["rhs"]))
        )
    }
    return dict(
        version=VERSION,
        ledger=i,
        revision=plan["revision"],
        decision=plan["identity"],
        material=obj["identity"],
        receipt=receipt["identity"],
        seconds=receipt["seconds"],
        config=plan["config"],
        protocol=plan["protocol"],
        initialization=plan["initialization"],
        rates=plan["rates"],
        references=plan["references"],
        natural=mat["natural"],
        schedule=fingerprint(mat["work"]),
        events=fingerprint(mat["events"]),
        reservation=dict(edges=len(mat["blocked"]), prompts=len(mat["forbidden"])),
        **report.select(
            mat,
            "training",
            "stats",
            "visible",
            "identifiers",
            "distribution",
            "control_rate",
        ),
    )


def verify(data, base):
    d = data["distribution"]
    totals = data["training"]
    if (
        data["version"] != VERSION
        or data["protocol"] != admit.policy()
        or data["config"] != recipe.config().identity
        or data["rates"] != [0.0075, 0.0005]
        or data["references"] != base["references"]
        or d["batches"] != 256
        or totals["rows"] != 4096
        or totals["routing"] != 3456
        or totals["calls"] != 1312
    ):
        raise ValueError("wrong protocol or denominators")
    for name, table in d["tables"].items():
        observed = association(table)
        old = d["associations"][name]
        if any(
            observed[k] != old[k] for k in ("n", "conditional", "majority")
        ) or not isclose(observed["bits"], old["bits"], abs_tol=1e-12):
            raise ValueError("unmatched distribution")
    v = data["visible"]
    for op in ("2", "3"):
        for s, n in (("pos", 120), ("neg", 120), ("zero", 16)):
            if (
                not v["operations"][op + "/" + s]
                == d["tables"]["operation_sign/visible"][op][s]
                == n
            ):
                raise ValueError("missing signed result")
            for depth, factor in (("1", 1), ("2", 2), ("3", 1)):
                for w in range(1, 2 if s == "zero" else 7):
                    size = factor * (4 if s == "zero" else 5)
                    if v["cells"][f"{op}/{depth}/{s}/{w}"] != size:
                        raise ValueError("changed signed width count")
                    joint = []
                    for clock in range(4):
                        key = f"{depth}/{clock}/{s}/{w}"
                        a, b = (v["joint"][k + "/" + key] for k in ("2", "3"))
                        if a != b or a < 1:
                            raise ValueError("operation predicts clock")
                        joint.append(a)
                    if sum(joint) != size:
                        raise ValueError("different clock strata")
            for depth, n in (("1", 32), ("2", 64), ("3", 32)):
                if any(v["order"][f"{op}/{depth}/{pos}"] != n for pos in (0, 1)):
                    raise ValueError("unbalanced signed layout")
    alias = data["identifiers"]
    for name in ("action", "records"):
        if alias[name + "/required"] != alias[name + "/direct"]:
            raise ValueError("unequal identifier exposure")
    for k, v in alias.items():
        if not (
            v["unique"] > 14
            and len(v["pieces"]) >= 2
            and sum(v["classes"].values()) == sum(v["pieces"].values())
        ):
            raise ValueError("missing token diversity")
    if set(d["tables"]["name_role"]) != {
        str(i) for i in range(alias["action/direct"]["unique"])
    }:
        raise ValueError("unexpected identifier table")
    routes = [v for k, v in d["cells"].items() if k.startswith("routes/")]
    if any(
        sum(v.get(k, 0) for v in routes) != n
        for k, n in (("direct", 2144), ("required", 1312), ("supplied", 640))
    ) or any(v != totals[k] for k, v in d["counts"].items() if k != "literal_ends"):
        raise ValueError("changed route or label count")
    for key in ("original", "repair"):
        q = data["qualified"][key]
        if (
            q["applied"] != 25239
            or q["natural"] != 241664
            or not 0 < q["synchronized"] <= q["seconds"] <= 600
            or not isclose(q["natural"] / q["seconds"], q["charged_rate"])
            or not isclose(q["natural"] / q["synchronized"], q["rate"])
            or q["memory"]["peak"] >= 11 * 2**30
            or q["migration"] != dict(weights=119, slots=160, new_moments=14)
            or q["gradients"]["event"]["n"] != 5
            or q["gradients"]["text"]["n"] != 59
            or q["gradients"]["event"]["components"]["selector"]["nonzero"] != 4
            or any(
                q["gradients"]["event"]["components"][k]["nonzero"] != 5
                for k in ("blend", "reader", "writer", "shared", "clock", "bridge")
            )
            or q["checks"]["writer"] > 0.25
            or set(q["checks"]["depths"]) != {"1", "2", "3"}
            or q["tensors"] != data["initialization"]["tensors"]
        ):
            raise ValueError("inconsistent qualification")
    a, b = data["qualified"].values()
    if (
        a["checkpoint"] == b["checkpoint"]
        or a["proof"] != b["proof"]
        or a["lineage"] == b["lineage"]
    ):
        raise ValueError("unmatched initial work or reused checkpoint")


def qualification(i, corrected, work):
    from cahokia.iii.manager import receipts
    from . import training

    h = managed.home() if corrected else release.home()
    path = admit.folder() if corrected else release.branch()
    p = managed.ticket(i) if corrected else release.ticket(i)
    d = managed.evidence(i)["data"] if corrected else release.evidence("qualify")
    obj = check(read_json(h / "restored" / f"{i}.json"))
    rec = check(
        read_json(
            h / "receipts" / f"{i}.json"
            if corrected
            else h / "completed" / "qualify.json"
        )
    )
    rows = list(receipts(path / "steps" / f"{i}.jsonl"))
    if (
        p["job"] != ("qualify-repair" if corrected else "qualify")
        or rec["decision"] != p["identity"]
        or rec["ledger"] != i
        or obj["decision"] != p["identity"]
        or d["paused"]
        or len(rows) != 64
        or p["start"] != 25175
        or p["end"] != 25239
        or [r["work"] for r in rows] != work[:64]
        or obj["proof"]["work"] != rows[0]["work"]
        or obj["checkpoint"] != p["parent"]
        or any(
            r["update"] != 25176 + j
            or r["decision"] != p["identity"]
            or r["ledger"] != i
            for j, r in enumerate(rows)
        )
    ):
        raise ValueError("unmatched qualification receipt")
    if corrected and (
        rows[-1]["identity"] != d["chain"]
        or rows[0]["previous"] != p["boundary"]["continuity"]
        or obj["identity"] != d["restoration"]
    ):
        raise ValueError("changed initial chain")
    total = sum(r["exposure"].get("natural", 0) for r in rows)
    active = sum(r["synchronized_seconds"] for r in rows)
    return dict(
        ledger=i,
        decision=p["identity"],
        receipt=rec["identity"],
        revision=p["revision"],
        lineage=p["run"],
        tensors=obj["tensors"],
        proof=fingerprint(obj["proof"]),
        migration=report.select(obj["migration"], "weights", "slots", "new_moments"),
        natural=total,
        seconds=rec["seconds"],
        synchronized=active,
        rate=total / active,
        charged_rate=total / rec["seconds"],
        gradients=training.gradients(rows),
        **report.select(
            d, "checks", "checkpoint", "applied", "memory", "saves", "restore_seconds"
        ),
    )


def closed():
    """Use only small immutable receipts and the two closed 64-step journals."""
    q = managed.ticket(417)
    x = collect({"seal-repair": 416})
    if (
        q["material"] != x["material"]
        or q["prior"]["416"] != x["material"]
        or q["references"] != x["references"]
        or q["protocol"] != x["protocol"]
    ):
        raise ValueError("qualification did not use the measured seal")
    x["qualified"] = dict(
        original=qualification(406, False, release.evidence("seal")["work"]),
        repair=qualification(417, True, managed.evidence(416)["data"]["work"]),
    )
    return x


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--closed", action="store_true")
    args = cli.parse_args()
    base = read_json(report.FIGURES / "iii-confluence-matched.json")
    data = (
        closed()
        if args.closed
        else read_json(report.FIGURES / "iii-confluence-repair-material.json")
    )
    verify(data, base)
    print(
        json.dumps(
            data if args.closed else data["receipt"],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
