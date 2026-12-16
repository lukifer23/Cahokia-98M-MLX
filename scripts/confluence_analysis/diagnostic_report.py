"""Join signed fourth-arm probes to their three original measurements."""

import argparse
import json
from math import isclose, isfinite
from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json
from . import managed, endpoint, transfer, report, retention_report, supplement
from .repair_result import aggregate


VERSION = "confluence-corrected-diagnostics-v1"


def sources(done):
    refs, _, archive = endpoint.matched()
    return dict(refs, corrected=transfer.corrected(refs, archive, done)[0])


def verify_row(done, job, source):
    i = done[job]
    plan = managed.ticket(i)
    metadata = managed.evidence(i)
    d = metadata["data"]

    def signed(folder):
        r = check(read_json(managed.home() / folder / f"{i}.json"))
        if r["ledger"] != i or r["decision"] != plan["identity"]:
            raise ValueError("inconsistent study receipt")
        return r

    receipt, proof, status = map(signed, ("receipts", "restored", "progress"))
    snapshot = check(
        read_json(managed.home() / "measured" / f"{i}.json"), d["measured"]
    )
    if (
        snapshot["ledger"] != i
        or snapshot["decision"] != plan["identity"]
        or not snapshot["data"]
        or any(v != d[k] for k, v in snapshot["data"].items() if k != "costs")
        or any(v != d["costs"][k] for k, v in snapshot["data"].get("costs", {}).items())
    ):
        raise ValueError("changed private observations")
    spec = plan["study"]
    if (
        plan["job"] != job
        or proof["identity"] != d["restoration"]
        or proof["migration"]
        or proof["run"] != source.run["identity"]
        or proof["checkpoint"] != source.state["identity"]
        or proof["proof"] != source.state["next"]
        or proof["tensors"] != source.state["tensors"]
        or d["source"] != source.describe()
        or spec["arm"] != transfer.target(job)
        or spec["policy"] != transfer.policy()
        or status["completed"] != d["costs"]
        or "complete" not in d["costs"]
        or status["arm"] != spec["arm"]
        or receipt["result"] != metadata["identity"]
    ):
        raise ValueError("unverified study restoration or progress")
    return i, plan, d, proof, receipt


def collect(done):
    refs = sources(done)
    src = refs["corrected"]
    i, plan, d, proof, receipt = verify_row(done, transfer.DIAG, src)
    if plan["study"]["corrected"] != src.describe() or plan["references"] != {
        k: refs[k].describe() for k in transfer.ARMS[:-1]
    }:
        raise ValueError("different reference identities")
    out = supplement.aggregate(d, src.describe(), plan, i, receipt, proof, "corrected")
    routing = retention_report.validate_routes(src.review, d)
    return dict(
        version=VERSION,
        study=plan["study"],
        arm=out,
        routing=routing,
        **report.select(
            d, "numerical", "paired", "corrected_derivatives", "depth_effects"
        ),
    )


def reference(train, trial):
    return dict(
        update=28247,
        tensors=train["tensors"],
        lineage=train["lineage"],
        chain=train["chain"],
        checkpoint=train["checkpoint"],
        review=trial["identity"],
    )


def verify(out, result, train, old, retention):
    s = out["study"]
    x = out["arm"]
    trial = result["standard"]
    if (
        out["version"] != VERSION
        or s["version"] != transfer.VERSION
        or s["policy"] != transfer.policy()
        or s["arm"] != "corrected"
        or s["corrected"] != reference(train, trial)
        or x["source"] != s["corrected"]
        or s["material"] != train["material"]
        or s["crossed"] != old["challenge"]
        or s["routing"]["digest"] != retention["panel"]
        or x["seconds"] > managed.JOBS[transfer.DIAG].limit
        or not 0 < sum(x["costs"].values()) <= x["seconds"]
        or set(x["costs"])
        != {
            "restore",
            "challenge",
            "arithmetic",
            "development",
            "roles",
            "depth",
            "movement",
            "derivatives",
            "verified",
            "numerical",
            "routing",
            "corrected-derivatives",
            "paired",
            "complete",
        }
        or set(out["paired"]) != set(transfer.ARMS[:-1])
    ):
        raise ValueError("changed diagnostic scope")
    prior = old["arms"]["confluence"]
    match = [z["matched"] for z in prior["derivatives"]]
    supplement.verify_arm(x, trial["conditions"], match, 79968063)
    if set(out["depth_effects"]) != set(transfer.ARMS):
        raise ValueError("missing paired depth reference")
    for name, effects in out["depth_effects"].items():
        before = x if name == "corrected" else old["arms"][name]
        rows = before["depth"]
        if set(effects) != {k for k in rows if not k.endswith("/2")}:
            raise ValueError("changed depth contrasts")
        for key, z in effects.items():
            change = rows[key]["joint"] - rows[key[:-1] + "2"]["joint"]
            if (
                z["n"] != 8
                or sum(z[k] for k in ("gains", "losses", "ties")) != 8
                or not isclose(z["delta"], change / 96, abs_tol=1e-12)
            ):
                raise ValueError("changed matched depth groups")
    for name, other in old["arms"].items():
        supplement.verify_change(out["paired"][name], other, x)
    retention_report.routes(out["routing"], trial["counts"]["family"])
    retention_report.verify_numerical(out["numerical"], x["arithmetic"]["counts"])
    current = out["corrected_derivatives"]
    bound = s["corrected_derivatives"]
    supplement.verify_derivatives(current, [e["matched"] for e in bound])
    for new, common, expected in zip(current, x["derivatives"], bound, strict=True):
        if (
            report.select(new, "event", "depth", "matched") != expected
            or new["matched"] == common["matched"]
            or new["event"] != common["event"]
            or new["text_norm"] != common["text_norm"]
        ):
            raise ValueError("wrong corrected gradient panel")
        for z in (new, common):
            if (
                not 0 < z["event_norm"] < float("inf")
                or not 0 < z["text_norm"] < float("inf")
                or not -1 <= z["event_text_cosine"] <= 1
                or not 0 <= z["component_residual"] < float("inf")
                or not isclose(
                    z["event_norm"],
                    z["coherence"] * sum(part["norm"] for part in z["parts"].values()),
                )
                or any(
                    not isfinite(part["projection"])
                    or not isclose(
                        part["projection"], part["dot"] / z["event_norm"] ** 2
                    )
                    for part in z["parts"].values()
                )
            ):
                raise ValueError("inconsistent derivative attribution")


def graphs(data):
    from . import probe_figure, retention_figure

    return dict(
        probes=probe_figure.chart(aggregate("probes"), corrected=data["arm"]),
        retention=retention_figure.graph(
            aggregate("retention"), corrected=data["routing"]
        ),
    )


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--private", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute to close")
            data = collect(managed.history(entries())[2])
    else:
        data = aggregate("repair-probes")
    verify(
        data,
        aggregate("repair-result"),
        aggregate("repair-training"),
        aggregate("probes"),
        aggregate("retention"),
    )
    if not args.private:
        for k, svg in graphs(data).items():
            path = report.FIGURES / f"iii-confluence-repair-{k}.svg"
            if args.write:
                path.write_text(svg)
            if path.read_text() != svg:
                raise ValueError("different corrected diagnostic graph")
    print(
        json.dumps(
            data if args.private else data["arm"]["receipt"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
