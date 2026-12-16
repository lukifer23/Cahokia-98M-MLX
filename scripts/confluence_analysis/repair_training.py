"""Release summary from an idle, durable corrected fork, with independent block accounting."""

import argparse
import json
from math import isclose, isfinite
from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.snapshots import inspect
from scripts.iii_confluence_report import summarize
from scripts.iii_pair.worker import verify_rolls
from scripts.confluence_next import admit, recipe
from . import concentration, managed, report, trajectory, training, endpoint

VERSION = "confluence-corrected-training-v1"


def provenance(i):
    plan = managed.ticket(i)
    evidence = managed.evidence(i)
    d = evidence["data"]
    receipt = check(read_json(managed.home() / "receipts" / f"{i}.json"))
    prior = plan["boundary"]
    from_parent = plan["start"] == 25175
    restored = check(
        read_json(managed.home() / "restored" / f"{i}.json"), d["restoration"]
    )
    if (
        restored["decision"] != plan["identity"]
        or restored["ledger"] != i
        or restored["run"] != plan["run"]
        or restored["checkpoint"] != prior["checkpoint"]
        or restored["proof"] != prior["next"]
        or restored["tensors"]
        != (plan["initialization"]["tensors"] if from_parent else prior["tensors"])
        or receipt["result"] != evidence["identity"]
    ):
        raise ValueError("incorrect fresh-process proof")
    return dict(
        ledger=i,
        revision=plan["revision"],
        decision=plan["identity"],
        run=plan["run"],
        job=plan["job"],
        receipt=receipt["identity"],
        result=evidence["identity"],
        seconds=receipt["seconds"],
        peak=d["memory"]["peak"],
        restore=d["restoration"],
        initial=prior["checkpoint"],
        tensors=restored["tensors"],
        loss=prior["next"]["loss"],
        start=plan["start"],
        restore_seconds=d["restore_seconds"],
    )


def collect(done, mat):
    refs, _, archive = endpoint.matched()
    source = refs["parent"]
    cfg = recipe.config()
    run, trail, seal = admit.load_boundary(cfg, source, archive, done)
    admit.check_endpoint(trail, run, cfg, source, done)
    folder = admit.folder()
    state = trail.state
    verify_rolls(folder, cfg, run, state)
    if inspect(folder / "pins" / "endpoint", cfg, run) != state:
        raise ValueError("unmatched immutable checkpoint")
    rows = trail.rows
    if (
        [r["work"] for r in rows] != seal["work"]
        or fingerprint([r["work"] for r in rows if r["stream"] == "text"])
        != mat["natural"]
        or fingerprint(seal["work"]) != mat["schedule"]
        or run["experiment"]["seal"] != mat["material"]
    ):
        raise ValueError("unexpected schedule")
    attempts = []
    for i, plan in sorted(admit.attempts_after(done["seal-repair"])[0].items()):
        record = provenance(i)
        d = managed.evidence(i)["data"]
        if (
            rows[plan["start"] - 25175]["work"] != plan["boundary"]["next"]["work"]
            or d["chain"] != rows[d["applied"] - 25176]["identity"]
        ):
            raise ValueError("unmatched restored work or final journal")
        attempts.append(
            dict(
                record,
                **report.select(
                    d, "applied", "paused", "checkpoint", "chain", "saves", "replayed"
                ),
            )
        )
    matched = trajectory.aligned(8, mat)
    if tuple(matched["repair"]) != rows:
        raise ValueError("gradient journal differs from recovered history")
    movement = [r["update"] for r in rows if "movement" in r]
    if movement != [r["update"] for r in matched["confluence"] if "movement" in r]:
        raise ValueError("different movement samples")
    stats = summarize(rows, sum(r["seconds"] for r in attempts))
    return dict(
        version=VERSION,
        lineage=run["identity"],
        material=mat["material"],
        schedule=mat["schedule"],
        checkpoint=state["identity"],
        previous=state["parent"],
        tensors=state["tensors"],
        chain=state["chain"],
        next_loss=state["next"]["loss"],
        cursor=state["progress"]["cursor"],
        total=state["progress"]["exposure"]["natural"],
        attempts=attempts,
        movement_updates=movement,
        gradients=training.gradients(rows),
        concentration=concentration.summarize(matched),
        **stats,
    )


def verify(data, mat, b):
    trajectory.verify(b, mat)
    base = read_json(report.FIGURES / "iii-confluence-matched.json")
    concentration.verify(data["concentration"], base["gradients"], data["gradients"])
    samples = data["movement_updates"]
    old = base["training"]["relative_event_movement"]
    current = data["relative_event_movement"]
    if (
        samples != [*range(25180, 25229, 12), *range(25372, 28247, 384)]
        or set(current) != set(old) | {"embedding"}
        or current["embedding"]["n"] != len(samples)
        or any(current[k]["n"] != v["n"] for k, v in old.items())
        or any(not isfinite(v["median"]) or v["median"] <= 0 for v in current.values())
    ):
        raise ValueError("different tensor movement samples")
    runs = data["attempts"]
    if (
        data["version"] != VERSION
        or data["lineage"] != b["lineage"]
        or data["material"] != b["material"]
        or data["schedule"] != mat["schedule"]
        or len(b["blocks"]) != 8
        or data["chain"] != b["blocks"][-1]["arms"]["repair"]["chain"]
        or data["updates"] != 3072
        or data["total"] != 106000384
        or tuple(data["cursor"][k] for k in ("stage", "text_steps", "event_steps"))
        != (0, 25879, 2352)
        or runs[0]["ledger"] != mat["qualified"]["repair"]["ledger"]
        or runs[0]["tensors"] != mat["initialization"]["tensors"]
        or runs[0]["initial"] != mat["references"]["parent"]["checkpoint"]
        or runs[-1]["checkpoint"] != data["checkpoint"]
        or runs[-1]["chain"] != data["chain"]
        or runs[-1]["applied"] != 28247
        or runs[-1]["paused"]
        or data["previous"] == data["checkpoint"]
        or not 0 < data["next_loss"] < float("inf")
    ):
        raise ValueError("changed corrected endpoint")
    for j, r in enumerate(runs):
        prior = runs[j - 1] if j else None
        if (
            not 0 < r["peak"] <= 11 * 2**30
            or not 0 < r["restore_seconds"] < r["seconds"]
            or r["run"] != data["lineage"]
            or r["job"] not in admit.TRAIN
            or (
                prior
                and (
                    r["start"] != prior["applied"]
                    or r["initial"] != prior["checkpoint"]
                    or r["ledger"] <= prior["ledger"]
                )
            )
            or not r["saves"]
            or r["saves"][-1][0] != r["applied"]
            or any(t <= 0 for _, t in r["saves"])
        ):
            raise ValueError("different attempt geometry")
    blocks = [x["arms"]["repair"] for x in b["blocks"]]
    counts = data["counts"]
    if (
        counts["natural"] != 11534336
        or any(v != mat["training"][k] for k, v in counts.items() if k != "natural")
        or data["widths"] != [mat["training"][f"length/{i}"] for i in range(1, 7)]
        or any(v != mat["training"]["sign/" + k] for k, v in data["signs"].items())
        or sum(r["seconds"] for r in runs) != data["seconds"]
        or not isclose(sum(x["seconds"] for x in blocks), data["synchronized_seconds"])
        or not isclose(data["seconds"] * data["charged_rate"], 11534336)
        or not isclose(
            data["synchronized_seconds"] * data["synchronized_rate"], 11534336
        )
    ):
        raise ValueError("wrong exposure or charge")
    natural = data["streams"]["text"]["losses"]["natural"]
    if natural["count"] != 11534336 or not isclose(
        natural["nll"], sum(x["natural_nll"] for x in blocks) / 8
    ):
        raise ValueError("inconsistent training loss")
    for key, n in (("text", 2816), ("event", 256)):
        m = data["streams"][key]
        g = data["gradients"][key]
        if (
            m["steps"] != n
            or g["n"] != n
            or m["clipped"] != g["clipped"]
            or g["pre"] != m["global_norm"]
            or g["multiplier"] != m["multiplier"]
            or g["clipped"] != sum(x["clipped"][key] for x in blocks)
            or g["post"]["p90"] > 1.000001
            or not isclose(
                sum(v["mean_squared_share"] for v in g["components"].values()),
                1,
                rel_tol=2e-5,
            )
        ):
            raise ValueError("different clipping statistics")
        if key == "event" and any(
            v["nonzero"] != sum(x["event_nonzero"][k] for x in blocks)
            for k, v in g["components"].items()
        ):
            raise ValueError("different gradient flow")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    mat = read_json(report.FIGURES / "iii-confluence-repair-material.json")
    b = read_json(report.FIGURES / "iii-confluence-repair-blocks.json")
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute to close")
            data = collect(managed.history(entries())[2], mat)
    else:
        data = read_json(report.FIGURES / "iii-confluence-repair-training.json")
    verify(data, mat, b)
    print(
        json.dumps(
            data if args.private else data["checkpoint"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
