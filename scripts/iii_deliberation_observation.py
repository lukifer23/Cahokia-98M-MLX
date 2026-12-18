"""One dated, status-only observation. Never read an open training journal."""

import argparse
from datetime import datetime, timezone
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.config import fingerprint
from scripts import iii_deliberation_report as core
from scripts.deliberation import runtime, spec

NAME = "iii-deliberation-observation"
ARCHIVE = "260d93228674db6740b3927e1550aeeb22f54fc4852f7e1feecdd5fadb7a65d2"
DECISION = "f30623aee97045eee4b40c447453f5adf400aeebf2523f26e6be845ca6c77c1a"


def collect(archive):
    s = archive["status"]
    w = check(s["worker"])
    row = s["latest"]
    if (
        fingerprint(archive) != ARCHIVE
        or not s["registered"]
        or s["closed"]
        or s["open_rows"] != [row["id"]]
        or row["id"] != w["ledger"]
        or row["finish_utc"] is not None
        or s["job"] != "train"
        or not s["worker_lock_held"]
        or not s["compute_lock_held"]
        or archive["reports"][-1] != w
    ):
        raise ValueError("wrong worker, locks or archive")
    rates = []
    for i, v in enumerate(archive["reports"], 1):
        if (
            check(v)["phase"] != "training"
            or v["ledger"] != w["ledger"]
            or v["decision"] != w["decision"]
            or v["reference"] != w["reference"]
            or i != v["blocks"]
            or (v["applied"] - spec.BASE) // runtime.BLOCK != i
        ):
            raise ValueError("unmatched timing observation")
        rates.append(v["rate"])
    instant = s["deadline"] - s["clock"]["elapsed_left"]
    return sign(
        dict(
            version=NAME,
            archive=ARCHIVE,
            sampled=datetime.fromtimestamp(instant, timezone.utc).isoformat(),
            **core.fields(s, "candidate window revision start end deadline"),
            **core.fields(
                w,
                "ledger decision journal applied durable checkpoint natural elapsed blocks reference",
            ),
            worker=w["identity"],
            row_seconds=row["seconds"],
            clock=core.fields(s["clock"], "spent left elapsed_left interrupted_reserve"),
            cursor=core.fields(w["cursor"], "stage text_steps event_steps start_text start_event"),
            memory=core.fields(w["memory"], "active peak cache"),
            resources=core.fields(w["reading"], core.TELEMETRY),
            rates=rates,
            median=median(rates),
        )
    )


def verify(record):
    z = check(record)
    q = core.public("qualification")
    incoming = core.public("preparation")
    k = z["applied"] - spec.BASE
    n = (spec.START.local + k) // 10 - spec.START.local // 10
    clock = z["clock"]
    spent = sum(
        core.public(label)["attempt"]["charged"]
        for label in ("preparation", "baseline", "migration")
    )
    if (
        z["version"] != NAME
        or z["archive"] != ARCHIVE
        or z["decision"] != DECISION
        or z["candidate"] != q["run"]
        or z["window"] != core.WINDOW
        or z["revision"] != core.REVISION
        or z["start"] != q["through"]
        or z["end"] != spec.BASE + 13600
        or z["deadline"] != spec.DEADLINE
        or z["ledger"] != q["attempts"][-1]["ledger"] + 1
        or not z["start"] < z["durable"] <= z["applied"] < z["end"]
        or z["cursor"]
        != dict(
            vars(spec.START),
            text_steps=spec.START.text_steps + k - n,
            event_steps=spec.START.event_steps + n,
        )
        or not z["natural"] == z["cursor"]["text_steps"] * 4096 >= 200000000
        or not all(SHA.fullmatch(z[t]) for t in ("worker", "checkpoint", "journal"))
        or not z["blocks"] == k // runtime.BLOCK == len(z["rates"])
        or z["reference"] != incoming["rate"]["rate"]
        or not all(0 < r < float("inf") for r in z["rates"])
        or z["median"] != median(z["rates"])
        or not z["resources"]["on_ac"]
        or not 0 < z["memory"]["peak"] <= 11 * 2**30
        or clock["interrupted_reserve"] != 15
        or not isclose(clock["spent"], spent + q["charged"] + z["row_seconds"])
        or not isclose(clock["spent"] + clock["left"] + 15, spec.ACTIVE)
        or not isclose(
            spec.DEADLINE - datetime.fromisoformat(z["sampled"]).timestamp(),
            clock["elapsed_left"],
            rel_tol=0,
            abs_tol=1e-6,
        )
        or not isfinite(z["elapsed"])
        or not 0 < z["row_seconds"] <= z["elapsed"]
    ):
        raise ValueError("inconsistent observation")
    return check(z, "7797c30356d84e8475d422e887e0e7277a3393dff4e5d7b2d4f0a874614e3667")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--saved", type=Path, help="The dated, private archive of status and signed timing reports"
    )
    a = p.parse_args()
    data = collect(read_json(a.saved)) if a.saved else read_json(core.FIGURES / f"{NAME}.json")
    print(json.dumps(verify(data), sort_keys=True, indent=2, allow_nan=False))
