"""Publish a fixed status observation without reading an open journal or projecting a result."""

import argparse
from datetime import datetime, timezone
import json
from math import isclose
from pathlib import Path

from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import Cursor
from scripts import iii_binding_qualification as qual, iii_binding_report as pause
from scripts.iii_extension_report import select
from scripts.confluence_next import elementary, recipe
from scripts.retention.development import publication

NAME = "iii-binding-status"
OBSERVATION = "760c154f5d60aa7996d39ad4b6e0c8de75c42a6564bf5dfd97950aa780609ad8"


def collect(observed):
    """Use the archived output of status. The worker and ledger have distinct sample times."""
    w = check(observed["worker"])
    if (
        fingerprint(observed) != OBSERVATION
        or observed["closed"]
        or not observed["registered"]
        or observed["open_rows"] != [w["ledger"]]
        or not observed["worker_lock_held"]
        or not observed["compute_lock_held"]
        or observed["job"] != "train"
        or observed["latest"]["finish_utc"] is not None
        or observed["latest"]["id"] != w["ledger"]
        or w["phase"] != "training"
    ):
        raise ValueError("different active observation")
    clock = observed["clock"]
    instant = observed["deadline"] - clock["elapsed_left"]
    return sign(
        dict(
            version=NAME,
            observation=OBSERVATION,
            sampled=datetime.fromtimestamp(instant, timezone.utc).isoformat(),
            worker=w["identity"],
            **select(observed, "window", "candidate", "revision", "start", "end", "deadline"),
            **select(
                w,
                "ledger",
                "decision",
                "journal",
                "applied",
                "durable",
                "checkpoint",
                "natural",
                "rate",
            ),
            cursor=select(
                w["cursor"], "text_steps", "event_steps", "stage", "start_text", "start_event"
            ),
            memory=select(w["memory"], "active", "cache", "peak"),
            resources=select(
                w["reading"],
                "on_ac",
                "memory_free_percent",
                "thermal_warning",
                "swap_used_mib",
                "free_disk_gib",
            ),
            clock=select(clock, "spent", "left", "interrupted_reserve", "elapsed_left"),
            row_seconds=observed["latest"]["seconds"],
            block_end=w["applied"] - (w["applied"] - elementary.BASE) % elementary.BLOCK,
        )
    )


def verify(record):
    x = check(record, "7e40ef89c1fed692e014698ad0f80e2d49036903bc046fee261e14dad4b668f7")
    qualified = qual.verify(publication(qual.NAME))
    before = pause.verify(publication(pause.NAME))
    start = Cursor(**before["material"]["start"])
    end = Cursor(**x["cursor"]).validate(recipe.config())
    n = x["applied"] - 40783
    events = (start.local + n) // 10 - start.local // 10
    clock = x["clock"]
    if (
        x["version"] != NAME
        or x["observation"] != OBSERVATION
        or x["candidate"] != pause.LINEAGE
        or x["window"] != pause.WINDOW
        or x["revision"] != pause.SOURCE
        or x["ledger"] != qualified["budget"]["tail"] + 1
        or x["start"] != qualified["update"]
        or x["end"] != 52783
        or x["deadline"] != before["deadline"]
        or not x["start"] < x["durable"] <= x["applied"] < x["end"]
        or x["block_end"] != x["applied"] - (x["applied"] - elementary.BASE) % elementary.BLOCK
        or x["cursor"]
        != dict(
            vars(start),
            text_steps=start.text_steps + n - events,
            event_steps=start.event_steps + events,
        )
        or x["natural"] != end.text_steps * 4096
        or any(not SHA.fullmatch(x[k]) for k in ("worker", "checkpoint", "decision", "journal"))
        or not 0 < x["rate"] < float("inf")
        or clock["interrupted_reserve"] != 15
        or not isclose(
            clock["spent"],
            sum(r["charged"] for r in before["attempts"])
            + qualified["attempt"]["charged"]
            + x["row_seconds"],
        )
        or not isclose(clock["spent"] + clock["left"] + 15, before["active"])
        or not isclose(
            x["deadline"] - datetime.fromisoformat(x["sampled"]).timestamp(),
            clock["elapsed_left"],
            abs_tol=1e-6,
            rel_tol=0,
        )
    ):
        raise ValueError("inconsistent historical sample")
    return x


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--saved", type=Path, help="private archived status from December 17 at 23:12:52 UTC"
    )
    args = cli.parse_args()
    value = collect(read_json(args.saved)) if args.saved else publication(NAME)
    print(json.dumps(verify(value), sort_keys=True, indent=2, allow_nan=False))
