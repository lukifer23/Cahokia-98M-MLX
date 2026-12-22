"""Dated observations of training. Read only archived status, never a live journal."""

import argparse
from datetime import UTC, datetime
import json
from math import isclose, isfinite
from pathlib import Path

from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.config import fingerprint
from scripts import iii_compositional_report as report
from scripts.compositional import policy
from scripts.deliberation import runtime, spec
from scripts.iii_compositional_report import require, select


def position(update):
    """One event at offset 6 in each ten applications after the fork."""
    k = update - spec.BASE
    events = (k + 4) // 10
    require(0 <= k <= spec.END - spec.BASE, "outside III.3")
    data = vars(spec.START)
    return spec.Cursor(
        **dict(
            data,
            text_steps=spec.START.text_steps + k - events,
            event_steps=spec.START.event_steps + events,
        )
    )


def targets(update):
    return position(update).text_steps * 4096


def sample(state):
    w = check(state["worker"])
    row = state["latest"]
    require(
        state["registered"]
        and not state["closed"]
        and state["open_rows"] == [w["ledger"]]
        and state["compute_lock_held"]
        and state["worker_lock_held"]
        and state["job"] == "train"
        and state["decision"] == w["decision"]
        and row["id"] == w["ledger"]
        and row["finish_utc"] is None
        and state["window"] == w["window"]
        and w["approved_by"] == policy.DELEGATE
        and w["phase"] == "training"
        and w["pid"] > 0
        and position(w["applied"]) == spec.Cursor(**w["cursor"])
        and list(position(w["applied"]).next(spec.config())) == w["next"],
        "wrong observation or cursor",
    )
    now = state["deadline"] - state["clock"]["elapsed_left"]
    return sign(
        dict(
            status=fingerprint(state),
            worker=w["identity"],
            utc=datetime.fromtimestamp(now, UTC).isoformat(),
            **select(state, "run", "window", "revision", "start", "end", "deadline", "clock"),
            **select(
                w,
                "ledger",
                "decision",
                "applied",
                "durable",
                "natural",
                "checkpoint",
                "journal",
                "reference",
                "rate",
                "elapsed",
                "blocks",
                "stream",
                "loss",
                "gradient_norm",
                "clip_multiplier",
            ),
            start_utc=row["start_utc"],
            row_seconds=row["seconds"],
            saved_natural=targets(w["durable"]),
            next=w["next"],
            memory=select(w["memory"], "active", "peak", "cache"),
            resources=select(
                w["reading"],
                "thermal_warning",
                "cpu_speed_limit",
                "on_ac",
                "free_disk_gib",
                "memory_free_percent",
                "swap_used_mib",
            ),
        )
    )


def verify(r):
    check(r)
    clock = r["clock"]
    n = r["applied"]
    instant = datetime.fromisoformat(r["utc"]).timestamp()
    beginning = datetime.fromisoformat(r["start_utc"]).timestamp()
    m, t = r["memory"], r["resources"]
    require(
        r["run"] == report.LINEAGE
        and r["window"] == report.WINDOW
        and r["revision"] == report.REVISION
        and r["deadline"] == policy.DEADLINE
        and policy.RECEIVED < beginning <= instant < policy.DEADLINE
        and abs(instant + clock["elapsed_left"] - policy.DEADLINE) < 1e-5
        and isclose(clock["spent"] + clock["interrupted_reserve"] + clock["left"], policy.ACTIVE)
        and clock["interrupted_reserve"] == 15
        and clock["spent"] >= r["row_seconds"] > 0
        and 0 < r["elapsed"] <= instant - beginning + 2
        and policy.COVER <= r["start"] < r["durable"] <= n < r["end"] <= spec.END
        and r["end"] in policy.SLICES
        and r["natural"] == targets(n)
        and r["saved_natural"] == targets(r["durable"])
        and r["next"] == list(position(n).next(spec.config()))
        and r["stream"] == position(n - 1).next(spec.config())[0]
        and r["blocks"] == (n - spec.BASE) // runtime.BLOCK
        and all(
            SHA.fullmatch(r[k]) for k in ("checkpoint", "decision", "journal", "status", "worker")
        )
        and (
            (r["blocks"] == 0 and r["rate"] is None)
            or (r["blocks"] > 0 and r["rate"] is not None and 0 < r["rate"] < float("inf"))
        )
        and r["reference"] > 0
        and isfinite(r["loss"])
        and r["loss"] >= 0
        and 0 < r["gradient_norm"] < float("inf")
        and r["clip_multiplier"] == min(1.0, spec.config().training.clip_norm / r["gradient_norm"])
        and 0 < m["active"] <= m["peak"] <= 11 * 2**30
        and 0 <= m["cache"] <= 11 * 2**30
        and t["on_ac"]
        and t["free_disk_gib"] >= 17
        and 0 <= t["memory_free_percent"] <= 100
        and t["swap_used_mib"] >= 0,
        "inconsistent dated observation",
    )
    return r


def reconcile(sample, training):
    """Close the loop with the signed journal and publication chain after the ticket ends."""
    r = verify(sample)
    t = training["data"]
    a = next(a for a in training["accounting"]["attempts"] if a["id"] == r["ledger"])
    rate = t["blocks"][r["blocks"] - 1]["rate"] if r["blocks"] else None
    save = next(s for s in t["publications"] if s["update"] == r["durable"])
    require(
        r["decision"] == a["decision"]
        and r["checkpoint"] == save["state"]
        and r["reference"] == t["reference"]
        and r["rate"] == rate
        and a["start_utc"] == r["start_utc"]
        and a["start"] == r["start"]
        and a["goal"] == r["end"]
        and r["applied"] <= a["applied"]
        and r["elapsed"] <= a["seconds"]
        and r["memory"]["peak"] <= a["peak"],
        "observation does not match settled training",
    )


def verify_series(record):
    check(record)
    items = record["observations"]
    reference = report.public("material")["data"]["reference"]["rate"]
    require(
        record["version"] == "compositional-status-v1"
        and record["stage"] == "progress"
        and items
        and all(
            a["applied"] < b["applied"] and a["utc"] < b["utc"] for a, b in zip(items, items[1:])
        )
        and all(verify(s)["reference"] == reference for s in items),
        "invalid reference or observation order",
    )
    return record


def series(states):
    return verify_series(
        sign(
            dict(
                stage="progress",
                version="compositional-status-v1",
                observations=[sample(s) for s in states],
            )
        )
    )


def public():
    return verify_series(
        check(
            read_json(report.FIGURES / "iii-compositional-progress.json"),
            report.PUBLISHED["progress"],
        )
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--saved", nargs="+", type=Path, help="ordered private snapshots from status")
    args = cli.parse_args()
    data = series(read_json(p) for p in args.saved) if args.saved else public()
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
