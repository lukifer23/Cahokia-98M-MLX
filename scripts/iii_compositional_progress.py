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
        and (r["window"], r["revision"]) == report.executable(r["ledger"])[:2]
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
        and type(t["on_ac"]) is bool
        and (t["on_ac"] or r["ledger"] > report.LAST_AC_TICKET)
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
        and r["memory"]["peak"]
        <= (a["peak"] if a["outcome"] == "completed" else a["sampled_memory"]),
        "observation does not match settled training",
    )


def verify_stops(rows, items):
    """A closed resource stop can leave a longer journal than the last heartbeat."""
    previous = None
    for r in rows:
        i = r["id"]
        require(
            r["job"] == "train"
            and r["outcome"] == "failed"
            and (r["window"], r["source"]) == report.executable(i)[:2]
            and all(
                SHA.fullmatch(r[k])
                for k in ("evidence", "checkpoint", "continuity", "tail_digest", "decision")
            )
            and r["start"] <= r["applied"] <= r["goal"]
            and r["pending"] == r["applied"] - r["durable"] >= 0
            and r["samples"] >= len(r["last_two_swap_mib"]) == 2
            and max(r["last_two_swap_mib"]) <= r["max_swap_mib"]
            and r["swap_growth_mib"] == r["max_swap_mib"] - r["first_swap_mib"]
            and 0 < r["seconds"] <= r["maximum"]
            and 0 < r["sampled_memory"] <= 11 * 2**30
            and all(
                s["applied"] <= r["applied"]
                and s["durable"] <= r["durable"]
                and s["decision"] == r["decision"]
                and s["elapsed"] <= r["seconds"]
                for s in items
                if s["ledger"] == i
            ),
            "unmatched resource stop",
        )
        if "fault" in r or "periodic" in r:
            from scripts import iii_compositional_health as health

            require(
                r["error"] == "LimitExceeded"
                and r.get("fault") == "AC disconnected"
                and "periodic" in r,
                "incorrect power stop",
            )
            prior = r["start"]
            for s in r["periodic"]:
                health.verify(s, health.historical())
                require(prior < s["update"] < r["applied"], "misplaced periodic screen")
                prior = s["update"]
        if (
            i > report.reconstitution.POWER.replay
            and r["start"] == r["goal"] == report.reconstitution.POWER.applied
        ):
            from scripts.iii_compositional_recovery import verify_abandoned

            require("abandoned" in r, "missing interrupted physical journal")
            original = next((x for x in rows if x["id"] == report.reconstitution.POWER.stop), None)
            require(original is not None, "missing original AC stop")
            verify_abandoned(r, original)
        else:
            require("abandoned" not in r, "unexpected physical journal")
        if previous is not None:
            require(i > previous["id"], "out of order stops")
            if i == previous["id"] + 1:
                require(
                    previous["applied"] == r["start"]
                    and previous["checkpoint"] == r["restored"]
                    and previous["decision"] != r["decision"],
                    "incorrect stop boundary or reused decision",
                )
                if r["start"] == r["applied"] and not r["serialized"]:
                    require(
                        all(
                            r[k] == previous[k]
                            for k in (
                                "durable",
                                "checkpoint",
                                "continuity",
                                "pending",
                                "tail_digest",
                            )
                        ),
                        "replay without a save changed the head",
                    )
        later = next((s for s in items if s["ledger"] == i + 1), None)
        if later:
            require(
                later["start"] == r["applied"]
                and later["durable"] > r["applied"]
                and later["decision"] != r["decision"]
                and later["start_utc"] >= r["finish_utc"],
                "observation overlaps failed attempt",
            )
        previous = r


def stopped_rows(ids):
    """Recover only the digests, clocks and counts from closed guard stops while idle."""
    from cahokia.campaign import artifact_home
    from cahokia.iii.accounting import entries, exclusive
    from cahokia.iii.admission import run_path

    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        ledger = entries()
        require(all(t["finish_utc"] for t in ledger), "busy campaign")
        policy.history(ledger)
        index = {t["id"]: t for t in ledger}
        jobs = [report.item(index[i]) for i in ids]
        require(entries() == ledger, "ledger changed")
        return jobs


def verify_chronology(items):
    """A new process has a fresh decision and clock. A rotation may only advance."""
    for section in ("recovery", "power"):
        recovery = report.published(section)["accounting"]
        after = recovery["tail"] + 1
        head = recovery["attempts"][-1]
        for r in items:
            if r["ledger"] == after:
                require(
                    r["start"] == head["durable"] == head["applied"]
                    and r["start_utc"] >= head["finish_utc"]
                    and isclose(r["clock"]["spent"] - r["row_seconds"], recovery["charged"])
                    and r["checkpoint"] != head["checkpoint"]
                    and r["decision"] != head["decision"],
                    "different opening after physical recovery",
                )
    for a, b in zip(items, items[1:]):
        require(
            a["applied"] < b["applied"]
            and a["utc"] < b["utc"]
            and a["ledger"] <= b["ledger"]
            and a["durable"] <= b["durable"]
            and (a["durable"] == b["durable"]) == (a["checkpoint"] == b["checkpoint"])
            and a["clock"]["spent"] <= b["clock"]["spent"]
            and (a["blocks"] != b["blocks"] or a["rate"] == b["rate"]),
            "nonmonotone observations or inconsistent saved state or speed",
        )
        if a["ledger"] == b["ledger"]:
            require(
                all(a[k] == b[k] for k in ("decision", "start", "start_utc", "end"))
                and a["elapsed"] < b["elapsed"]
                and a["row_seconds"] <= b["row_seconds"]
                and isclose(
                    a["clock"]["spent"] - a["row_seconds"], b["clock"]["spent"] - b["row_seconds"]
                ),
                "changed training decision or charge within a row",
            )
        else:
            require(
                a["decision"] != b["decision"]
                and a["applied"] <= b["start"]
                and a["utc"] < b["start_utc"],
                "overlapping tickets or repeated decision",
            )


def verify_series(record):
    check(record)
    items = record["observations"]
    reference = report.public("material")["data"]["reference"]["rate"]
    require(
        record["version"] == "compositional-status-v1"
        and record["stage"] == "progress"
        and items
        and all(verify(s)["reference"] == reference for s in items),
        "invalid reference or observation order",
    )
    verify_chronology(items)
    verify_stops(record.get("stops", []), items)
    return record


def series(states, stops=()):
    return verify_series(
        sign(
            dict(
                stage="progress",
                version="compositional-status-v1",
                observations=[sample(s) for s in states],
                **({"stops": list(stops)} if stops else {}),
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
    cli.add_argument(
        "--stopped",
        nargs="+",
        type=int,
        help="read closed resource stops by row number under both locks",
    )
    args = cli.parse_args()
    if args.stopped and not args.saved:
        cli.error("--stopped requires --saved observations")
    if args.saved:
        stops = stopped_rows(args.stopped) if args.stopped else public().get("stops", [])
        data = series((read_json(p) for p in args.saved), stops)
    else:
        data = public()
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
