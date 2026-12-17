"""Read-only release handoff. Project the first in-band cursor without admitting any work."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import ceil

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import sign
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import Cursor, rate_fraction
from cahokia.iii.snapshots import inspect
from cahokia.iii.batch import period
from scripts.confluence_next import recipe
from scripts.iii_pair.worker import verify_rolls
from . import (
    admission,
    assessment,
    book,
    curriculum,
    custody as c,
    development as dev,
    progress,
    report,
    result,
    trajectory,
)
from .material import END


def horizon(cursor, total, opening):
    """Use the native elementary clock without resetting either local index."""
    cfg = recipe.config()
    cursor.validate(cfg, expected_update=END - opening)
    if cursor.stage != 1 or cursor.in_band(cfg, total) or cursor.next(cfg) != ("text", 11283, 3):
        raise ValueError("not the matched stage-one boundary")
    first, families = [], Counter()
    start = cursor
    forecast = trajectory.band_projection()
    while not cursor.in_band(cfg, total):
        if cursor.update - start.update >= forecast["steps"] or cursor.at_cap(cfg, total):
            raise ValueError("earliest band disagrees with native cadence")
        # At most four entries, ending with the first future procedural batch.
        stream, index, depth = cursor.next(cfg)
        if stream == "event":
            for family, _ in curriculum.placements(index):
                families[family] += 4
        if not first or first[-1]["stream"] != "event":
            first.append(
                dict(update=opening + cursor.update + 1, stream=stream, index=index, depth=depth)
            )
        cursor = cursor.applied(cfg)
    if (
        forecast["update"] != cursor.update + opening
        or forecast["natural"] != cursor.text_steps - start.text_steps
        or forecast["events"] != cursor.event_steps - start.event_steps
        or forecast["targets"] != cursor.text_steps * cfg.training.text_targets
        or sum(families.values()) != forecast["events"] * cfg.training.event_rows
    ):
        raise ValueError("unreconciled extension forecast")
    return dict(**forecast, cursor=vars(cursor), first=first, planned_rows=dict(families))


def handoff(d, x):
    cfg = recipe.config()
    sealed = report.verify(dev.publication(report.NAME))
    measured = progress.verify(dev.publication(progress.NAME))
    state = x["verified"]
    cursor = Cursor(**d["exposure"]["cursor"])
    total = sealed["inputs"]["targets"]
    offset = END - cursor.update
    carry = sealed["exposure"]["remaining"]
    events = cursor.event_steps - cursor.start_event
    remainder = events % period(cfg)
    if (
        not measured["complete"]
        or state != measured["checkpoint"]
        or state != d["standard"]["checkpoint"]
        or d["exposure"]["chain"] != measured["chain"]
        or sealed["lineage"] != measured["run"]
        or d["next"]["fraction"] != rate_fraction(cfg, cursor, total, opening=offset)
        or list(cursor.next(cfg)) != d["next"]["schedule"]
        or carry["rows"] != cfg.training.event_rows * remainder
        or x["verdict"]["composition"]
    ):
        raise ValueError("unmatched continuation source")
    projection = horizon(cursor, total, offset)
    future = x["future"]
    summary = future["summary"]
    if (
        summary["end"] != projection["cursor"]
        or summary["start"] != vars(cursor)
        or summary["first"] != d["next"]
        or summary["decision"] != x["verdict"]
        or summary["carry"] != fingerprint(carry)
        or summary["added_targets"] != projection["more"]
        or {k: v["rows"] for k, v in summary["labels"].items()} != projection["planned_rows"]
        or sum(projection["planned_rows"].values()) != summary["counts"]["rows"]
    ):
        raise ValueError("incorrect prospective schedule")
    rate = measured["charged_rate"]
    return sign(
        dict(
            version="retention-handoff-v1",
            eligible=x["verdict"]["extended"],
            authorization=False,
            composition=False,
            lineage=measured["run"],
            endpoint=state,
            parent=measured["publications"][-2]["state"],
            tensors=d["tensors"],
            chain=measured["chain"],
            decision_record=x["identity"],
            review=d["standard"]["identity"],
            ledger=x["after"]["digest"],
            update=END,
            opening=offset,
            cursor=vars(cursor),
            targets=total,
            period=dict(
                consumed=remainder,
                length=period(cfg),
                rows=carry["rows"],
                digest=fingerprint(carry),
            ),
            superperiod_offset=events % 100,
            next=d["next"],
            projection=projection,
            prepared=dict(
                version=summary["version"],
                evidence=future["receipt"]["evidence"],
                identity=fingerprint(summary),
                slices=summary["slices"],
                validation_seconds=summary["validation_seconds"],
                **{k: summary[k] for k in ("natural", "events", "order", "work", "reserved")},
            ),
            projected_at_2600=ceil(projection["more"] / 2600),
            observed_charged_rate=rate,
            projected_training_seconds=ceil(projection["more"] / rate),
            broad_remaining=x["after"]["broad_remaining_seconds"],
            other_remaining=x["after"]["other_remaining_seconds"],
        )
    )


def confirm(measured, records):
    """Reconcile every signed result, both roll pairs, the pinned tensors and carried exposure."""
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        rows = entries()
        if rows[-1]["finish_utc"] is None or budget(rows)["digest"] != measured["ledger"]:
            raise PermissionError("campaign changed since final verification")
        if result.collect(rows, *records)["identity"] != measured["decision_record"]:
            raise ValueError("different decision record")
        h = book.history(rows)
        x = admission.context(h, admission.inputs())
        candidate, _ = assessment.incoming(x)
        s = candidate.state
        for src in (candidate, x.refs.control):
            verify_rolls(src.directory, src.config, src.run, src.state)
        pin = inspect(
            c.folder() / "pins" / "endpoint",
            candidate.config,
            candidate.run,
            expected=measured["endpoint"],
        )
        if (
            x.trail.pending
            or s != pin
            or s["parent"] != measured["parent"]
            or s["tensors"] != measured["tensors"]
            or s["next"] != measured["next"]
            or candidate.review["identity"] != measured["review"]
            or s["chain"] != measured["chain"]
            or s["progress"]["cursor"] != measured["cursor"]
            or s["progress"]["opening"] != measured["opening"]
            or s["progress"]["validation_seconds"] != measured["prepared"]["validation_seconds"]
            or fingerprint(s["progress"]["period_exposure"]) != measured["period"]["digest"]
        ):
            raise ValueError("different boundary for subsequent work")
        ticket = h.done["verify"]
        proof = admission.check_restore(ticket, book.ticket(ticket), book.evidence(ticket)["data"])
        if (
            proof["loaded"] != measured["endpoint"]
            or proof["proof"] != measured["next"]
            or proof["tensors"] != s["tensors"]
            or entries() != rows
        ):
            raise ValueError("unverified restored state")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--private", action="store_true", help="verify custody under both locks")
    opts = cli.parse_args()
    records = result.inputs()
    x = result.verify(dev.publication(result.NAME), *records)
    measured = handoff(records[0], x)
    if opts.private:
        confirm(measured, records)
    print(json.dumps(measured, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
