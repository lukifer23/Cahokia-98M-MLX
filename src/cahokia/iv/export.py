"""Final journal reconciliation and clean-process verification of the private model."""

from collections import Counter
from dataclasses import asdict
import math

from . import instruction
from .amendment import admitted, bind, BOUNDARY
from .campaign import home, session, put, file_hash
from .checkpoint import Store, checked, publish
from .course import Course, inputs
from .delivery import clean_process
from .journal import Journal
from .schedule import Cursor, phases
from .serve import verify


def reconcile(owner, state, line, corpus, schedule):
    course = Course(corpus, schedule, line["capacity"])
    run = state["run"]
    target = run["target"]
    cursor = Cursor(**state["cursor"])
    if (
        cursor.text != target
        or cursor.instruction != len(schedule["units"])
        or cursor.replay != math.ceil(cursor.instruction / instruction.STEPS)
        or cursor.events != sum(phases(target)) + cursor.replay
        or state["next"] is not None
    ):
        raise ValueError("incomplete exposure")
    totals = Counter()
    streams = Counter()
    clocks = cursor.clocks
    applications = reexecutions = 0
    with Journal(home(), owner.id) as journal:
        if journal.seek(state):
            raise ValueError("unaccounted tail")
        for r in journal.history():
            if applications % 256 == 0:
                owner.tick()
                owner.show(
                    state="final reconciliation", audited=applications, durable=cursor.update
                )
            delta = [1, 1, 1, int(r["stream"] in ("event", "instruction"))]
            if (
                r["clocks"] != clocks
                or not math.isfinite(r["loss"])
                or not 0 < r["preclip"] < math.inf
            ):
                raise ValueError("invalid optimization history")
            clocks = [a - b for a, b in zip(clocks, delta, strict=True)]
            totals.update(r["counts"])
            streams[r["stream"]] += 1
            reexecutions += int("reexecuted" in r)
            applications += 1
        # Check data identity independently of stored row metadata. Visit the checked
        # chain backwards to avoid materializing every gradient record in RAM.
        pos = cursor
        for r in journal.history():
            fields = asdict(pos)
            name = {"event": "events"}.get(r["stream"], r["stream"])
            fields[name] -= 1
            pos = Cursor(**fields)
            stage = "pretraining" if pos.update < target + sum(phases(target)) else "supervised"
            change = run["repair"] if pos.update >= BOUNDARY.update else None
            if r.get("repair") != change:
                raise ValueError("unexpected treatment at update")
            expected = course.prepare(pos, dict(target=target, stage=stage, repair=change))
            if expected.identity != r["work"] or pos.advance(expected.item).clocks != r["clocks"]:
                raise ValueError("changed work order")
            if pos.update % 128 == 0:
                owner.tick()
        if (
            pos != Cursor()
            or totals != run["totals"]
            or clocks != [0] * 4
            or applications != cursor.update
        ):
            raise ValueError("unreconciled trajectory")
        total_attempts = journal.db.execute("SELECT COUNT(*) FROM work").fetchone()[0]
    return dict(
        applications=applications,
        attempts=total_attempts,
        abandoned=total_attempts - applications,
        committed_reexecutions=reexecutions,
        streams=dict(streams),
        totals=totals,
        labels=cursor.labels,
    )


def finish(owner):
    from .training import device

    corpus, material, schedule = inputs(owner.tick)
    line, validation = admitted(owner, device(), corpus, material, schedule, owner.tick)
    final = checked(home() / "reviews" / "final.json")
    store = Store(owner, line["identity"])
    state = store.pair()
    bind(state, validation)
    if state["identity"] != final["generation"]:
        raise ValueError("wrong endpoint")
    folder = home() / "exports" / "supervised"
    meta = verify(folder)
    if meta["identity"] != final["results"]["export"] or meta["generation"] != state["identity"]:
        raise ValueError("unmatched export")
    if (
        line["instruction"] != schedule["identity"]
        or line["material"] != material["identity"]
        or line["corpus"] != corpus.receipt["identity"]
    ):
        raise ValueError("unmatched lineage inputs")
    for name in ("opening", "main", "late", "pretrained", "final"):
        prior = checked(home() / "reviews" / (name + ".json"))
        if prior["lineage"] != line["identity"] or prior["raw"] != file_hash(
            home() / "reviews" / (name + ".private.json"), owner.tick
        ):
            raise ValueError("unmatched private evidence")
    exposure = reconcile(owner, state, line, corpus, schedule)
    check = clean_process(owner, folder)
    raw = home() / "export-test.private.json"
    put(raw, check)
    receipt = publish(
        home() / "delivered.json",
        dict(
            lineage=line["identity"],
            review=final["identity"],
            validation=validation["identity"],
            revision=owner.rev,
            generation=state["identity"],
            exposure=exposure,
            export=meta["identity"],
            process_check=file_hash(raw),
        ),
    )
    owner.show(state="delivered", durable=state["update"], receipt=receipt["identity"])


if __name__ == "__main__":
    with session("export-validation") as owner:
        finish(owner)
