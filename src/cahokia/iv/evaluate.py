"""Review a verified, committed generation in a separate Metal process."""

from dataclasses import asdict
import signal
import sys

import mlx.core as mx

from .assessment import assess, calibrate, comparison, panel, practical
from .campaign import home, session, put, read, file_hash
from .checkpoint import Store, checked, publish
from .amendment import admitted, bind
from .course import inputs, Course, due, check_continuation
from .delivery import assemble, pin
from .inference import Runtime
from .journal import Journal
from .language import measure
from .material import unpack_case
from .model import Assembly
from .optimize import Hybrid
from .schedule import Cursor
from .training import device, memory

REVIEWS = ("opening", "main", "late", "pretrained", "final")


def goals(primary, reader, familiar):
    def rule(x, minimum):
        return x["rate"] is not None and x["rate"] >= minimum

    return dict(
        strict=rule(primary["strict"], 0.60),
        retrieval=rule(primary["clean_retrieval"], 0.80),
        false_calls=primary["false_calls"]["rate"] <= 0.02,
        reading=rule(reader["verified"]["faithful"], 0.99),
        edits=rule(familiar["retention"]["revision"], 0.95),
        register=rule(familiar["retention"]["register"], 0.95),
    )


def evaluate(owner, name):
    final = name == "final"
    endpoint = final or name == "pretrained"

    def stop(sig, _):
        owner.pause = f"managed {signal.Signals(sig).name}"

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def tick():
        if owner.tick(memory(), training=True, margin=60):
            raise InterruptedError(owner.pause)

    host = device()
    corpus, material, schedule = inputs(tick)
    line, validation = admitted(owner, host, corpus, material, schedule, tick)
    model = Assembly()
    opt = Hybrid(model)
    store = Store(owner, line["identity"])
    state = store.restore(model, opt)
    cursor = Cursor(**state["cursor"])
    with Journal(home(), owner.id) as journal:
        if journal.seek(state):
            raise ValueError("review with unreconciled application tail")
    run = bind(state, validation)
    next_data = Course(corpus, schedule, line["capacity"]).prepare(cursor, run)
    check_continuation(model, next_data, state["next"])
    if final:
        if (
            run["stage"] != "supervised"
            or next_data is not None
            or cursor.instruction != len(schedule["units"])
        ):
            raise ValueError("unfinished supervised tuning")
    elif due(cursor, run) != name:
        raise ValueError("unscheduled review")
    path = home() / "reviews" / (name + ".json")
    if path.exists():
        record = checked(path)
        if record["generation"] != state["identity"]:
            raise ValueError("different reviewed generation")
        return record
    del opt
    mx.clear_cache()
    model.eval()
    runtime = Runtime(model, corpus.tokenizer, tick=tick)

    def progress(stage):
        tick()
        owner.show(
            state="assessment",
            review=name,
            stage=stage,
            durable=cursor.update,
            labels=cursor.labels,
            generation=state["identity"],
        )
        print(name, stage, round(owner.elapsed, 2), flush=True)

    progress("gate calibration")
    policy = calibrate(runtime, panel("calibrate"))
    progress("held-out bytes")
    language = measure(model, corpus, tick, steps=64 if endpoint else 12, context=1024)
    private = {}
    public = {}
    for split in ("dev", "blind") if final else ("dev",):
        progress(split)
        n = None if endpoint or name == "main" else 64
        result, raw = assess(
            runtime,
            panel(split, n),
            policy,
            full=endpoint,
            controls=endpoint or name in ("main", "late"),
        )
        public[split] = result
        private[split] = raw
    if endpoint:
        progress("familiar retention")
        groups = checked(home() / "familiar.json")["groups"]
        retained = [
            (i, j, unpack_case(row))
            for i, group in enumerate(groups)
            for j, row in enumerate(group)
        ]
        familiar, private["familiar"] = assess(runtime, retained, policy)
        public["familiar"] = familiar["autonomous"]
        progress("practical generation")
        public["practical"], private["practical"] = practical(runtime, policy)
        if final:
            progress("blind language")
            public["blind_language"] = measure(model, corpus, tick, split="blind", steps=64)
            blind = public["blind"]
            public["goals"] = goals(blind["autonomous"], blind["reader"], public["familiar"])
            prior = checked(home() / "reviews" / "pretrained.json")
            data = home() / "reviews" / "pretrained.private.json"
            if file_hash(data, tick) != prior["raw"]:
                raise ValueError("pretraining comparison changed")
            base = read(data)
            public["supervised_changes"] = comparison(
                base["dev"]["scores"], private["dev"]["scores"]
            )
        progress("private model")
        pin(owner, store, state, "supervised" if final else "pretrained")
        meta = assemble(owner, store, state, "supervised" if final else "pretrained", policy)
        public["export"] = meta["identity"]
    # The sole scientific continuation screen requires joint, material failure.
    # Poor opening semantic accuracy alone never stops the trajectory.
    accept = True
    if name == "main":
        initial = checked(home() / "engineering.json")["initial"]["bpb"]
        dev = public["dev"]
        accept = not (
            language["bpb"] >= initial * 0.98
            and dev["autonomous"]["strict"]["count"] == 0
            and dev["reader"]["verified"]["faithful"]["rate"] < 0.05
        )
    progress("publish")
    rawpath = path.with_suffix(".private.json")
    put(rawpath, private)
    body = dict(
        name=name,
        job=owner.id,
        generation=state["identity"],
        lineage=line["identity"],
        repair=run["repair"],
        validation=validation["identity"],
        revision=owner.rev,
        update=cursor.update,
        cursor=asdict(cursor),
        policy=policy,
        language=language,
        results=public,
        continue_training=accept and not final,
        raw=file_hash(rawpath, tick),
        seconds=owner.elapsed,
        peak=owner.peak,
    )
    if store.refs()[0] != state["identity"]:
        raise ValueError("changed review generation")
    record = publish(path, body)
    owner.show(state="reviewed", review=name, durable=cursor.update, receipt=record["identity"])
    return record


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in REVIEWS:
        raise SystemExit("expected scheduled review")
    name = sys.argv[1]
    with session("review-" + name, reserve=1800 if name == "final" else 26 * 3600) as owner:
        evaluate(owner, name)
