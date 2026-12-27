"""One exclusive Assembly worker. Stop requests are honored at optimizer boundaries."""

from collections import Counter
from dataclasses import asdict
import json
import os
import signal
import sys

import mlx.core as mx
from mlx.utils import tree_flatten

from .amendment import admitted, bind, BOUNDARY
from .campaign import session, home, put, GIB
from .checkpoint import Store, checked, exact
from .course import (
    BUDGET_RESERVE,
    RESTART,
    QUALIFY,
    SAVE_STEPS,
    SAVE_SECONDS,
    Course,
    inputs,
    provisional,
    due,
    plan,
    continuation,
    check_continuation,
)
from .journal import Journal
from .language import measure
from .model import Assembly
from .optimize import Hybrid, OWNERS
from .schedule import Cursor
from .training import Stepper, device, memory

HEALTH_INTERVAL = 2048
TERMINAL_RESERVE = 14 * 3600
WAKE = 42
REVIEW = 43
PAUSE = 44


def frozen(model, opt):
    """Keep references to all event weights and moments over an intervening natural step."""
    group = {n: t for n, t in tree_flatten(model.trainable_parameters()) if OWNERS[n] == 3}
    state = dict(tree_flatten(opt.groups[3].state))
    return dict(tree_flatten([group, state]))


def log(**values):
    print(json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False), flush=True)


def publish_health(owner, model, corpus, run, cursor, tick):
    score = measure(model, corpus, tick)
    put(
        home() / "health" / f"{cursor.update}-{owner.id}.json",
        dict(update=cursor.update, job=owner.id, language=score),
    )
    run["last_health"] = cursor.update
    log(update=cursor.update, bpb=score["bpb"], seconds=score["seconds"])


def preflight(owner, model, opt, journal, store, course, run, tick):
    if store.head.exists():
        state = store.restore(model, opt)
        cursor = Cursor(**state["cursor"])
        tail = journal.seek(state)
        recovered = state["run"]
        if recovered["qualified"]:
            decision = checked(home() / "exposure.json")
            if decision["lineage"] != store.lineage or decision["target"] != recovered["target"]:
                raise ValueError("restored schedule changed")
        data = course.prepare(cursor, recovered)
        check_continuation(model, data, state["next"])
        tick()
        log(
            recovered=cursor.update,
            reverified=state["identity"],
            tail=tail,
            next=data.identity if data else None,
        )
        if state["parent"] is None:
            # The very first publication may have been interrupted between copies.
            state = store.save(model, opt, journal, cursor, recovered, state["next"], "origin pair")
        return cursor, recovered, state
    if journal.db.execute("SELECT COUNT(*) FROM work").fetchone()[0]:
        raise ValueError("missing committed head with existing exposure")
    cursor = Cursor()
    if any(store.rolls.iterdir()):
        # Before an origin is committed a crash can only have left an unreferenced stage.
        if any(
            not p.name.startswith(".incoming-") and store.inspect(p.name, deep=False)["update"]
            for p in store.rolls.iterdir()
        ):
            raise ValueError("unreferenced nonzero generation")
        store.quarantine()
    mx.eval(model.state, opt.state)
    next_result = continuation(model, course.prepare(cursor, run))
    tick()
    state = store.save(model, opt, journal, cursor, run, next_result, "origin")
    pair = store.save(model, opt, journal, cursor, run, next_result, "origin pair")
    if store.pair()["files"] != state["files"]:
        raise ValueError("fresh origin copies disagree")
    put(store.root / "origin.json", pair)
    log(origin=pair["identity"], model=pair["files"]["model.safetensors"], next=next_result["work"])
    return cursor, run, pair


def train(owner, post):
    def request_pause(sig, _):
        owner.pause = f"managed {signal.Signals(sig).name}"

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_pause)

    def tick():
        return owner.tick(memory(), training=True)

    host = device()
    owner.tick(growth=5 * GIB, training=True)
    if owner.pause:
        owner.show(state="paused", reason=owner.pause)
        return PAUSE
    corpus, material, schedule = inputs(tick)
    line, validation = admitted(owner, host, corpus, material, schedule, tick)
    course = Course(corpus, schedule, line["capacity"])
    model = Assembly()
    opt = Hybrid(model)
    store = Store(owner, line["identity"])
    stepper = Stepper(model, opt)
    if not store.head.exists():
        raise ValueError("missing committed trajectory")
    with Journal(home(), owner.id) as journal:
        cursor, run, state = preflight(
            owner, model, opt, journal, store, course, provisional(corpus), tick
        )
        started = cursor.update
        last_save = owner.elapsed
        shown = -100
        latest = None

        def status(stage, **extra):
            nonlocal shown
            shown = owner.elapsed
            data = dict(
                state=stage,
                lineage=line["identity"],
                cursor=asdict(cursor),
                applied=cursor.update,
                durable=state["update"],
                generation=state["identity"],
                labels=cursor.labels,
                target=run["target"],
                qualified=run["qualified"],
                latest=latest,
                campaign_stage=run["stage"],
                **extra,
            )
            owner.show(**data)

        def commit(reason):
            nonlocal state, last_save
            begin = owner.elapsed
            status("saving", reason=reason)
            data = course.prepare(cursor, run)
            check = continuation(model, data)
            state = store.save(model, opt, journal, cursor, run, check, reason)
            last_save = owner.elapsed
            status("committed", reason=reason)
            log(
                update=cursor.update,
                durable=state["identity"],
                seconds=last_save - begin,
                reason=reason,
                text=cursor.text,
                events=cursor.events,
                peak=owner.peak,
            )

        run = bind(state, validation, transition=True)
        if "repair" not in state["run"]:
            old = state
            commit("adopt verified grounding treatment")
            if (
                state["parent"] != old["identity"]
                or state["files"] != old["files"]
                or state["journal"] != old["journal"]
                or state["clocks"] != old["clocks"]
                or state["next"]["work"] != old["next"]["work"]
            ):
                raise ValueError("transition changed incoming state")
            bind(state, validation)
        if run["stage"] == "supervised" and not post:
            raise ValueError("supervised reserve required")
        if post and run["stage"] == "pretraining":
            if "pretrained" not in run["reviews"] or course.item(cursor, run) is not None:
                raise ValueError("supervised tuning before endpoint review")
            run["stage"] = "supervised"
            commit("enter supervised tuning")
        log(job=owner.id, pid=os.getpid(), revision=owner.rev, start=started, stage=run["stage"])
        status("training")
        while True:
            tick()
            if owner.left < 100:
                owner.pause = "time reserve"
            if owner.pause:
                if cursor.update != state["update"]:
                    commit(owner.pause)
                status("paused", reason=owner.pause)
                return PAUSE

            name = due(cursor, run)
            if name:
                # A review receipt is consumed only by the committed state it examined.
                record = home() / "reviews" / (name + ".json")
                if record.exists():
                    review = checked(record)
                    if (
                        review["generation"] != state["identity"]
                        or review["lineage"] != store.lineage
                        or review["update"] != cursor.update
                        or review["name"] != name
                    ):
                        raise ValueError("unmatched assessment")
                    if not review["continue_training"]:
                        owner.pause = "review hold"
                        status("paused", reason=owner.pause)
                        return PAUSE
                    run["reviews"].append(name)
                    commit("accepted " + name)
                    if name == "pretrained":
                        status("pretrained")
                        return WAKE
                    continue
                if state["update"] != cursor.update:
                    commit(name + " review")
                status("review due", review=name)
                return REVIEW

            current = course.prepare(cursor, run)
            if current is None:
                if state["update"] != cursor.update:
                    commit("supervised endpoint" if post else "pretraining endpoint")
                status("supervised" if post else "pretrained")
                return 0
            item = current.item
            n = cursor.update + 1
            journal.check(n, current.identity)
            check_inactive = item.stream in ("text", "replay") and (
                n in (1, 9, 17, 33, BOUNDARY.update + 1)
                or n % 4096 == 1
                or (post and cursor.replay < 2)
            )
            before = frozen(model, opt) if check_inactive else None
            measure_update = (
                n <= 2
                or n in (8, 9, 16, 17, QUALIFY, BOUNDARY.update + 1)
                or (item.stream == "event" and cursor.events == BOUNDARY.events)
                or n % 512 == 0
                or (item.stream == "event" and cursor.events % 128 == 0)
            )
            report = stepper.step(current, cursor, run["target"], tick, measure=measure_update)
            if check_inactive:
                exact(frozen(model, opt), before)
                report["inactive_verified"] = True
                del before
            cursor = cursor.advance(item)
            if item.stream == "event" and cursor.events <= 2:
                g = report["gradients"]
                if cursor.events == 1:
                    if g["answer.gain"] <= 0 or g["answer.output"] != 0:
                        raise ArithmeticError("unexpected zero-gain gradients")
                if cursor.events == 2 and g["answer.output"] <= 0:
                    raise ArithmeticError("direct memory projection did not activate")
            report["repair"] = run["repair"]
            journal.append(report)
            totals = Counter(run["totals"])
            totals.update(report["counts"])
            run["totals"] = dict(totals)
            latest = {
                key: report[key]
                for key in (
                    "stream",
                    "loss",
                    "losses",
                    "preclip",
                    "clip",
                    "synchronized",
                    "depth",
                    "context",
                    "clocks",
                    "peak",
                )
            }
            if n <= 17 or n % 128 == 0 or n == started + 1:
                log(update=n, **latest)
            if owner.elapsed - shown >= 10:
                status("training")

            if n == BOUNDARY.update + SAVE_STEPS and not owner.pause:
                commit("grounded continuation restart")
                status("restart")
                return WAKE
            if n == RESTART:
                commit("qualification restart")
                status("restart")
                return WAKE
            if n == QUALIFY and not run["qualified"]:
                status("qualification")
                selection = plan(owner, journal, corpus, line)
                run.update(qualified=True, target=selection["target"])
                publish_health(owner, model, corpus, run, cursor, tick)
                commit("qualified")
                status("qualified")
                log(qualified=selection)
                return WAKE
            if owner.pause:
                continue
            if n - run["last_health"] >= HEALTH_INTERVAL and not due(cursor, run):
                publish_health(owner, model, corpus, run, cursor, tick)
            if n - state["update"] >= SAVE_STEPS or owner.elapsed - last_save >= SAVE_SECONDS:
                commit("periodic")


def main():
    if sys.argv[1:] not in ([], ["--supervised"]):
        raise SystemExit("expected --supervised or no option")
    post = bool(sys.argv[1:])
    with session(
        "supervised" if post else "mixed-training",
        reserve=TERMINAL_RESERVE if post else BUDGET_RESERVE,
    ) as owner:
        return train(owner, post)


if __name__ == "__main__":
    sys.exit(main())
