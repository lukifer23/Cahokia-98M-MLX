"""Frozen treatment streams and optimizer-boundary reconciliation, without MLX."""

from collections import Counter
from dataclasses import asdict, replace

from cahokia.iii.artifacts import check, sign
from cahokia.iii.batch import event_batch
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import history, receipts
from cahokia.iii.schedule import rate_fraction
from cahokia.iii.state import opening_batch, verify_boundary
from scripts.iii_foundation.__main__ import cue
from scripts.iii_foundation.binding import panel
from scripts.iii_foundation.curriculum import audit, example_id, matched_batches

ARMS = ("control", "paired")
BASE = 25175
STEPS = 3072
END = BASE + STEPS
SCHEDULE = "8953a197d782141395d1fe30dffa4d42665e20ab17dff7eb5fc37f8f37abfaa4"
EVENTS = {
    "control": "37bf427b7a6026077b96975fdf3360d9594cb201b1dfc72140238e74325fea33",
    "paired": "6034f8ae196c81fd3e8e8f8a96e2fbd8f5493b15c4b5b4e34ba05f5568c35179",
}


def prior_contexts(cfg, tok, engine, home, parent, run, guard):
    paths, committed, _, attempted = history(home, parent, run)
    if attempted != len(committed):
        raise ValueError("unresolved production exposure")
    used = set()
    cues = Counter()
    opening = opening_batch(cfg, tok, engine)
    index = 0
    for path in paths:
        for row in receipts(path):
            if row["stream"] != "event":
                continue
            if index % 64 == 0:
                guard()
            fresh = row["update"] > parent["progress"]["opening"]
            batch = event_batch(cfg, tok, engine, 0, index) if fresh else opening
            if row["work"] != batch.identity or row["exposure"] != dict(batch.exposure()):
                raise ValueError("wrong consumed event")
            for ex in batch.examples:
                used.add(example_id(ex))
                if fresh and ex.decision >= 0:
                    cues["n"] += 1
                    cues["required"] += ex.event.required
                    cues["matched"] += cue(ex.event.text) == ex.event.required
            index += fresh
    if index != 2096:
        raise ValueError("wrong event origin")
    return used, dict(cues)


def freeze(cfg, corpus, engine, home, parent, run, guard):
    tok = corpus.tokenizer
    used, cues = prior_contexts(cfg, tok, engine, home, parent, run, guard)
    forbidden = {fingerprint(e.text) for _, p in panel(cfg, tok, engine) for e in p.events}
    progress = verify_boundary(cfg, run, parent)
    total = run["targets"]
    cursor = progress.cursor
    info = audit(
        cfg, tok, engine, cursor, total, progress.opening, consumed=used, forbidden=forbidden
    )
    if (
        info["schedule"] != SCHEDULE
        or info["updates"] != STEPS
        or any(info["arms"][arm]["work"] != EVENTS[arm] for arm in ARMS)
    ):
        raise ValueError("treatment differs from preregistered exposure")
    n = cfg.training.text_targets
    order = []
    for update in range(BASE + 1, END + 1):
        if update % 32 == 0:
            guard()
        stream, index, depth = cursor.next(cfg)
        fraction = rate_fraction(cfg, cursor, total, opening=progress.opening)
        if stream == "text":
            digest = fingerprint([depth, *corpus.batch(index * n, n, cfg.training.context)])
            work = [digest, digest]
            exposures = [dict(natural=n)] * 2
        else:
            pair = matched_batches(cfg, tok, engine, index)
            work = [x.identity for x in pair]
            exposures = [dict(x.exposure()) for x in pair]
        order.append(
            dict(
                update=update,
                stream=stream,
                index=index,
                depth=depth,
                lr_fraction=fraction,
                work=work,
                exposure=exposures,
            )
        )
        cursor = cursor.applied(cfg)
    if asdict(cursor) != info["end"] or order[0]["work"] != [parent["next"]["work"]] * 2:
        raise ValueError("wrong first work or endpoint")
    plan = sign(
        dict(
            parent=parent["identity"],
            cues=cues,
            audit=info,
            order=order,
            natural=fingerprint([r["work"][0] for r in order if r["stream"] == "text"]),
        )
    )
    validate(plan)
    return plan


def validate(plan):
    rows = check(plan)["order"]
    if len(rows) != STEPS or [r["update"] for r in rows] != list(range(BASE + 1, END + 1)):
        raise ValueError("incomplete matched stream")
    if (
        fingerprint([(r["stream"], r["index"], r["depth"], r["lr_fraction"]) for r in rows])
        != SCHEDULE
    ):
        raise ValueError("schedule changed")
    text = [r for r in rows if r["stream"] == "text"]
    events = [r for r in rows if r["stream"] == "event"]
    if (
        len(text) != 2816
        or len(events) != 256
        or any(r["work"][0] != r["work"][1] for r in text)
    ):
        raise ValueError("unmatched text")
    for i, arm in enumerate(ARMS):
        if (
            fingerprint([r["work"][i] for r in text]) != plan["natural"]
            or fingerprint([r["work"][i] for r in events]) != EVENTS[arm]
        ):
            raise ValueError("work order changed")
        counts = Counter()
        for r in rows:
            counts.update(r["exposure"][i])
        for k, v in dict(natural=11534336, rows=4096, calls=512, fields=2048).items():
            if counts[k] != v:
                raise ValueError("wrong treatment counts")
        if any(counts[k] != v for k, v in plan["audit"]["arms"][arm]["labels"].items()):
            raise ValueError("unexpected active labels")
    return plan


def verify_step(arm, order, row):
    i = 2 if arm in ("routing", "triple") else ARMS.index(arm)
    at = row["update"] - BASE - 1
    if not 0 <= at < STEPS:
        raise ValueError("outside matched interval")
    ref = order[at]
    if (
        any(row[k] != ref[k] for k in ("update", "stream", "depth", "lr_fraction"))
        or row["work"] != ref["work"][i]
        or row["exposure"] != ref["exposure"][i]
    ):
        raise ValueError("unmatched step")


def reconcile(home, arm, order, cfg, production, parent, run, state, decisions):
    """All observed applications must have a covering boundary. Never replay a lost tail."""
    p = verify_boundary(cfg, production, parent)
    chain = parent["chain"]
    last = None
    for path in sorted((home / "steps").glob("*.jsonl"), key=lambda x: int(x.stem)):
        for row in receipts(path):
            if (
                row["ledger"] != int(path.stem)
                or decisions[row["ledger"]] != row["decision"]
                or row["previous"] != chain
            ):
                raise ValueError("unregistered arm step")
            verify_step(arm, order, row)
            p = p.applied(cfg, run["targets"], row)
            chain = row["identity"]
            last = row
    if last is None:
        if state != parent:
            raise ValueError("missing experimental steps")
        return p
    result = verify_boundary(cfg, run, state)
    if (
        replace(p, validation_seconds=result.validation_seconds) != result
        or state["chain"] != chain
        or state["decision"] != last["decision"]
        or state["ledger"] != last["ledger"]
    ):
        raise ValueError("uncovered work or invalid branch")
    if result.update == END and (
        result.cursor.text_steps,
        result.cursor.event_steps,
        result.exposure["natural"],
    ) != (25879, 2352, 106000384):
        raise ValueError("wrong endpoint")
    return result
