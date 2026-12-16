"""Seal the native elementary schedule with the correction's full exclusion set."""

from collections import Counter
from cahokia.iii.batch import arithmetic, check_period, event_batch, period
from cahokia.iii.config import fingerprint
from cahokia.iii.events import reference
from scripts.confluence.practice import safe


def accepted(cfg, tokenizer, engine, index, blocked, forbidden):
    """Use native four-member replenishment for every reserved pair, regardless of family."""
    retry = set()
    for _ in range(128):
        batch = event_batch(
            cfg,
            tokenizer,
            engine,
            1,
            index,
            forbidden=forbidden | retry if retry else forbidden,
        )
        excluded = {
            fingerprint(ex.event.text)
            for ex in batch.examples
            if not safe(ex.event, blocked)
        }
        if not excluded:
            if any(fingerprint(ex.event.text) in forbidden for ex in batch.examples):
                raise ValueError("reserved prompt in elementary training")
            return batch, len(retry)
        if retry & excluded:
            raise ValueError("ineffective whole-group replacement")
        retry.update(excluded)
    raise RuntimeError("exhausted elementary group replacement")


def describe(
    cfg, corpus, engine, progress, total, material, steps, guard, *, applied=None
):
    """Reproduce every work identity from absolute text offsets and phase-local event indices."""
    cursor = progress.cursor
    blocked = set(map(tuple, material["blocked"]))
    forbidden = set(material["forbidden"])
    if (
        cursor.stage != 1
        or cursor.local
        or not blocked
        or not forbidden
        or steps < 1
        or (applied is not None and len(applied) != steps)
    ):
        raise ValueError("wrong initial cursor, exclusions or application count")
    ids = []
    events = []
    counts = Counter()
    directions = Counter()
    depths = Counter()
    cell = Counter()
    replaced = 0
    # One lookahead authenticates the next-work probe even at the upper limit.
    for j in range(steps + 1):
        if j % 32 == 0:
            guard()
        if cursor.at_cap(cfg, total):
            raise ValueError("outside the elementary band")
        stream, index, depth = cursor.next(cfg)
        if stream == "text":
            t = cfg.training
            batch = corpus.batch(
                cursor.text_steps * t.text_targets, t.text_targets, t.context
            )
            identity = fingerprint([depth, *batch])
            exposure = dict(natural=t.text_targets)
        else:
            batch, changes = accepted(
                cfg, corpus.tokenizer, engine, index, blocked, forbidden
            )
            identity = batch.identity
            exposure = dict(batch.exposure())
            if batch.depth != depth:
                raise ValueError("wrong depth")
            if j < steps:
                events.append(fingerprint(exposure))
                replaced += changes
                cell.update(exposure)
                if not len(events) % period(cfg):
                    check_period(1, cell)
                    cell.clear()
                for ex in batch.examples:
                    for op, a, b in arithmetic(ex.event):
                        value = reference(op, a, b)
                        sign = (
                            "positive"
                            if value > 0
                            else ("negative" if value < 0 else "zero")
                        )
                        directions[f"{ex.event.family}/{op}/{sign}"] += 1
        if j == steps:
            break
        if applied is not None:
            row = applied[j]
            if (
                row["work"] != identity
                or row["exposure"] != exposure
                or row["depth"] != depth
                or row["stream"] != stream
                or row["update"] != progress.update + j + 1
            ):
                raise ValueError("actual material differs from native schedule")
        ids.append(identity)
        counts.update(exposure)
        depths[f"{stream}/{depth}"] += 1
        cursor = cursor.applied(cfg)
    if (
        counts["rows"] != len(events) * cfg.training.event_rows
        or counts["natural"] != (steps - len(events)) * cfg.training.text_targets
        or len(events) != steps // cfg.training.event_intervals[1]
    ):
        raise ValueError("changed elementary exposure")
    return dict(
        work=ids,
        next=identity,
        events=events,
        reserved_replacements=replaced,
        exposure=dict(counts),
        depths=dict(depths),
        signs=dict(directions),
        cursor=vars(cursor),
        remaining_period=dict(cell),
    )
