"""Prepare ordered work up to the first possible stage boundary. No optimizer or cursor writes."""

from collections import Counter

from cahokia.iii.batch import period
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import Cursor, rate_fraction
from scripts.confluence_analysis import audit
from scripts.confluence_next.recipe import config
from . import assessment, book, curriculum, judgment, material

VERSION = "elementary-retention-to-band-v1"


def coordinates(start, total, work):
    """Recompute stream order, learning rates and resumable work slices from the real cursor."""
    cfg = config()
    cursor = start.validate(cfg)
    offset = material.END - cursor.update
    order = []
    natural = []
    boundaries = []
    stream_counts = Counter()
    a = 0
    for j, key in enumerate(work, 1):
        if cursor.in_band(cfg, total) or j > 35586:
            raise ValueError("projection beyond first possible band")
        stream, i, depth = cursor.next(cfg)
        fraction = rate_fraction(cfg, cursor, total, opening=offset)
        order.append((stream, i, depth, fraction))
        stream_counts[f"{stream}/{depth}"] += 1
        if stream == "text":
            natural.append(key)
        cursor = cursor.applied(cfg)
        if j % 12000 == 0 or j == len(work):
            boundaries.append(
                dict(
                    start=material.END + a,
                    end=material.END + j,
                    cursor=vars(cursor),
                    work=fingerprint(work[a:j]),
                )
            )
            a = j
    if not cursor.in_band(cfg, total):
        raise ValueError("projection short of first possible band")
    return dict(
        order=fingerprint(order),
        natural=fingerprint(natural),
        streams=dict(stream_counts),
        slices=boundaries,
        end=vars(cursor),
    )


def validate(data, boundary, source, initial):
    """Reconcile the prospective schedule without granting permission to use it."""
    cfg = config()
    s = data["summary"]
    first = Cursor(**initial)
    end = Cursor(**s["end"]).validate(cfg)
    total = s["targets"]
    steps = end.update - first.update
    events = end.event_steps - first.event_steps
    natural = end.text_steps - first.text_steps
    prev = Cursor(**dict(vars(end), text_steps=end.text_steps - 1))
    expected = coordinates(first, total, data["work"])
    if any(s[key] != value for key, value in expected.items()):
        raise ValueError("changed future stream, rate or slices")
    if (
        s["version"] != VERSION
        or s["start"] != vars(first)
        or total != 944656384
        or first.next(cfg) != ("text", 11283, 3)
        or s["roots"] != events * 4
        or max(s["gaps"].values()) > 32
        or s["source"] != source
        or not s["decision"]["extended"]
        or s["decision"]["composition"]
        or first.stage != end.stage
        or end.stage != 1
        or not end.in_band(cfg, total)
        or prev.in_band(cfg, total)
        or prev.applied(cfg) != end
        or s["first"] != boundary
        or data["work"][0] != boundary["work"]
        or len(data["work"]) != steps
        or len(data["events"]) != events
        or (natural, events) != (32027, 3559)
        or s["work"] != fingerprint(data["work"])
        or s["events"] != fingerprint(data["events"])
        or s["steps"] != steps
        or s["update"] != material.END + steps
        or s["added_targets"] != natural * cfg.training.text_targets
        or sum(v["targets"] for v in s["domains"].values()) != s["added_targets"]
        or sum(v["rows"] for v in s["labels"].values()) != events * cfg.training.event_rows
        or s["partial"] != fingerprint(data["remaining"])
        or data["remaining"]["rows"]
        != (end.event_steps - end.start_event) % period(cfg) * cfg.training.event_rows
    ):
        raise ValueError("changed future material or boundary")
    return s


def prepare(plan, b, x, practice, guard, progress):
    assessment.pin(x, plan)
    candidate, review = assessment.incoming(x)
    probe, transfer = (
        book.evidence(x.history.done[j + "-candidate"])["data"] for j in ("probe", "transfer")
    )
    if any(arm["source"] != candidate.describe() for arm in (probe, transfer)):
        raise ValueError("different release observations")
    result = judgment.targets(review, probe, transfer)
    if not result["extended"] or result["composition"]:
        raise PermissionError("continuation safeguards not met")
    p = x.trail.progress
    cfg = practice.cfg
    total = x.run["targets"]
    cursor = p.cursor
    tok = b.corpus.tokenizer
    guard()
    locked = material.exclusions(cfg, tok, practice.engine, b.old, guard)
    if (
        fingerprint(locked) != fingerprint(practice.material)
        or x.trail.pending
        or p.update != material.END
        or cursor.stage != 1
        or p.period_exposure != x.schedule["stats"]["remaining"]
    ):
        raise ValueError("inconsistent input boundary")
    a = material.Audit()
    a.partial.update(p.period_exposure)
    j0 = cursor.event_steps - cursor.start_event
    a.last.update({f: j for j in range(j0) for f, _ in curriculum.placements(j)})
    guard()
    work = []
    order = []
    natural = []
    streams = Counter()
    while not cursor.in_band(cfg, total):
        if cursor.at_cap(cfg, total) or len(work) >= 35586:
            raise ValueError("wrong elementary boundary")
        if not len(work) % 64:
            guard()
        if not len(work) % 2048:
            progress("prepare", planned=len(work))
        stream, j, depth = cursor.next(cfg)
        rate = rate_fraction(cfg, cursor, total, opening=p.opening)
        if stream == "text":
            start = cursor.text_steps * cfg.training.text_targets
            key = fingerprint(
                [depth, *b.corpus.batch(start, cfg.training.text_targets, cfg.training.context)]
            )
            natural.append(key)
        else:
            batch = curriculum.examples(
                cfg, tok, practice.engine, j, practice.blocked, practice.forbidden
            )
            if batch.depth != depth:
                raise ValueError("changed event depth")
            a.add(cfg, tok, practice.engine, batch, j, practice.blocked, practice.forbidden)
            key = a.data.work[-1]
        streams[stream + "/" + str(depth)] += 1
        work.append(key)
        order.append((stream, j, depth, rate))
        cursor = cursor.applied(cfg)
    for f in a.last:
        a.gap[f] = max(a.gap[f], cursor.event_steps - cursor.start_event - 1 - a.last[f])
    expected = Counter(
        f for j in range(j0, j0 + len(a.exposure)) for f, _ in curriculum.placements(j)
    )
    signs = a.cells["sign_by_width"]
    if (
        len(a.roots) != len(a.exposure) * 4
        or max(a.gap.values()) > 32
        or {f: r["rows"] for f, r in a.labels.items()} != {f: n * 4 for f, n in expected.items()}
        or not 0.34 <= a.counts["calls"] / a.counts["routing"] <= 0.43
        or any(
            a.widths[mode][str(w)] < minimum
            for mode, minimum in (("executed", 450), ("supplied", 1450))
            for w in (5, 6)
        )
        or any(
            not signs[m + "/" + str(w)][sgn]
            for m in ("executed", "supplied")
            for w in range(1, 7)
            for sgn in ("neg", "pos")
        )
    ):
        raise ValueError("unbalanced future exposure")
    progress("index", planned=len(work))
    stop = cursor.text_steps * cfg.training.text_targets
    domains = audit.natural(b.corpus, p.exposure["natural"], stop, guard)
    slices = coordinates(p.cursor, total, work)["slices"]
    summary = dict(
        slices=slices,
        version=VERSION,
        source=candidate.describe(),
        decision=result,
        targets=total,
        start=vars(p.cursor),
        end=vars(cursor),
        first=candidate.state["next"],
        steps=len(work),
        update=p.update + len(work),
        added_targets=stop - p.exposure["natural"],
        order=fingerprint(order),
        work=fingerprint(work),
        events=fingerprint(a.exposure),
        natural=fingerprint(natural),
        streams=dict(streams),
        labels=dict(a.labels),
        gaps=dict(a.gap),
        widths=dict(a.widths),
        signs=dict(signs),
        roots=len(a.roots),
        reserved=fingerprint(locked),
        carry=fingerprint(p.period_exposure),
        slots=dict(a.slots),
        temporal=dict(a.temporal),
        operators=dict(a.operators),
        counts=dict(a.counts),
        rejected=dict(a.data.retries),
        partial=fingerprint(a.partial),
        validation_seconds=p.validation_seconds,
        domains=domains["windows"]["matched"],
    )
    data = dict(summary=summary, work=work, events=a.exposure, remaining=dict(a.partial))
    validate(data, plan["boundary"]["next"], candidate.describe(), vars(p.cursor))
    return data
