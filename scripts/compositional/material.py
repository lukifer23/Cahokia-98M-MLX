"""Authenticate, regenerate and compare both controls before sealing III.3 work."""

from collections import Counter
from dataclasses import asdict

from cahokia.iii.batch import arithmetic, period
from cahokia.iii.config import fingerprint
from cahokia.iii.state import verify_boundary
from scripts.binding import material as baseline
from scripts.deliberation import curriculum as previous, material as old, panel, spec
from scripts.iii_probe.data import edge
from . import audit, curriculum, fresh, policy, teacher


def past(x, tok, engine, guard):
    """Hold the fresh panel out of the realized III.2 suffix, including register edges."""
    stream = previous.Stream(spec.config(), tok, engine, x.frozen.prepared["reserved"])
    events = [r for r in x.frozen.trail.rows if r["stream"] == "event"]
    prompts, edges = set(), set()
    n, k = 0, 0
    for j, row in zip(sorted(previous.plan()), events, strict=True):
        if j % 16 == 0:
            guard()
        actual = stream.batch(j)
        if actual.identity != row["work"] or actual.exposure() != row["exposure"]:
            raise ValueError("historical procedural work changed")
        for ex in actual.examples:
            e = ex.event
            prompts.add(fingerprint(e.text))
            edges.update(edge(a, b) for _, a, b in arithmetic(e))
            n += 1
            if not e.supplied:
                k += int(bool(audit.KEYWORD.search(e.text.lower())) == e.required)
    if n != 43536:
        raise ValueError("unverified prior presentations")
    return (
        prompts,
        edges,
        dict(
            rows=n,
            word_rule=k,
            prompts=fingerprint(sorted(prompts)),
            edges=fingerprint(sorted(edges)),
        ),
    )


def carry(batch, source):
    shown = sorted(
        [asdict(ex.event) for ex in batch.examples if ex.event.family == "conditional"],
        key=lambda e: e["member"],
    )
    if len(shown) != 4 or fingerprint(shown) != source["continuation"]:
        raise ValueError("incomplete or changed transition world")


def comparison(x, work):
    p = verify_boundary(x.incoming.config, x.incoming.run, x.incoming.state)
    if p != x.historical.trail.progress:
        raise ValueError("origin clocks no longer match Binding")
    a = old.schedule(p, work, old.source_order(x.historical))
    b = old.schedule(p, work, x.frozen.trail.rows)
    if a != b or any(
        a[k] != x.frozen.prepared["summary"][k]
        for k in ("natural", "order", "changed", "validation_seconds", "carry", "added_targets")
    ):
        raise ValueError("changed text, depth, rate or update identity")
    return a


def verify(x, data):
    summary = data["summary"]
    counts = summary["counts"]
    teacher.validate_counts(counts)
    teacher.validate_counts(data["remaining"])
    historic = x.frozen.prepared
    cfg = spec.config()
    ref = historic["summary"]["counts"]
    if (
        summary["version"] != policy.VERSION
        or summary["origin"] != policy.ORIGIN
        or any(summary[k] != v for k, v in comparison(x, data["work"]).items())
        or any(
            fingerprint(summary[k]) != fingerprint(historic["summary"][k])
            for k in ("source", "corpus")
        )
        or data["work"][0] != x.incoming.state["next"]["work"]
        or len(data["events"]) != 2721
        or summary["events"] != fingerprint(data["events"])
        or summary["partial"] != fingerprint(data["remaining"])
        or data["remaining"]["rows"] != 192
        or summary["reserved"] != fingerprint(data["reserved"])
        or summary["research"] != fingerprint(data["research"]["seal"])
        or fingerprint(data["research"]) != fingerprint(historic["research"])
        or summary["fresh"] != fingerprint(data["fresh"]["seal"])
        or data["fresh"]["seal"]["prior"] != fingerprint(historic["reserved"])
        or (counts["rows"], counts["routing"], counts["calls"], counts["returns"])
        != (43536, 38108, 20066, 25494)
        or any(counts[k] != v for k, v in ref.items() if k.startswith("depth/"))
        or any(not counts[f"bounded/{d}"] for d in (1, 2, 3))
        or summary["audit"]["distinct"]["roots"] != 10884
        or cfg.training.event_length != 128
    ):
        raise ValueError("incomplete material, custody or matched denominators")
    panel.unpack(data["research"])
    fresh.unpack(data["fresh"])


def build(b, x, engine, guard, show):
    cfg, corpus = spec.config(), b.corpus
    tok = corpus.tokenizer
    show("incoming-worlds")
    source = old.transition(x.historical, tok, engine, guard)
    locked = baseline.locks(cfg, tok, engine, b, x.historical.control, guard)
    if fingerprint(locked) != fingerprint(x.historical.prepared["reserved"]):
        raise ValueError("changed historical exclusions")
    show("development-exclusions")
    groups, seal, previous_locks = panel.generate(tok, engine, locked, guard)
    research = dict(seal=seal, groups=[[asdict(e) for e in g] for g in groups])
    if fingerprint(research) != fingerprint(x.frozen.prepared["research"]) or fingerprint(
        previous_locks
    ) != fingerprint(x.frozen.prepared["reserved"]):
        raise ValueError("different independent panel or exclusion set")
    show("historical-exposure")
    prompts, edges, prior = past(x, tok, engine, guard)
    held, reserved = fresh.generate(
        tok, engine, previous_locks, guard, past_prompts=prompts, past_edges=edges
    )
    show("corpus-review")
    quality = old.quality(corpus, guard)
    stream = curriculum.Stream(cfg, tok, engine, reserved)
    p = x.historical.trail.progress
    cursor = p.cursor
    remaining = Counter(p.period_exposure)
    counts = Counter()
    realized = audit.Audit()
    work, events = [], []
    for k, r in enumerate(x.frozen.trail.rows):
        if k % 32 == 0:
            guard()
        if k % 1024 == 0:
            show("preparing", planned=k, events=len(events))
        name, j, d = cursor.next(cfg)
        if name == "text":
            key = fingerprint([d, *corpus.batch(cursor.text_steps * 4096, 4096, 1024)])
            if key != r["work"]:
                raise ValueError("text batch disagrees with III.2")
        else:
            batch = stream.batch(j)
            if batch.depth != d or batch.depth != r["depth"]:
                raise ValueError("changed recurrent depth")
            if j == previous.FIRST:
                carry(batch, source)
            key = teacher.packed(cfg, batch, tok, engine)
            realized.add(batch, stream, j)
            exposure = batch.exposure()
            counts.update(exposure)
            remaining.update(exposure)
            events.append(fingerprint(dict(exposure)))
            if (j + 1) % period(cfg) == 0:
                teacher.check_period(1, remaining)
                remaining.clear()
        work.append(key)
        cursor = cursor.applied(cfg)
    summary = dict(
        version=policy.VERSION,
        origin=policy.ORIGIN,
        prior=prior,
        source=source,
        events=fingerprint(events),
        counts=dict(counts),
        partial=fingerprint(dict(remaining)),
        audit=realized.finish(),
        research=fingerprint(seal),
        fresh=fingerprint(held["seal"]),
        reserved=fingerprint(reserved),
        corpus=quality,
        **comparison(x, work),
    )
    data = dict(
        summary=summary,
        work=work,
        events=events,
        reserved=reserved,
        research=research,
        fresh=held,
        remaining=dict(remaining),
    )
    verify(x, data)
    return data
