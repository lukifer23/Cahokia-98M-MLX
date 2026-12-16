"""Bind the integrated curriculum to the exact historical natural exposures."""

from collections import Counter, defaultdict
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import index_entries
from cahokia.iii.batch import arithmetic, check_period
from cahokia.iii.protocol import panel, Review
from cahokia.iii.schedule import Cursor
from scripts.iii_pair import window
from scripts.iii_probe.data import edge
from scripts.iii_route.study import parent_and_control, CONTROL
from scripts.iii_refine.study import result
from . import practice, spec


def corpus_audit(corpus, guard):
    dev = list(corpus.documents())
    groups = {g for _, g, _, _, _ in dev}
    docs = {d for _, _, d, _, _ in dev}
    sources = Counter()
    visited = set()
    chunks = defaultdict(Counter)
    start = 0
    for i, (offset, n, size, shard, _, _, group, digest) in enumerate(
        index_entries(corpus.path / "train.idx")
    ):
        if not i % 10000:
            guard()
        if offset != start or digest in visited or digest.hex() in docs or group.hex() in groups:
            raise ValueError("duplicate or evaluation collision")
        visited.add(digest)
        start += n
        domain = corpus.spec["shards"][shard]["domain"]
        sources[domain] += n - int(offset == 0)
        for k, left, right in (
            ("before", 94466048 - 11534336, 94466048),
            ("matched", 94466048, 106000384),
        ):
            count = max(0, min(start, right + 1) - max(offset, left + 1))
            if count:
                chunks[k + "/" + domain][group] += count
    if dict(sources) != corpus.meta["target_counts"]:
        raise ValueError("natural accounting mismatch")
    return dict(
        counts=dict(sources),
        documents=len(visited),
        dev=len(dev),
        inflation=corpus.meta["pooled_inflation"],
        sources=corpus.meta["sources"],
        windows={
            k: dict(targets=sum(c.values()), groups=len(c), largest=max(c.values()))
            for k, c in chunks.items()
        },
    )


def build(corpus, engine, guard):
    prod, parent, control = parent_and_control(Config.load())
    if control[1]["identity"] != CONTROL:
        raise ValueError("unmatched reference")
    cfg = spec.config()
    schedule = window.trial()
    forbidden = set()
    blocked = set()
    tok = corpus.tokenizer
    for split in ("development", "transfer"):
        for g in panel(cfg, tok, engine, Review(split=split)):
            for e in g.events:
                forbidden.add(fingerprint(e.text))
                blocked.update(edge(a, b) for _, a, b in arithmetic(e))
            if g.index % 32 == 0:
                guard()
    # Reserve all diagnostic pairs, including the final edge-disjoint packing.
    from itertools import combinations

    for g in result("fit-grammar")["groups"]:
        blocked.update(edge(a, b) for a, b in combinations(g["values"], 2))
    cursor = Cursor(**parent["progress"]["cursor"])
    rows = Counter()
    stats = Counter()
    cell = Counter()
    roots = defaultdict(set)
    work = []
    natural = []
    for i, r in enumerate(schedule["order"]):
        if i % 16 == 0:
            guard()
        stream, index, d = cursor.next(cfg)
        if (stream, index, d) != (r["stream"], r["index"], r["depth"]):
            raise ValueError("different work order")
        if stream == "event":
            batch = practice.examples(cfg, tok, engine, index, blocked)
            stats.update(practice.audit_batch(batch, tok, forbidden))
            for ex in batch.examples:
                roots[ex.event.family].add(ex.event.root)
            if batch.depth != d:
                raise ValueError("depth drift")
            cell.update(batch.exposure())
            rows.update(batch.exposure())
            if (index + 1) % 16 == 0:
                check_period(0, cell)
                cell.clear()
            digest = batch.identity
        else:
            digest = fingerprint([d, *corpus.batch(cursor.text_steps * 4096, 4096, 1024)])
            if digest != r["work"][0]:
                raise ValueError("changed natural targets")
            natural.append(digest)
        work.append(digest)
        cursor = cursor.applied(cfg)
    if (
        cell
        or len(work) != 3072
        or len(natural) != 2816
        or fingerprint(natural) != schedule["natural"]
        or rows["rows"] != 4096
        or min(stats[f"visible/{w}/{s}"] for w in range(1, 7) for s in ("pos", "neg")) < 8
    ):
        raise ValueError("incomplete material")
    from cahokia.iii.admission import item
    from cahokia.iii.artifacts import check, read_json

    digest = window.outcome("compare")["result"]
    baseline = check(read_json(item(window.directory() / "evidence", digest)), digest)
    measured = baseline["comparison"]["training"]["control"]["synchronized_rate"]
    return dict(
        control_rate=measured,
        work=work,
        blocked=sorted(blocked),
        training=dict(rows),
        counts=dict(stats),
        roots={k: len(v) for k, v in roots.items()},
        natural=schedule["natural"],
        corpus=corpus_audit(corpus, guard),
    )
