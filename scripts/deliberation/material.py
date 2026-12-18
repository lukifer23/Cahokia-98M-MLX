"""Seal the actual text suffix, linked worlds and independent research panel."""

from collections import Counter, defaultdict
from dataclasses import asdict

from cahokia.iii.batch import arithmetic, check_period, period, operands
from cahokia.iii.config import fingerprint
from cahokia.iii.corpus import index_entries, read_ids
from cahokia.iii.schedule import rate_fraction
from scripts.binding import curriculum as prior, material as old
from scripts.confluence_analysis import audit
from scripts.iii_binding_coverage import KEYWORD
from scripts.retention import curriculum as retention
from . import curriculum as current, panel
from .spec import BASE, END, START, FINAL, TARGETS, VERSION, config, horizon


def source_order(historical):
    rows = historical.control.trail.rows[BASE - old.START :]
    if len(rows) != END - BASE or rows[0]["update"] != BASE + 1 or rows[-1]["update"] != END:
        raise ValueError("wrong historical schedule")
    return rows


def transition(historical, tok, engine, guard):
    """Replay all delivered event groups against BOTH the manifest and the applied journal."""
    p = historical.trail.progress
    if (
        p.cursor != START
        or p.update != BASE
        or horizon(p.cursor, p.opening, TARGETS) != (END, FINAL)
        or historical.trail.pending
        or historical.trail.partial
        or historical.intent
    ):
        raise ValueError("incomplete incoming cursor")
    cfg = historical.parent.config
    prepared = historical.prepared
    stream = prior.Stream(cfg, tok, engine, prepared["reserved"])
    pending = defaultdict(dict)
    coverage = defaultdict(Counter)
    checked = set()
    index = prior.FIRST
    for j, row in enumerate(historical.trail.rows):
        if row["work"] != prepared["work"][j]:
            raise ValueError("undelivered source material")
        if row["stream"] == "event":
            if index % 16 == 0:
                guard()
            batch = stream.batch(index)
            if (
                old.check_labels(cfg, batch) != row["work"]
                or dict(batch.exposure()) != row["exposure"]
            ):
                raise ValueError("incoming world does not reproduce")
            old.realize(stream, batch, index, pending, coverage)
            for f, k in retention.placements(index):
                a = prior.assignments().get((f, k))
                if a:
                    checked.add((f, a.world))
            index += 1
    key = ("conditional", current.CARRY.world)
    if (
        index != current.FIRST
        or set(pending) != {key}
        or set(pending[key]) != {1}
        or len(checked) != 637
        or {
            (f, a.world)
            for j in range(index, prior.STOP)
            for f, k in retention.placements(j)
            if (a := prior.assignments().get((f, k))) and (f, a.world) in checked
        }
        != {key}
    ):
        raise ValueError("unaccounted supervision across migration")
    # Reproduce the unopened next batch against the old seal. It is not applied.
    next_batch = stream.batch(index)
    old_key = old.check_labels(cfg, next_batch)
    if old_key != prepared["work"][len(historical.trail.rows) + 5] or (
        fingerprint(dict(next_batch.exposure())) != prepared["events"][index - prior.FIRST]
    ):
        raise ValueError("unverified next group")

    def events(examples):
        return sorted(
            [asdict(e.event) for e in examples if e.event.family == "conditional"],
            key=lambda e: e["member"],
        )

    held = [e.event for e in next_batch.examples if e.event.family == key[0]]
    if len(held) != 4:
        raise ValueError("unexpected carry length")
    closed = dict(pending[key])
    closed[0] = held
    old.check_world(
        key[0], {k: sorted(v, key=lambda e: e.member) for k, v in closed.items()}, coverage[key[0]]
    )
    return dict(
        verified_events=index - prior.FIRST,
        worlds_started=len(checked),
        worlds_closed=len(checked) - 1,
        pending=1,
        family=key[0],
        world=key[1],
        delivered=1,
        remaining=0,
        batch=old_key,
        continuation=fingerprint(events(next_batch.examples)),
        through=p.update,
        next_index=index,
        carry=fingerprint(p.period_exposure),
    )


def quality(corpus, guard):
    """Scan both indexes and sample the actual signed training stream without exporting text."""
    a, b = START.text_steps * 4096, FINAL.text_steps * 4096
    result = audit.natural(corpus, a, b, guard)
    if corpus.targets != TARGETS:
        raise ValueError("unexpected natural plan")
    samples = defaultdict(Counter)
    meta = defaultdict(Counter)
    with (corpus.path / "train.bin").open("rb") as file:
        for j, (offset, n, size, shard, *_) in enumerate(index_entries(corpus.path / "train.idx")):
            if j % 20000 == 0:
                guard()
            domain = corpus.spec["shards"][shard]["domain"]
            meta[domain].update(documents=1, short=int(n < 32), targets=n - int(offset == 0))
            if offset + n <= a or offset > b or (samples[domain]["n"] >= 16 and j % 251):
                continue
            ids = read_ids(file, offset + 1, min(n - 1, 2048))
            s = corpus.tokenizer.decode(ids, skip_special_tokens=False)
            stripped = s.strip()
            chunks = [s[k : k + 40] for k in range(0, len(s), 40)]
            samples[domain].update(
                n=1,
                empty=int(not stripped),
                short=int(len(stripped) < 80),
                replacement=int("\ufffd" in s),
                chunks=len(chunks),
                repeated=len(chunks) - len(set(chunks)),
            )
    if not all(result["windows"]["remaining"][d]["targets"] > 0 and samples[d]["n"] for d in meta):
        raise ArithmeticError("natural domain exhausted or unexamined")
    return dict(
        intervals=result["windows"],
        stream=dict(meta),
        sample=dict(samples),
        train_index=corpus.receipt["files"]["train.idx"],
        dev_index=corpus.receipt["files"]["dev.idx"],
        exact_repeats=0,
        dev_overlap=0,
    )


def schedule(progress, items, reference):
    cfg = config()
    cursor = progress.cursor
    if cursor != START or horizon(cursor, progress.opening, TARGETS) != (END, FINAL):
        raise ValueError("changed start")
    order, natural, events = [], [], []
    for step, (key, ref) in enumerate(zip(items, reference, strict=True), 1):
        name, idx, depth = cursor.next(cfg)
        fraction = rate_fraction(cfg, cursor, TARGETS, opening=progress.opening)
        if (
            cursor.in_band(cfg, TARGETS)
            or ref["update"] != BASE + step
            or (name, depth, fraction) != (ref["stream"], ref["depth"], ref["lr_fraction"])
            or (name == "text") != (key == ref["work"])
        ):
            raise ValueError("changed exposure, depth, rate or reference")
        order.append((name, idx, depth, fraction))
        if name == "text":
            natural.append(key)
        else:
            events.append(BASE + step)
        cursor = cursor.applied(cfg)
    if cursor != FINAL or (len(natural), len(events)) != (24487, 2721):
        raise ValueError("wrong exposure at primary endpoint")
    return dict(
        start=vars(START),
        end=vars(FINAL),
        targets=TARGETS,
        steps=len(items),
        update=END,
        order=fingerprint(order),
        work=fingerprint(items),
        natural=fingerprint(natural),
        added_targets=len(natural) * 4096,
        changed=events,
        carry=fingerprint(progress.period_exposure),
        validation_seconds=progress.validation_seconds,
    )


def labels(batch, cells, seen):
    for ex in batch.examples:
        e = ex.event
        seen[e.root] += 1
        cells["families"][e.family] += 1
        if e.supplied:
            cells["echo"][str(len(e.answer.lstrip("-")))] += 1
            continue
        cue = int(bool(KEYWORD.search(e.text.lower())))
        cells["routing"][f"{int(e.required)}/{cue}"] += 1
        if e.required:
            cells["executed"][str(len(e.answer.lstrip("-")))] += 1
            xs = operands(e)
            for _, a, b in e.program:
                if a < 32 and b < 32:
                    if a == b:
                        cells["addresses"]["same"] += 1
                    elif xs[a] == xs[b]:
                        cells["addresses"]["distinct_equal"] += 1
                elif a >= 32 or b >= 32:
                    cells["addresses"]["register"] += 1
            arithmetic(e)
        if e.family == "reduction":
            cells["reduction"][str(len(e.program))] += 1
        if e.family in ("conditional", "time", "records", "integrated", "route"):
            cells[e.family][e.member] += 1


def verify(prepared, historical):
    p = historical.trail.progress
    s = prepared["summary"]
    actual = schedule(p, prepared["work"], source_order(historical))
    if (
        any(s[k] != v for k, v in actual.items())
        or s["source"]["next_index"] != current.FIRST
        or s["source"]["worlds_started"] != 637
        or s["source"]["worlds_closed"] != 636
        or s["source"]["pending"] != 1
        or s["source"]["world"] != 167
        or s["version"] != VERSION
        or s["events"] != fingerprint(prepared["events"])
        or len(prepared["events"]) != 2721
        or s["counts"]["rows"] != 43536
        or s["reserved"] != fingerprint(prepared["reserved"])
        or s["partial"] != fingerprint(prepared["remaining"])
        or prepared["remaining"]["rows"] != 192
        or s["research"] != fingerprint(prepared["research"]["seal"])
        or prepared["research"]["seal"]["prior"] != fingerprint(historical.prepared["reserved"])
        or prepared["work"][0] != historical.trail.state["next"]["work"]
    ):
        raise ValueError("lost supervision, cursor or evaluation seal")
    panel.unpack(prepared["research"])


def build(b, historical, engine, guard, show):
    cfg, corpus = config(), b.corpus
    tok = corpus.tokenizer
    show("incoming-worlds")
    source = transition(historical, tok, engine, guard)
    locked = old.locks(cfg, tok, engine, b, historical.control, guard)
    if fingerprint(locked) != fingerprint(historical.prepared["reserved"]):
        raise ValueError("lost historical exclusion")
    show("research-exclusions")
    groups, seal, reserved = panel.generate(tok, engine, locked, guard)
    research = dict(seal=seal, groups=[[asdict(e) for e in g] for g in groups])
    show("corpus-review")
    corpus_report = quality(corpus, guard)
    stream = current.Stream(cfg, tok, engine, reserved)
    p = historical.trail.progress
    cursor = p.cursor
    partial = Counter(p.period_exposure)
    counts, seen = Counter(), Counter()
    cells = defaultdict(Counter)
    work, events = [], []
    ref = source_order(historical)
    for k, r in enumerate(ref):
        if k % 32 == 0:
            guard()
        if k % 1024 == 0:
            show("preparing", planned=k, events=len(events))
        name, j, d = cursor.next(cfg)
        if name == "text":
            key = fingerprint([d, *corpus.batch(cursor.text_steps * 4096, 4096, 1024)])
        else:
            batch = stream.batch(j)
            if batch.depth != d or len({x.event.root for x in batch.examples}) != 4:
                raise ValueError("unexpected work depth or tetrads")
            key = old.check_labels(cfg, batch)
            if j == current.FIRST:
                carried = sorted(
                    [asdict(v.event) for v in batch.examples if v.event.family == "conditional"],
                    key=lambda e: e["member"],
                )
                if fingerprint(carried) != source["continuation"] or len(carried) != 4:
                    raise ValueError("the pending linked group was changed, omitted or repeated")
            exposure = batch.exposure()
            counts.update(exposure)
            labels(batch, cells, seen)
            events.append(fingerprint(dict(exposure)))
            partial.update(exposure)
            if (j + 1) % period(cfg) == 0:
                check_period(1, partial)
                partial.clear()
        work.append(key)
        cursor = cursor.applied(cfg)
    if (
        len(seen) != 10884
        or set(seen.values()) != {4}
        or any(
            cells[k][w] < floor
            for k, floor in (("echo", 1000), ("executed", 450))
            for w in ("5", "6")
        )
        or any(not cells["addresses"][k] for k in ("same", "distinct_equal", "register"))
        or any(not cells["reduction"][str(i)] for i in (2, 3, 5, 7))
        or any(not cells["routing"][f"{j}/{k}"] for j in (0, 1) for k in (0, 1))
    ):
        raise ValueError("missing rehearsal or linked contrast")
    summary = dict(
        version=VERSION,
        source=source,
        events=fingerprint(events),
        counts=dict(counts),
        partial=fingerprint(dict(partial)),
        cells={k: dict(v) for k, v in cells.items()},
        research=fingerprint(seal),
        reserved=fingerprint(reserved),
        corpus=corpus_report,
        **schedule(p, work, ref),
    )
    data = dict(
        summary=summary,
        work=work,
        events=events,
        reserved=reserved,
        research=research,
        remaining=dict(partial),
    )
    verify(data, historical)
    return data
