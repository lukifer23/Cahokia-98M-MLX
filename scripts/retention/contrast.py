"""Post hoc display reversals, clock margins and first-error positions. Never used for eligibility."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from math import isfinite
from statistics import median

from cahokia.iii.batch import arithmetic, operands, verify_event
from cahokia.iii.config import DIGITS, END, MINUS, SIGN, TURN, fingerprint
from cahokia.iii.protocol import Review, TOKENS, scenario_plan
from cahokia.iii.scoring import grade
from cahokia.iii.tokenizer import answer_ids
from scripts.confluence_analysis import crossed, managed, reading
from scripts.confluence_analysis.behavior import Observe
from . import admission, assessment, book, curriculum, custody as c, material


VERSION = "retention-counterfactuals-v1"
SWAP = (1, 0, 2)


def reversed_display(event):
    """Hold the question, revision, answer and clock fixed. Move only the two original facts."""
    if event.family != "records" or len(operands(event)) != 3:
        raise ValueError("not a longitudinal record")
    initial, rest = event.text.split(". ", 1)
    a, b = initial.split("; ")
    program = tuple((op, SWAP[l], SWAP[r]) for op, l, r in event.program)
    other = replace(event, text=f"{b}; {a}. {rest}", program=program)
    if (
        operands(other) != tuple(operands(event)[i] for i in SWAP)
        or arithmetic(other) != arithmetic(event)
        or other.text == event.text
    ):
        raise ValueError("display changed the semantics")
    return other


def same(score, known):
    fields = ("called", "clean", "stopped", "margin", "exact", "tape", "robust", "output")
    if any(score[k] != known[k] for k in fields):
        raise ArithmeticError("original answer changed in contrast replay")


def display(net, tok, engine, event, other, known, guard):
    from cahokia.iii.inference import intervention

    def answer(e):
        verify_event(engine, e)
        reply = intervention(net, tok, engine, e, "autonomous", depth=2, limit=TOKENS, guard=guard)
        return grade(e, reply, engine), reply.execution

    a, first = answer(event)
    same(a, known)
    b, second = answer(other)

    def correct(row):
        return row["exact"] and row["robust"] if event.required else row["clean"]

    before, after = correct(a), correct(b)
    fixed = before and after

    def positional(z):
        return z is not None and len(z.program) == 1 and tuple(z.program[0][1:]) == (0, 2)

    def stale(z, e):
        if not e.required or z is None or not z.program:
            return False
        (old,) = {0, 1, 2} - set(e.program[0][1:])
        return old in z.program[0][1:]

    return dict(
        n=1,
        original=before,
        swapped=after,
        both=fixed,
        original_only=before and not after,
        swapped_only=after and not before,
        identical=a["output"] == b["output"],
        called=a["called"],
        swapped_call=b["called"],
        same_tape=a["called"] and b["called"] and a["tape"] == b["tape"],
        fixed_slots=positional(first) and positional(second),
        stale=stale(first, event),
        swapped_stale=stale(second, other),
    )


def stats(values):
    if not values or not all(isfinite(x) for x in values):
        raise ValueError("invalid observed scores")
    return dict(
        n=len(values),
        minimum=min(values),
        median=median(values),
        maximum=max(values),
        positive=sum(x > 0 for x in values),
        zero=values.count(0.0),
    )


def elapsed(net, tok, engine, events, known, guard):
    """Use actual native cached logits. Never mask, rescore or change the generation."""
    from cahokia.iii.inference import intervention
    import mlx.core as mx

    before, equal, after, missing = events
    ids = [answer_ids(tok, e.answer)[0] for e in (before, equal, missing)]
    if (
        len(set(ids)) != 3
        or len({e.text for e in events}) != 1
        or equal.answer != after.answer
        or [r.member for r in events] != ["before", "equal", "after", "missing"]
    ):
        raise ValueError("ambiguous first-token clock contrast")
    readings = []
    for event in events:
        view = Observe(net)
        scores = []

        def collect(x):
            logits = net.logits(x)
            if not scores:
                scores.extend(logits.astype(mx.float32)[mx.array(ids)].tolist())
            return logits

        view.logits = collect
        reply = intervention(
            view, tok, engine, event, "autonomous", depth=2, limit=TOKENS, guard=guard
        )
        score = grade(event, reply, engine)
        same(score, known[event.member])
        u, v, m = scores
        readings.append((v - u, m - max(u, v), reply.first))
    a, b, y, z = readings
    return dict(
        boundary_shift=b[0] - a[0],
        missing_shift=z[1] - b[1],
        after_shift=y[0] - b[0],
        crosses=a[0] < 0 < b[0],
        correct_direction=a[0] < 0 < min(b[0], y[0]),
        missing_preferred=z[1] > 0,
        changed_first=a[2] != b[2],
        changed_missing=b[2] != z[2],
    )


def mismatch(target, emitted, roles):
    """Return the first wrong token position, separating digit positions from sign and stop."""
    if not target or target[-1] != TURN:
        raise ValueError("unterminated target")
    n = next((i for i, v in enumerate(target) if i >= len(emitted) or v != emitted[i]), None)
    if n is None:
        if len(target) != len(emitted):
            raise ValueError("invalid trailing tokens")
        return None
    if n >= len(roles):
        raise ArithmeticError("missing place at divergence")
    expected = target[n]
    actual = emitted[n] if n < len(emitted) else None

    def label(v):
        return (
            "digit" if v in DIGITS else "minus" if v == MINUS else "turn" if v == TURN else "other"
        )

    pos = n + 1 - int(target[0] == MINUS)
    place = SIGN if expected == MINUS else END if expected == TURN else len(target) - 2 - n
    return (
        label(expected) + "_" + str(pos) if expected in DIGITS else label(expected),
        label(actual),
        "right" if roles[n] == place else "wrong",
    )


def digits(net, tok, engine, observed, guard, progress):
    """All verified non-exact cases, with a full-panel count and selection check."""
    from cahokia.iii.inference import intervention

    roots = crossed.generate(set(map(tuple, managed.evidence(410)["data"]["excluded"])))
    if fingerprint([[asdict(e) for e in group] for group in roots]) != observed["scope"]:
        raise ValueError("different crossed material")
    errors = Counter()
    states = Counter()
    mistakes = 0
    affected = 0
    for j, (group, original) in enumerate(zip(roots, observed["rows"], strict=True)):
        if j % 8 == 0:
            progress("digit-errors", roots=j)
        start = mistakes
        for e, row in zip(group, original, strict=True):
            if row["verified"]["exact"]:
                continue
            view = Observe(net)
            reply = intervention(
                view, tok, engine, e, "verified", depth=2, limit=TOKENS, guard=guard
            )
            measured = grade(e, reply, engine)
            if (
                measured["exact"]
                or measured["stopped"] != row["verified"]["terminated"]
                or measured["numeric"]["magnitude"] != row["verified"]["magnitude"]
                or measured["numeric"]["length"] != row["verified"]["width"]
            ):
                raise ArithmeticError("changed numerical failure")
            d = reading.classify(e.answer, reply.text, view.roles, measured["stopped"])
            states.update(d)
            actual = list(reply.tokens) + ([reply.control] if reply.control is not None else [])
            a, b, cue = mismatch(answer_ids(tok, e.answer), actual, view.roles)
            errors[f'{row["width"]}/{a}/{b}/{cue}'] += 1
            mistakes += 1
        affected += int(mistakes > start)
    ref = observed["reader"]
    if (
        mistakes != ref["n"] - ref["exact"]
        or sum(errors.values()) != mistakes
        or any(
            states[k] != ref[k]
            for k in ("aligned_until_error", "first_error_role", "first_error_end")
        )
    ):
        raise ArithmeticError("first error totals differ")
    return dict(errors=dict(errors), n=mistakes, roots=affected)


def admitted_examples(x, practice, prompts, guard):
    """Condition the delivered writer labels on the exact form used for the unnamed sum."""
    answers = Counter()
    shared = 0
    n = 0
    for j, w in enumerate(x.trail.rows[9::10]):
        if not j % 16:
            guard()
        batch = curriculum.examples(
            practice.cfg,
            practice.corpus.tokenizer,
            practice.engine,
            j,
            practice.blocked,
            practice.forbidden,
        )
        if batch.identity != w["work"] or batch.identity != x.schedule["work"][9 + j * 10]:
            raise ValueError("different admitted batch")
        for row in batch.examples:
            e = row.event
            shared += int(fingerprint(e.text) in prompts)
            n += 1
            if e.family == "records" and e.required:
                material.state_target(e)
                op, a, b = e.program[0]
                if len(operands(e)) == 3:
                    style = "unnamed" if e.text.endswith(" current sum.") else "named"
                    answers[f"{style}/{op}/{a+1}/{b+1}"] += 1
                else:
                    answers[f"three/{op}"] += 1
    if n != 20048 or shared or sum(answers.values()) != 1000:
        raise ValueError("overlapping contrast or incomplete exposure")
    return dict(examined=n, overlap=shared, labels=dict(answers))


def measure(plan, b, x, practice, net, guard, progress):
    assessment.pin(x, plan)
    source, _ = assessment.incoming(x)
    arm = "candidate"
    if plan["job"].endswith("-control"):
        source, arm = b.control, "control"
    previous = book.evidence(x.history.done["probe-" + arm])["data"]
    if (
        previous["source"] != source.describe()
        or plan["evaluate"]["checkpoint"] != source.state["identity"]
    ):
        raise ValueError("different probe anchor")
    tok, engine = b.corpus.tokenizer, practice.engine
    groups = []
    prompts = []
    progress("reversal")
    for root in source.review["roots"]:
        if root["family"] not in ("records", "time"):
            continue
        spec = scenario_plan(source.config, tok, engine, Review(), root["family"], root["index"])
        if spec.identity != root["scenario"]:
            raise ValueError("different original root")
        known = {r["member"]: r for r in root["rows"] if r["condition"] == "autonomous"}
        if spec.family == "records":
            measured = {}
            for e in spec.events:
                other = reversed_display(e)
                prompts.append(fingerprint(other.text))
                measured[e.member] = display(net, tok, engine, e, other, known[e.member], guard)
        else:
            measured = elapsed(net, tok, engine, spec.events, known, guard)
        groups.append(dict(root=spec.identity, family=spec.family, observed=measured))
    if len(prompts) != 256 or len(set(prompts)) != 256:
        raise ValueError("changed record contrasts")
    progress("material")
    labels = admitted_examples(x, practice, set(prompts), guard)
    info = dict(
        scope=plan["evaluation"]["crossed"],
        rows=previous["observations"],
        reader=previous["numerical"]["all"],
    )
    numerical = digits(net, tok, engine, info, guard, progress)
    return dict(
        version=VERSION,
        source=source.describe(),
        records=groups,
        swapped=fingerprint(prompts),
        material=labels,
        numerical=numerical,
        summary=summarize(groups),
    )


def summarize(groups):
    counts = defaultdict(Counter)
    times = defaultdict(list)
    n = Counter()
    if len(groups) != 128 or len(set(g["root"] for g in groups)) != 128:
        raise ValueError("wrong independent roots")
    for g in groups:
        y = g["observed"]
        n[g["family"]] += 1
        if g["family"] == "records":
            if set(y) != {"base", "edit", "sum", "difference"}:
                raise ValueError("partial record contrast")
            for key, r in y.items():
                counts[key].update(r)
        else:
            for key, r in y.items():
                times[key].append(r)
    if n != {"records": 64, "time": 64}:
        raise ValueError("incomplete temporal or revision panel")
    return dict(
        display=dict(counts),
        scores={k: stats(v) for k, v in times.items() if k.endswith("_shift")},
        time={k: sum(v) for k, v in times.items() if not k.endswith("_shift")},
    )


def replay(x):
    """Bind the optional explanation to both completed probes without changing the decision."""
    from scripts.confluence_analysis.standard import changes

    items = []
    proofs = {}
    for arm in ("control", "candidate"):
        job = "contrast-" + arm
        i = x.history.done[job]
        p = book.ticket(i)
        evidence = book.evidence(i)
        d = evidence["data"]
        reference = book.evidence(x.history.done["probe-" + arm])["data"]
        ref = reference["source"]
        if (
            d["version"] != VERSION
            or d["source"] != ref
            or summarize(d["records"]) != d["summary"]
            or p["evaluate"]["checkpoint"] != ref["checkpoint"]
            or p["manifest"] != x.seal["identity"]
            or d["numerical"]["n"] != 896 - reference["numerical"]["all"]["exact"]
            or d["numerical"]["n"] != sum(d["numerical"]["errors"].values())
        ):
            raise ValueError("inconsistent follow-up")
        if arm == "control":
            from cahokia.iii.artifacts import check, read_json

            pr = check(read_json(c.home() / "restored" / f"{i}.json"), d["restore"])
            if (
                pr["ledger"] != i
                or pr["decision"] != p["identity"]
                or pr["run"] != ref["lineage"]
                or pr["checkpoint"] != c.CONTROL
                or pr["proof"] != x.refs.control.state["next"]
            ):
                raise ValueError("unmatched control")
        else:
            pr = admission.check_restore(i, p, d)
        if pr["loaded"] != ref["checkpoint"] or pr["tensors"] != ref["tensors"]:
            raise ValueError("unmatched restored tensors")
        proofs[arm] = evidence["identity"]
        items.append(d)
    a, b = items
    if a["swapped"] != b["swapped"] or a["material"] != b["material"]:
        raise ValueError("different reversal set")
    pairs = defaultdict(list)
    for left, right in zip(a["records"], b["records"], strict=True):
        if left["root"] != right["root"] or left["family"] != right["family"]:
            raise ValueError("unaligned root")
        if left["family"] == "records":
            for name, y in left["observed"].items():
                pairs[name].append(int(right["observed"][name]["both"]) - int(y["both"]))
    return dict(
        proofs=proofs, both={k: changes(v, "retention-display/" + k) for k, v in pairs.items()}
    )
