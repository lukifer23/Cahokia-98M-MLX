"""Private end-to-end comparisons. The cached production decoder chooses every token."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import permutations
from time import monotonic

import mlx.core as mx

from cahokia.iii.admission import stored_review
from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import language
from cahokia.iii.inference import intervention
from cahokia.iii.protocol import panel, Review, intervals, TOKENS
from cahokia.iii.scoring import grade, language_summary
from scripts.iii_pair import window
from scripts.iii_route.study import parent_and_control
from .material import batches, VERSION
from .model import Scorer
from .learn import load


def match(model, tok, engine, event, condition, arm, params, stats, guard, *, other=None, gain=1):
    start = monotonic()
    use = (
        model if arm == "native" else Scorer(model, tok, event.text, arm, params[arm], stats, gain)
    )
    response = intervention(
        use, tok, engine, event, condition, depth=2, limit=TOKENS, guard=guard, other=other
    )
    cost = monotonic() - start
    score = grade(event, response, engine, expected=other.answer if other else None)
    execution = response.execution
    op, a, b = execution.program[0] if execution and execution.program else (-1, -1, -1)
    record = dict(
        call=score["called"],
        valid=score["valid"],
        supported=score["robust"],
        accidental=score["equivalent"] == "accidental",
        exact=score["exact"],
        clean=score["clean"],
        joint=score["robust"] and score["joint"],
        stopped=score["stopped"],
        opcode=op,
        first=[a, b],
        duplicate=op >= 2 and a == b,
        digest=fingerprint([score["output"], score["tape"]]),
        margin=score["margin"],
    )
    return record, cost


def alternative(event):
    values = operands(event)
    for a, b in permutations(range(len(values)), 2):
        v = values[a] - values[b]
        if str(v) != event.answer and (v < 0) == (int(event.answer) < 0):
            return replace(event, program=((3, a, b),), answer=str(v))
    raise ValueError("expected at least two same-sign differences")


def totals(records):
    return {
        k: sum(r[k] for r in records)
        for k in (
            "call",
            "valid",
            "supported",
            "accidental",
            "exact",
            "clean",
            "joint",
            "stopped",
            "duplicate",
        )
    }


def group_score(calls):
    # One matched pair demands a clean retrieval of the named left operand and a
    # supported autonomous computation of this same directed query, with exact TURN.
    by_group = defaultdict(list)
    counts = Counter()
    for row, direct, auto, marker in calls:
        a, b = row.labels
        matched = direct["clean"] and auto["joint"]
        if auto["call"] and auto["digest"] != marker["digest"]:
            raise ValueError("autonomous and supplied-marker execution diverged")
        key = "forward" if a < b else "reverse"
        counts[key] += int(auto["supported"])
        counts[key + "_pair"] += int(matched)
        counts["pairs"] += int(matched)
        counts["opcode"] += int(marker["opcode"] == row.event.program[0][0])
        counts["left"] += int(marker["first"][0] == a)
        counts["right"] += int(marker["first"][1] == b)
        by_group[row.event.root].append(int(matched))
    sizes = set(map(len, by_group.values()))
    if len(sizes) != 1:
        raise ValueError("missing root members")
    h = [sum(v) for v in by_group.values()]
    return dict(
        counts,
        per_root=h,
        roots=len(h),
        size=sizes.pop(),
        n=len(calls),
        order=fingerprint(list(by_group)),
        complete=sum(all(v) for v in by_group.values()),
        auto=totals([r[2] for r in calls]),
        marker=totals([r[3] for r in calls]),
    )


def decide(arms, arm):
    g = arms[arm]
    primary = g["tasks"]["base3"]
    gates = {}
    comparisons = {}
    for ref in ("native", "categorical"):
        prev = arms[ref]
        base = prev["tasks"]["base3"]
        if base["order"] != primary["order"] or primary["roots"] != 64 or primary["size"] != 36:
            raise ValueError("unpaired primary")
        changes = [(b - a) / 36 for a, b in zip(base["per_root"], primary["per_root"], strict=True)]
        ci = intervals(changes, [VERSION, "paired", arm, ref])
        comparisons[ref] = dict(
            ci, better=sum(v > 0 for v in changes), worse=sum(v < 0 for v in changes)
        )

        def at_least(tag, field):
            return g["tasks"][tag]["auto"][field] >= prev["tasks"][tag]["auto"][field]

        gates[ref] = dict(
            paired=ci["delta"] >= 0.05 and ci["interval"][0] > 0,
            directions=all(
                primary[k] > base[k] for k in ("forward", "reverse", "forward_pair", "reverse_pair")
            ),
            direct=g["direct"]["clean"] >= prev["direct"]["clean"]
            and g["direct"]["call"] <= prev["direct"]["call"],
            familiar=all(at_least(k, "joint") for k in ("short2", "base2")),
            retained=all(at_least("base3", k) for k in ("supported", "stopped", "valid")),
            unseen=g["tasks"]["names3"]["pairs"] > prev["tasks"]["names3"]["pairs"],
        )
    return dict(
        checks=gates, intervals=comparisons, passed=all(all(x.values()) for x in gates.values())
    )


def run(model, corpus, engine, material, trained, selected, guard):
    params, stats = load(trained["parameters"])
    tok = corpus.tokenizer
    groups = dict(batches(material["specs"]))
    specs = {s["root"]: s for s in material["specs"]}
    from .material import variants

    tasks = {
        k: v for k, v in groups.items() if k in ("short2", "base2", "base3", "names3", "names2")
    }
    for key in ("wide3", "wording3", "reverse_syntax3", "add3", "same3", "wide2", "wording2"):
        v = groups[key]
        tasks[key] = v[: len(v) // 4] if "wide" in key or "wording" in key or "syntax" in key else v
    direct = {}

    def key_for(row, tag):
        return (row.event.root, tag, row.order, row.roles[0])

    # Use the same facts, clock, names and display even for changed conditions.
    for task, rows in tasks.items():
        tag = task[:-1] if task[:-1] in ("wide", "names") else "base"
        for row in rows:
            key = key_for(row, tag)
            if key not in direct:
                s = specs[row.event.root]
                if tag == "wide":
                    s = dict(s, values=s["wide"])
                if tag == "names":
                    s = dict(s, names=s["alternate"])
                d = next(
                    e
                    for e in variants(s, "direct")
                    if e.order == row.order and e.roles[0] == row.roles[0]
                )
                if operands(d.event) != operands(row.event) or d.event.clock != row.event.clock:
                    raise ValueError("different matched facts")
                direct[key] = d.event
    arms = {}
    timings = {}
    native_records = {}
    for arm in ("native", "categorical", *selected):
        start = monotonic()
        durations = Counter()

        def ask(event, mode, other=None, gain=1):
            result, cost = match(
                model, tok, engine, event, mode, arm, params, stats, guard, other=other, gain=gain
            )
            durations[mode] += cost
            durations[mode + "_n"] += 1
            return result

        if (
            arm != "native"
            and ask(tasks["base3"][0].event, "marker", gain=0) != native_records["base3", 0][1]
        ):
            raise ValueError("initial native identity failed")
        reads = {key: ask(d, "autonomous") for key, d in direct.items()}
        tasks_scored = {}
        verified = Counter()
        for task, events in tasks.items():
            tag = task[:-1] if task[:-1] in ("wide", "names") else "base"
            calls = []
            for i, row in enumerate(events):
                event = row.event
                auto = ask(event, "autonomous")
                marker = ask(event, "marker")
                if not row.event.required:
                    raise ValueError("unpaired direct")
                if arm == "native":
                    native_records[task, i] = (auto, marker)
                else:
                    anchor = native_records[task, i]
                    if (auto["call"], auto["margin"], marker["opcode"]) != (
                        anchor[0]["call"],
                        anchor[0]["margin"],
                        anchor[1]["opcode"],
                    ):
                        raise ValueError("changed routing or opcode")
                    if i == 0 and ask(event, "marker", gain=0) != anchor[1]:
                        raise ValueError("native identity failed")
                calls.append((row, reads[key_for(row, tag)], auto, marker))
                if task == "base3" and i % 36 in (0, 2):
                    real = ask(event, "verified")
                    foil = ask(event, "swapped", alternative(event))
                    verified.update(
                        n=1,
                        genuine=int(real["exact"]),
                        swapped=int(foil["exact"]),
                        both=int(real["exact"] and foil["exact"]),
                    )
            tasks_scored[task] = group_score(calls)
        arms[arm] = dict(
            tasks=tasks_scored,
            direct=dict(totals(list(reads.values())), n=len(reads)),
            verified=verified,
        )
        if arm != "native" and (
            arms[arm]["verified"] != arms["native"]["verified"]
            or arms[arm]["direct"]["call"] != arms["native"]["direct"]["call"]
        ):
            raise ValueError("changed unaffected pathways")
        timings[arm] = dict(durations, seconds=monotonic() - start)
    return dict(arms=arms, timing=timings, decisions={arm: decide(arms, arm) for arm in selected})


class ReviewModel:
    """Only wrap an actual cached request. Teacher-forced and text forwards stay unchanged."""

    def __init__(self, model, tok, arm, params, stats):
        self.native = model
        self.config = model.config
        self.new_cache = model.new_cache
        self.logits = model.logits
        self.tok = tok
        self.arguments = arm, params, stats
        self.scorer = None

    def forward(self, tokens, depth, **kwargs):
        cache = kwargs.get("cache")
        if cache is None:
            if kwargs.get("execute") is not None:
                raise ValueError("dispatch needs a genuine cached prefix")
            return self.native.forward(tokens, depth, **kwargs)
        if not cache.length:
            text = self.tok.decode(tokens[0, 1:-2].tolist(), skip_special_tokens=False)
            self.scorer = Scorer(self.native, self.tok, text, *self.arguments)
        return self.scorer.forward(tokens, depth, **kwargs)


def population(roots):
    total = Counter()
    by_family = defaultdict(Counter)
    for root in roots:
        for row in root["rows"]:
            if row["condition"] != "autonomous":
                continue
            c = Counter(
                required=int(row["required"]),
                joint=int(row["robust"] and row["joint"]),
                valid=int(row["valid"]),
                supported=int(row["robust"]),
                direct=int(not row["required"]),
                clean=int(row["clean"]),
                called=int(row["called"]),
                false=int(not row["required"] and row["called"]),
            )
            total.update(c)
            by_family[root["family"]].update(c)
    return dict(total=total, family=by_family)


def retention(model, corpus, engine, trained, selected, guard):
    from cahokia.iii.evaluation import evaluate_root
    from cahokia.iii.scoring import summarize

    params, stats = load(trained["parameters"])
    prod, _, (_, _, control, _) = parent_and_control(model.config)
    native = stored_review(prod, window.SCIENCE)
    ref = population(native["roots"])
    historical = population(control["roots"])
    result = dict(native=ref, control=historical)
    tok = corpus.tokenizer
    review = Review()
    plans = panel(model.config, tok, engine, review)
    for arm in selected:
        candidate = ReviewModel(model, tok, arm, params[arm], stats)
        checked = set()
        for domain, _, _, _, ids in corpus.documents():
            if domain in checked:
                continue
            guard()
            x = mx.array([ids[:64]])
            left = model.logits(model.forward(x, 2).hidden)
            right = candidate.logits(candidate.forward(x, 2).hidden)
            if not mx.array_equal(left, right).item():
                raise ArithmeticError("unmarked path changed")
            checked.add(domain)
        docs = language(candidate, corpus, 2, guard=guard)
        report = language_summary(docs)
        for x, y in zip(native["documents"], docs, strict=True):
            if any(x[k] != y[k] for k in ("group", "document", "domain", "labels", "bytes")):
                raise ValueError("changed language documents")
        roots = []
        for plan, old in zip(plans, native["roots"], strict=True):
            if plan.identity != old["scenario"]:
                raise ValueError("development root changed")
            now = evaluate_root(candidate, tok, engine, review, plan, guard=guard)
            for x, y in zip(old["rows"], now["rows"], strict=True):
                if any(x[k] != y[k] for k in ("member", "condition", "called")):
                    raise ArithmeticError("routing changed")
                if x["condition"] not in ("autonomous", "marker") or (
                    x["condition"] == "autonomous" and not x["called"]
                ):
                    if x["output"] != y["output"]:
                        raise ArithmeticError("unmodified path diverged")
            roots.append(now)
        science = summarize(roots, docs)
        count = population(roots)
        tests = dict(
            unchanged=all(
                science["primary"][k] == native["summary"]["primary"][k]
                for k in ("copy", "echo", "substitution", "transition", "missing")
            ),
            language=all(
                report[d]["bpb"] <= 1.02 * native["summary"]["language"][d]["bpb"]
                for d in ("python", "pooled")
            ),
            clean=count["total"]["clean"] >= ref["total"]["clean"],
            supported=count["total"]["supported"] >= ref["total"]["supported"],
            joint=count["total"]["joint"] >= ref["total"]["joint"],
        )
        result[arm] = dict(
            count,
            primary=science["primary"],
            language=report,
            exact_domains=len(checked),
            checks=tests,
            passed=all(tests.values()),
        )
    return result
