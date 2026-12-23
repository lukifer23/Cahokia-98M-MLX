"""Inference interventions consume reserved questions. Scores are computed after dispatch."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import statistics

from cahokia.compute.decimal import DecimalReturn
from cahokia.iii.execution import Clock
from .campaign import read, home
from .features import request
from .inference import Options
from .material import location, unpack_case
from .practical import verify
from .scoring import strict, summarize, paired, operating_point, by, count
from .worlds import Case


def panel(name, limit=None):
    if name not in ("calibrate", "dev", "blind"):
        raise ValueError("unknown split")
    data = read(location() / (name + ".json"))
    if data["split"] != name:
        raise ValueError("wrong split")
    return [
        (i, j, unpack_case(case))
        for i, group in enumerate(data["groups"][:limit])
        for j, case in enumerate(group)
    ]


def questions(runtime, cases):
    result = []
    for i, j, c in cases:
        q = request(runtime.tokenizer, c.text, c.clock)
        if c.values != q.extraction.values:
            raise ValueError("changed extraction after panel seal")
        result.append(q)
    return result


def calibrate(runtime, cases):
    subset = [x for x in cases if not x[2].supplied]
    raw = runtime.route_logits(questions(runtime, subset))
    return operating_point(raw, [c.required for _, _, c in subset])


def options(policy, **kwargs):
    return Options(threshold=policy["threshold"], temperature=policy["temperature"], **kwargs)


def alter_clock(c):
    """For temporal cases change only the channel absent from the predicate."""
    t = c.clock
    u = None if t.utc is not None else 1876101031
    e = None if t.elapsed is not None else 60
    if c.family == "temporal":
        if c.relation[0] == 32:
            e = t.elapsed
        else:
            u = t.utc
    return replace(c, clock=Clock(u, e))


def execute(runtime, cases, opts, *, marker=False, teacher=False):
    mode = "marker" if marker else "auto"
    inputs = questions(runtime, cases)
    teachers = [c.tape for _, _, c in cases] if teacher else None
    results = runtime.generate(inputs, opts, mode=mode, teachers=teachers)
    rows = []
    raw = []
    for (root, j, c), r in zip(cases, results, strict=True):
        if runtime.tick:
            runtime.tick()
        rows.append(strict(runtime.engine, c, r, root, j, mode=mode))
        # Store selected programs and payloads. Full adjacency matrices have already been scored.
        raw.append(dict(root=root, index=j, **asdict(replace(r, diagnostics=None))))
    return rows, raw


def reading(runtime, cases, opts, *, controls):
    items = [(i, j, c) for i, j, c in cases if c.tape]
    references = [runtime.engine.run(c.tape, c.supplied or c.values) for _, _, c in items]
    if any(
        x.status != "ok" or str(x.value) != c.answer
        for (_, _, c), x in zip(items, references, strict=True)
    ):
        raise ArithmeticError("failed verification of reader input")
    interventions = {"verified": references}
    if controls:
        alt = []
        # Force a different, valid, actually executed return for every request.
        for ref in references:
            value = -ref.value if ref.value not in (0, -(1 << 31)) else 7
            alt.append(runtime.engine.run(((1, 0, 32),), (value,)))
        if any(
            a.value == b.value or b.status != "ok" for a, b in zip(references, alt, strict=True)
        ):
            raise ArithmeticError("unverified reader control")
        interventions.update(
            swapped=alt,
            missing=[DecimalReturn("unavailable")] * len(items),
            invalid=[runtime.engine.run((), ())] * len(items),
        )
    qs = questions(runtime, items)
    results = {}
    traces = {}
    for name, payload in interventions.items():
        replies = runtime.generate(qs, opts, mode=name, provided=payload)
        scores = []
        traces[name] = []
        for (root, index, c), p, r in zip(items, payload, replies, strict=True):
            if r.execution != p or r.source != name or r.program:
                raise ValueError("reader intervention mixed with generated tape")
            faithful = p.status == "ok" and r.text == str(p.value) and r.terminated
            scores.append(
                dict(
                    terminated=r.terminated,
                    original=r.text == c.answer and r.terminated,
                    faithful=faithful,
                    sign="missing"
                    if p.value is None
                    else ("negative" if p.value < 0 else "nonnegative"),
                    magnitude=len(str(abs(p.value))) if p.value is not None else None,
                    family=c.family,
                )
            )
            traces[name].append(dict(root=root, index=index, **asdict(r)))
        results[name] = dict(
            termination=count(scores, "terminated"),
            retained_original=count(scores, "original"),
            faithful=count(scores, "faithful") if name in ("verified", "swapped") else None,
            seconds=sum(r.seconds for r in replies),
        )
        if name in ("verified", "swapped"):
            results[name].update(
                by_sign=by(scores, "sign", "faithful"),
                by_digits=by(scores, "magnitude", "faithful"),
                by_family=by(scores, "family", "faithful"),
            )
    return results, traces


def comparison(primary, secondary):
    a = [r for r in primary if r["needed"]]
    b = [r for r in secondary if r["needed"]]
    result = dict(
        success=paired(primary, secondary),
        strict=paired(a, b, "strict"),
        first=paired(a, b, "first"),
        recall=paired(a, b, "called"),
    )
    direct = [r for r in secondary if not r["needed"]]
    if direct:
        result.update(
            direct=paired(primary, direct, "clean"), false_calls=paired(primary, direct, "called")
        )
    wording = [r for r in b if r["wording"] in ("op3.5", "op3.6")]
    if wording:
        result["ordered"] = paired(primary, wording, "strict")
    return result


def transitions(rows, cases):
    """Require both sides of a real change. A pair with no visible change is reported separately."""
    states = defaultdict(list)
    ids = {(i, j): c for i, j, c in cases}
    for r in rows:
        if r["family"] in ("temporal", "comparison"):
            states[r["root"]].append(r)
    groups = []
    for i, group in states.items():
        if len(group) != 4:
            raise ValueError("incomplete conditional scenario")
        direct = [ids[i, r["index"]] for r in group if not ids[i, r["index"]].tape]
        unavailable = any(c.answer == "unknown" for c in direct)
        if unavailable:
            kind = "missing-response"
        elif any(r.get("distance") == "absent" for r in group):
            kind = "missing-fallback"
        else:
            kind = "distinct" if direct[0].answer != direct[1].answer else "equal"
        groups.append(
            dict(
                family=group[0]["family"],
                kind=kind,
                complete=all(r["ok"] for r in group),
                selection=all(r["ok"] for r in group if not r["needed"]),
                scale=group[0]["scale"],
            )
        )
    return {
        family: dict(
            by_kind=by(part, "kind", "complete"),
            by_scale=by(part, "scale", "complete"),
            lookup=by(part, "kind", "selection"),
        )
        for family in ("temporal", "comparison")
        if (part := [r for r in groups if r["family"] == family])
    }


def assess(runtime, cases, policy, *, full=False, controls=False, maximum=16):
    ordinary = [item for item in cases if not item[2].supplied]
    opts = options(policy, max_new=maximum)
    primary, traces = execute(runtime, ordinary, opts, teacher=True)
    results = dict(autonomous=summarize(primary), transitions=transitions(primary, ordinary))
    raw = dict(autonomous=traces, scores=primary)
    required = [item for item in ordinary if item[2].required]
    marker, raw["marker"] = execute(runtime, required, opts, marker=True, teacher=True)
    results.update(marker=summarize(marker), marker_changes=comparison(primary, marker))
    results["reader"], raw["reader"] = reading(runtime, cases, opts, controls=controls)
    if full:
        for label, change in (
            ("one", dict(depth=1)),
            ("three", dict(depth=3)),
            ("without_carry", dict(carry=False)),
            ("without_comparison", dict(comparison=False)),
            ("without_time", dict(temporal=False)),
            ("first_pass", dict(first=True)),
            ("irrelevant_time", dict()),
        ):
            altered = (
                [(i, j, alter_clock(c)) for i, j, c in ordinary]
                if label == "irrelevant_time"
                else ordinary
            )
            other, raw[label] = execute(runtime, altered, replace(opts, **change))
            results[label] = dict(
                summary=summarize(other),
                changes=comparison(primary, other),
                transitions=transitions(other, altered),
            )
    return results, raw


def practical(runtime, policy, *, limit=96):
    data = read(home() / "practical.json")
    verify(data, runtime.tokenizer)
    output = []
    numbers = []
    observations = []
    for i, item in enumerate(data["examples"]):
        task = item["task"]
        prompt = item["text"]
        clock = Clock(item.get("utc"), item.get("elapsed"))
        opts = options(policy, max_new=limit if "answer" not in item else 16)
        if task in ("language", "python"):
            text = runtime.complete(prompt, opts)
            output.append(dict(index=i, task=task, continuation=text))
            observations.append(dict(task=task, empty=not text.strip(), repeated=repetition(text)))
        else:
            r = runtime.answer(prompt, clock, opts)
            output.append(dict(index=i, task=task, **asdict(r)))
            if "answer" in item:
                q = request(runtime.tokenizer, prompt, clock)
                ref = Case(
                    task,
                    prompt,
                    q.extraction.values,
                    (),
                    clock,
                    item["answer"],
                    tape=tuple(map(tuple, item["program"])),
                    wording=task,
                )
                numbers.append(strict(runtime.engine, ref, r, i, 0))
            else:
                observations.append(
                    dict(
                        task=task,
                        empty=not r.text.strip(),
                        repeated=repetition(r.text),
                        called=r.called,
                        terminated=r.terminated,
                    )
                )
    times = [r["latency"] for r in numbers]
    summary = dict(
        quantitative=summarize(numbers),
        correct=by(numbers, "family", "ok"),
        empty=by(observations, "task", "empty"),
        repetition=by(observations, "task", "repeated"),
        instruction_termination=count(
            observations, "terminated", lambda x: x["task"] == "instruction"
        ),
        instruction_call=count(observations, "called", lambda x: x["task"] == "instruction"),
        median_seconds=statistics.median(times),
        max_seconds=max(times),
    )
    return summary, output


def repetition(text):
    words = text.split()
    grams = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
    return max(grams.values(), default=0) >= 3
