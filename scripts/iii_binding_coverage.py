"""Recount design support from the Binding seal and public generators. No model or corpus."""

from collections import Counter, defaultdict
import json
import re

from cahokia.iii.artifacts import check, sign
from cahokia.iii.events import scenario
from cahokia.iii.protocol import Review, arrange
from cahokia.iii.schedule import FAMILIES
from scripts import iii_binding_report as pause
from scripts.binding import custody, curriculum, material
from scripts.confluence_next.recipe import config
from scripts.retention import development

NAME = "iii-binding-coverage"
PAUSE = "215a4a2655425452651c2846069658ab2a51974acb8745ce419d3bce806c4d1d"
KEYWORD = re.compile(r"\b(plus|minus|sum|times|add|subtract)\b")
SPLITS = ("development", "transfer")


def conditional(rows, counts):
    """Separate explicit thresholds from sign tests before pooling inequalities."""
    for e in rows:
        _, _, relation, test, *_ = material.branch(e)
        if test in ("positive", "negative"):
            kind = "sign"
        else:
            kind = "threshold"
            limit = int(test.split()[-1])
            value = int(material.CONDITION.search(e.text).groups()[-1])
            if value - limit not in (-1, 0):
                raise ValueError("changed numerical offset support")
        counts[kind][relation] += 1


def clock(rows, counts):
    """Count the optimum when only direction and missingness are available."""
    if [e.member for e in rows] != ["before", "equal", "after", "missing"]:
        raise ValueError("changed elapsed-time quartet")
    ages = [e.clock.elapsed for e in rows]
    if ages != [ages[1] - 1, ages[1], ages[1] + 1, None] or len({e.text for e in rows}) != 1:
        raise ValueError("unmatched time comparison")
    a, b, c, missing = (e.answer for e in rows)
    if a == b or b != c or missing in (a, b):
        raise ValueError("wrong decision boundary")
    (direction,) = [k for k in ("below", "at least") if f" {k} " in rows[0].text]
    counts[direction] += 1
    best = max(Counter(e.answer for e in rows[:3]).values()) + 1
    counts.update(groups=1, rows=4, majority=best, complete=int(best == 4))


def training(seal):
    coverage = defaultdict(Counter)
    conditions = defaultdict(Counter)
    times = Counter()
    seed = config().seed
    if any(k.split("/")[0] in ("time", "conditional") for k in seal["rejected"]):
        raise ValueError("first rendering does not establish admitted coverage")
    for a in curriculum.assignments().values():
        if a.variant or a.family not in ("conditional", "time"):
            continue
        groups = curriculum.render(seed, a.family, a.world, a.count, 0)
        material.check_world(a.family, dict(enumerate(groups)), coverage[a.family])
        for g in groups:
            if a.family == "conditional":
                conditional(g, conditions)
            else:
                clock(g, times)
    for k in ("conditional", "time"):
        if dict(coverage[k]) != seal["coverage"][k]:
            raise ValueError("different sealed support")
    records = seal["coverage"]["records"]
    routes = {}
    for arm in ("control", "candidate"):
        d = seal["shortcuts"][arm]["routing"]["keyword"]
        cells = d["cells"]
        if (
            sum(max(c.values()) for c in cells.values()) != d["hits"]
            or sum(sum(c.values()) for c in cells.values()) != d["total"]
            or d["total"] != 50112
        ):
            raise ValueError("different routing association")
        routes[arm] = d
    return dict(
        conditional=dict(conditions),
        linked_time=dict(times),
        other_time_rows=seal["labels"]["time"]["rows"] - times["rows"],
        revised={k: v for k, v in records.items() if k.startswith("role/")},
        routing=routes,
    )


def panel(split, retry=0):
    """Count template factors only. A rendering is not an admitted response or a model score."""
    if split not in SPLITS:
        raise ValueError("outside development and transfer")
    cfg = config()
    spec = Review(split=split)
    conditions = defaultdict(Counter)
    times = Counter()
    references = Counter()
    cues = defaultdict(Counter)
    absent = Counter()
    reduction = defaultdict(Counter)
    for family in FAMILIES:
        for i in range(spec.roots):
            events = scenario(cfg.seed, split, family, i, retry=retry)
            if family == "conditional":
                conditional(events, conditions)
            elif family == "time":
                clock(events, times)
            elif family == "records":
                for e in events:
                    if e.required:
                        ((op, a, b),) = e.program
                        if (a == 2) + (b == 2) != 1:
                            raise ValueError("unrecognized current-record operand")
                        side = "left" if a == 2 else "right"
                        references[f"role/{op}/{side}"] += 1
            for j, mode, _ in arrange(cfg, spec, family, i, events).requests:
                if mode != "autonomous":
                    continue
                e = events[j]
                present = bool(KEYWORD.search(e.text))
                cues[str(present)]["call" if e.required else "direct"] += 1
                if e.required and not present:
                    absent[family] += 1
                if e.required and family == "reduction":
                    reduction[e.member][str(present)] += 1
    if (
        sum(references.values()) != 128
        or times["groups"] != 64
        or sum(sum(c.values()) for c in conditions.values()) != 256
        or sum(c["direct"] for c in cues.values()) != 1216
        or sum(c["call"] for c in cues.values()) != 1408
    ):
        raise ValueError("changed native design")
    return dict(
        protocol=spec.identity,
        conditional=dict(conditions),
        time=dict(times),
        revised=dict(references),
        keyword=dict(cues),
        unmarked_required=dict(absent),
        reduction=dict(reduction),
    )


def history(design, reference, profile):
    """Infer intersections only for homogeneous cells or unanimous measured outcomes."""
    missed = design["unmarked_required"]
    reductions = design["reduction"]
    cues = design["keyword"]
    if (
        reference["protocol"] != design["protocol"]
        or set(missed) != {"edit", "integrated", "reduction"}
        or any(len(v) != 1 or sum(v.values()) != 64 for v in reductions.values())
        or sum(c.get("False", 0) for c in reductions.values()) != missed["reduction"]
        or cues["True"].get("direct", 0)
        or sum(missed.values()) != cues["False"]["call"]
    ):
        raise ValueError("cannot identify keyword strata")
    out = {}
    for label, era in (("parent", "before"), ("control", "after")):
        d = profile[era]
        programs = d["programs"]
        edit, integrated = (programs[f + "/required"]["section"] for f in ("edit", "integrated"))
        route = d["routing"]
        if (
            edit["calls"] != edit["n"]
            or edit["n"] != 256
            or integrated["n"] != missed["integrated"]
            or route["required"]["n"] != 1408
        ):
            raise ValueError("partial support in a mixed or missing cell")
        against = dict(edit=missed["edit"], integrated=integrated["calls"], reduction=0)
        for member, cells in reductions.items():
            obs = programs["reduction/required/" + member]["section"]
            if obs["n"] != 64 or not 0 <= obs["calls"] <= obs["n"]:
                raise ValueError("wrong reduction denominator")
            if "False" in cells:
                against["reduction"] += obs["calls"]
        present = route["required"]["calls"] - sum(against.values())
        false = route["binding"]["calls"] + route["other_direct"]["calls"]
        if not 0 <= present <= cues["True"]["call"] or not 0 <= false <= cues["False"]["direct"]:
            raise ValueError("impossible call intersection")
        out[label] = dict(calls_without=against, calls_with=present, direct_calls=false)
    return out


def collect():
    source = pause.verify(check(development.publication(pause.NAME), PAUSE))
    previous = check(development.publication("iii-extension-result"), custody.RESULT)
    designs = {k: panel(k) for k in SPLITS}
    return sign(
        dict(
            version=NAME,
            prior=previous["identity"],
            source=PAUSE,
            revision=pause.SOURCE,
            material=pause.MATERIAL,
            training=training(source["material"]),
            panels=designs,
            historical={
                k: history(designs[k], previous[k], previous["diagnostics"][name])
                for k, name in zip(SPLITS, ("standard", "transfer"), strict=True)
            },
        )
    )


if __name__ == "__main__":
    print(json.dumps(collect(), sort_keys=True, indent=2, allow_nan=False))
