"""Exploratory Standard parent contrasts. Keep related views with their original root."""

from collections import Counter, defaultdict
from dataclasses import replace, asdict
import re

from cahokia.iii.artifacts import sign
from cahokia.iii.batch import encode, operands
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, NAMES, statement
from cahokia.iii.protocol import TOKENS, intervals
from cahokia.iii.scoring import grade
from scripts.iii_foundation.binding import panel
from scripts.iii_foundation.readout import pairs
from scripts.iii_foundation.scoring import continuation

VERSION = "iii-context-contrasts-v1"


def record_variants(p):
    # First display, both directions, from the two-record familiar panel.
    for j in range(4):
        e = p.events[j]
        found = re.findall(r"\b([a-z]+)=(-?[0-9]+)", e.text)
        names = [k for k, _ in found]
        spare = next(k for k in NAMES["train"] if k not in names)
        a, b = operands(e)
        for variant in ("same_value", "stale", "absent"):
            if variant == "same_value":
                text = f"{spare}={a}. " + e.text
            elif variant == "stale":
                text = f"{names[0]}={b}. Now " + e.text
            else:
                if e.required:
                    continue
                text = f"{names[0]}={a}; {names[1]}={b}. Find {spare}. Say unknown if absent."
                if j == 0:
                    yield variant, replace(e, text=text, answer="unknown")
                continue
            tape = tuple((op, x + 1, y + 1) for op, x, y in e.program)
            changed = replace(e, text=text, program=tape)
            if operands(changed)[1:] != (a, b):
                raise ArithmeticError("shifted distractor")
            yield variant, changed

        # Same instruction semantics, additive non-operative nonce or arithmetic word.
        for word in ("table", "minus", "plus", "times"):
            text = e.text.replace(" minus ", " reduced by ") + f" Ignore the word {word}."
            yield "irrelevant_" + word, replace(e, text=text)


def panels(cfg, tok, engine):
    for condition, p in panel(cfg, tok, engine):
        if condition != "familiar":
            continue
        cases = []
        for variant, e in record_variants(p):
            encode(e, tok, engine, cfg.training.event_length)
            for mode in (
                ("autonomous", "marker", "verified")
                if e.required and variant in ("stale", "same_value")
                else ("autonomous",)
            ):
                cases.append((variant, e, mode))
        yield "records", p.identity, cases
    for plan, a, b in pairs(cfg, tok, engine):
        cases = []
        for source in (a, b):
            u, v = source.event.supplied
            op = source.event.program[0][0]
            # Same value, metadata, clock and independent executable reference as neutral echo.
            e = Event(
                source.event.root,
                "visible",
                source.event.member,
                f"Find {statement(op,u,v)}.",
                source.event.clock,
                source.event.answer,
                source.event.program,
            )
            changed = encode(e, tok, engine, cfg.training.event_length)
            if operands(e) != (u, v) or changed.payload != source.payload:
                raise ArithmeticError("verified echo context drift")
            cases.extend([("visible", e, "verified"), ("visible", e, "autonomous")])
        yield "echo", plan.identity, cases


def scope(cfg, tok, engine):
    roots = []
    total = 0
    for family, digest, cases in panels(cfg, tok, engine):
        roots.append((family, digest, [(v, asdict(e), mode) for v, e, mode in cases]))
        total += len(cases)
    if len(roots) != 128 or total != 64 * (16 + 1 + 16 + 4):
        raise ArithmeticError("missing context contrast")
    return dict(
        protocol=VERSION,
        panel=fingerprint(roots),
        depth=2,
        blocks=len(roots),
        presentations=total,
    )


def evaluate(model, tok, engine, context, expected, guard):
    from cahokia.iii.inference import intervention
    from .probes import record

    if expected != scope(model.config, tok, engine):
        raise ValueError("wrong context scope")
    neutral_parent, _ = record("confidence")
    neutral = {r["scenario"]: r for r in neutral_parent["report"]["roots"]}
    if context["checkpoint"] != neutral_parent["binding"]["checkpoint"]:
        raise ValueError("changed context parent")
    views = []
    for family, digest, cases in panels(model.config, tok, engine):
        rows = []
        for variant, event, mode in cases:
            guard()
            response = intervention(
                model, tok, engine, event, mode, depth=2, limit=TOKENS, guard=guard
            )
            scored = grade(event, response, engine)
            if family == "echo":
                # For the second member both operands are visible in their own right.
                key = "verified" if len(rows) < 2 else "swapped"
                scored["neutral"] = neutral[digest][key]["free"]
                scored["visible"] = dict(
                    continuation(event.answer, response.text, response.stop)
                )
            rows.append(dict(scored, variant=variant))
        views.append(dict(family=family, scenario=digest, rows=rows))
    return sign(dict(binding=context, scope=expected, views=views))


def summarize(report):
    cells = defaultdict(Counter)
    changes = defaultdict(list)
    for root in report["views"]:
        paired = defaultdict(list)
        for row in root["rows"]:
            mode = row["condition"]
            if root["family"] == "records":
                task = "use" if row["required"] else "get"
                part = f'{row["variant"]}/{task}/{mode}'
                c = cells[part]
                c.update(
                    n=1,
                    called=int(row["called"]),
                    computed=int(row["computed"]),
                    supported=int(row["robust"]),
                    joint=int(row["joint"] and row["robust"]),
                    exact=int(row["exact"]),
                    clean=int(row["clean"]),
                    accidental=int(row["equivalent"] == "accidental"),
                )
                if part.startswith("irrelevant_"):
                    paired[part].append(int(row["called"]))
            else:
                a, b = row["neutral"], row["visible"]
                for key in (
                    "all",
                    "short" if any(k in a for k in ("width1", "width2", "width3")) else "long",
                ):
                    cells[key + "/" + mode].update(
                        n=1,
                        exact=b["exact"],
                        neutral=a["exact"],
                        corrected=int(b["exact"] and not a["exact"]),
                        regressed=int(a["exact"] and not b["exact"]),
                        early=b.get("first/premature", 0),
                        repeated=b.get("repeated_previous", 0),
                        called=int(row["called"]),
                        supported=int(row["robust"]),
                        joint=int(row["robust"] and row["joint"]),
                    )
                if mode == "verified":
                    paired["visible"].append(b["exact"] - a["exact"])
        for k, v in paired.items():
            if k.startswith("irrelevant_"):
                baseline = paired["irrelevant_table/" + k.split("/", 1)[1]]
                changes[k].append((sum(v) - sum(baseline)) / 2)
            else:
                changes[k].append(sum(v) / 2)
    if (
        len(report["views"]) != 128
        or not changes
        or any(len(v) != 64 for v in changes.values())
    ):
        raise ValueError("unpaired context comparison")
    return dict(totals=cells, changes={k: intervals(v, k) for k, v in changes.items()})
