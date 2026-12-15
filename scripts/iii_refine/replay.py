"""Reconstruct omitted individual observations under the original cached Standard path."""

from collections import Counter
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import TOKENS, Review, panel
from cahokia.iii.scoring import grade
from .audit import population, baselines, check_legacy


class Observe:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.new_cache = wrapped.new_cache
        self.logits = wrapped.logits
        self.places = []

    def forward(self, *args, **kwargs):
        output = self.wrapped.forward(*args, **kwargs)
        if output.places is not None:
            self.places.append(output.places[0, -1].argmax().item())
        return output


def ask(model, tok, engine, event, guard, mode="autonomous", other=None, *, places=False):
    from cahokia.iii.inference import intervention

    use = Observe(model) if places else model
    response = intervention(
        use, tok, engine, event, mode, depth=2, limit=TOKENS, guard=guard, other=other
    )
    row = grade(event, response, engine, expected=other.answer if other else None)
    row.pop("seconds")
    return row, dict(
        program=response.execution.program if response.execution else None,
        value=response.execution.result.value if response.execution else None,
        text=response.text,
        first=response.first,
        places=use.places if places else [],
    )


def replay_development(model, tok, engine, old, guard, p, stats):
    from scripts.iii_select.model import Scorer

    parent, _ = baselines()
    changes = {}
    summaries = {}
    saved = old["fit-retention"]["retention"]
    plans = panel(model.config, tok, engine, Review())
    for arm in ("native", "marker", "pool"):
        roots = []
        observed = []
        for i, (plan, base) in enumerate(zip(plans, parent["roots"], strict=True)):
            if plan.identity != base["scenario"]:
                raise ValueError("unpaired panel")
            cells = []
            for (idx, mode, _), orig in zip(plan.requests, base["rows"], strict=True):
                if mode != "autonomous" or not orig["called"]:
                    cells.append(orig)
                    continue
                e = plan.events[idx]
                use = model if arm == "native" else Scorer(model, tok, e.text, arm, p[arm], stats)
                row, raw = ask(use, tok, engine, e, guard)
                if any(
                    row[k] != orig[k]
                    for k in ("member", "condition", "required", "called", "margin")
                ):
                    raise ValueError("changed unconditional decision")
                if arm == "native" and any(
                    row[k] != orig[k] for k in ("output", "tape", "exact", "robust", "equivalent")
                ):
                    raise ValueError("native replay failed")
                cells.append(row)
                observed.append(
                    dict(
                        index=i,
                        member=e.member,
                        **raw,
                        output=row["output"],
                        exact=row["exact"],
                        robust=row["robust"],
                        joint=row["joint"] and row["robust"],
                        status=row["status"],
                    )
                )
            roots.append(dict(base, rows=cells))
        value = population(roots)
        check_legacy(value, saved[arm])
        if arm != "native":
            for a, b in zip(changes["native"], observed, strict=True):
                x, y = a["program"], b["program"]
                if (
                    (a["index"], a["member"], a["first"]) != (b["index"], b["member"], b["first"])
                    or [s[0] for s in x] != [s[0] for s in y]
                    or x[1:] != y[1:]
                ):
                    raise ArithmeticError("outside first addresses")
            before = summaries["native"]["total"]
            corrected = dict(saved[arm]["checks"], clean=value["total"]["clean"] >= before["clean"])
            if corrected != saved[arm]["checks"] or all(corrected.values()) != saved[arm]["passed"]:
                raise ArithmeticError("gate requires review")
        summaries[arm] = value
        changes[arm] = observed
    return dict(
        counts=summaries, observations=changes, order=fingerprint([plan.identity for plan in plans])
    )


def replay_focus(model, tok, engine, old, guard, p, stats):
    from scripts.iii_select.material import batches, variants
    from scripts.iii_select.integrated import alternative
    from scripts.iii_select.model import Scorer

    material = old["fit-seal"]["material"]
    rows = dict(batches(material["specs"]))["base3"]
    expected = old["fit-integrated"]["arms"]["pool"]
    direct = {
        (s["root"], r.order, r.roles[0]): r.event
        for s in material["specs"]
        if s["split"] == "fresh" and len(s["values"]) == 3
        for r in variants(s, "direct")
    }
    reads = {}
    events = []
    totals = Counter()
    by_root = Counter()
    checks = Counter()
    for i, r in enumerate(rows):
        e = r.event
        key = (e.root, r.order, r.roles[0])
        if key not in reads:
            d = direct[key]
            v, raw = ask(model, tok, engine, d, guard)
            reads[key] = dict(
                clean=v["clean"],
                called=v["called"],
                output=v["output"],
                text=raw["text"],
                target=d.answer,
            )
        row, raw = ask(
            Scorer(model, tok, e.text, "pool", p["pool"], stats), tok, engine, e, guard, places=True
        )
        if not row["called"] or not row["robust"] or str(raw["value"]) != e.answer:
            raise ValueError("changed supported execution")
        matched = bool(row["joint"] and reads[key]["clean"])
        by_root[e.root] += matched
        totals.update(
            joint=int(row["joint"]), supported=int(row["robust"]), stopped=int(row["stopped"])
        )
        observed = dict(
            root=e.root,
            order=r.order,
            roles=r.roles,
            target=e.answer,
            matched=matched,
            direct=reads[key],
            exact=row["exact"],
            stop=row["stop"],
            output=row["output"],
            **raw,
        )
        if i % 36 in (0, 2):
            for mode, other in (("verified", None), ("swapped", alternative(e))):
                test, sup = ask(model, tok, engine, e, guard, mode, other, places=True)
                observed[mode] = dict(
                    sup,
                    target=other.answer if other else e.answer,
                    exact=test["exact"],
                    stop=test["stop"],
                )
                if mode == "verified" and test["output"] != row["output"]:
                    raise ValueError("changed genuine result")
            checks.update(
                n=1,
                genuine=int(observed["verified"]["exact"]),
                swapped=int(observed["swapped"]["exact"]),
                both=int(observed["verified"]["exact"] and observed["swapped"]["exact"]),
            )
        events.append(observed)
    before = expected["tasks"]["base3"]
    if (
        fingerprint(list(by_root)) != before["order"]
        or list(by_root.values()) != before["per_root"]
        or any(before["auto"][k] != v for k, v in totals.items())
        or checks != expected["verified"]
        or len(events) != 2304
        or len(reads) != 1152
    ):
        raise ValueError("unmatched primary")
    return events


def replay(model, corpus, engine, old, guard):
    from scripts.iii_select.learn import load

    p, stats = load(old["fit-auxiliary"]["parameters"])
    args = model, corpus.tokenizer, engine, old, guard, p, stats
    return dict(development=replay_development(*args), focused=replay_focus(*args))
