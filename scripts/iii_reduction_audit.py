"""Public evaluator stress test with real WASM. No trained model, fitted criteria or forecasts."""

from collections import Counter
import json

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.program import DIGEST
from cahokia.iii.artifacts import sign
from cahokia.iii.batch import operands
from cahokia.iii.events import scenario
from cahokia.iii.execution import support
from cahokia.iii.protocol import Review
from scripts import iii_program_audit as semantic
from scripts.confluence_next.recipe import config

NAME = "iii-reduction-audit"


def fold(op, addresses):
    """A legal left fold on the selected slots using previously written registers."""
    first, second, *others = addresses
    return ((op, first, second),) + tuple((op, 32 + i, j) for i, j in enumerate(others))


def stress(engine, event):
    xs = operands(event)
    ref = event.program
    op = ref[0][0]
    order = tuple(range(len(xs)))
    if op not in (6, 7) or ref != fold(op, order):
        raise ValueError("not a pure extremum")
    target = engine.run(ref, xs)
    if target.status != "ok" or str(target.value) != event.answer:
        raise ValueError("wrong reference value")
    reverse = fold(op, order[::-1])
    if semantic.audit(engine, ref, reverse, xs).category != "structural":
        raise ValueError("legal reversed fold was rejected")
    winner = xs.index(target.value)

    def accepted(short):
        actual = engine.run(short, xs)
        if actual.status != "ok" or actual.value != target.value:
            raise ValueError("different original value")
        legacy = support(engine, ref, short, xs)
        check = semantic.audit(engine, ref, short, xs)
        if check.category != "inequivalent" or check.witness is None:
            raise ValueError("no counterexample to a known omission")
        if legacy not in ("probed", "accidental"):
            raise ValueError("unexpected registered classification")
        return legacy == "probed"

    load = accepted(((1, winner, 32),))
    variants = [
        accepted(fold(op, order[:j] + order[j + 1 :]))
        for j, v in enumerate(xs)
        if v != target.value
    ]
    return dict(
        requests=1,
        ties=int(xs.count(target.value) > 1),
        reversed_proved=1,
        load_probed=int(load),
        omissions_tested=len(variants),
        omissions_probed=sum(variants),
        any_omission_probed=int(any(variants)),
        inequivalent=1 + len(variants),
    )


def public(engine, split):
    if split not in ("development", "transfer"):
        raise ValueError("only the two research namespaces")
    out = {k: Counter() for k in ("minimum", "maximum", "all")}
    cfg = config()
    spec = Review(split=split)
    for i in range(spec.roots):
        a, b, _, _ = scenario(cfg.seed, split, "reduction", i, retry=0)
        for name, e in (("minimum", a), ("maximum", b)):
            row = stress(engine, e)
            out[name].update(row)
            out["all"].update(row)
    if out["all"]["requests"] != 128:
        raise ValueError("changed number of extrema requests")
    return dict(protocol=spec.identity, counts=out)


def collect():
    engine = DecimalEngine()
    return sign(
        dict(
            version=NAME,
            wasm=DIGEST,
            retry=0,
            panels={k: public(engine, k) for k in ("development", "transfer")},
        )
    )


if __name__ == "__main__":
    print(json.dumps(collect(), sort_keys=True, indent=2, allow_nan=False))
