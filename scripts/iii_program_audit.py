"""Supplemental signed-i32 equivalence checks for archived programs. Never used by the scorer."""

from dataclasses import dataclass
from itertools import chain

from cahokia.compute import MIN_I32, MAX_I32
from cahokia.compute.program import validate
from cahokia.iii.execution import expression


@dataclass(frozen=True)
class Finding:
    category: str
    trials: int = 0
    witness: tuple | None = None


def normalize(tree):
    """Canonicalize pure extrema over expressions. Literal addresses remain distinct."""
    op, *args = tree
    if op in ("literal", "constant"):
        return tree
    children = tuple(map(normalize, args))
    if op in (6, 7):
        # Min and max are each associative, commutative and idempotent on signed i32.
        terms = {v for child in children for v in (child[1:] if child[0] == op else (child,))}
        if len(terms) == 1:
            return next(iter(terms))
        return (op, *sorted(terms, key=repr))
    if op in (2, 4):
        children = sorted(children, key=repr)  # Never reassociate checked arithmetic.
    return (op, *children)


def signature(program, n):
    """Bind the result and every possible overflow in program order, including dead writes."""
    value, _ = expression(program, n)
    checked = tuple(
        normalize(expression(program[: i + 1], n)[0])
        for i, (op, _, _) in enumerate(program)
        if op in (2, 3, 4)
    )
    return (normalize(value), checked)


def changes(xs):
    """Stress winners and omitted operands at fixed addresses. Include ties and signed limits."""
    n = len(xs)
    for base in (xs, (0,) * n, (1,) * n):
        yield base
        for i, x in enumerate(base):
            candidates = (
                (-17, 17)
                if base != xs
                else (x - 1, x + 1, 0 if x else -3, -17, 17, MIN_I32, MAX_I32)
            )
            for value in candidates:
                if MIN_I32 <= value <= MAX_I32:
                    yield (*base[:i], value, *base[i + 1 :])
    for i in range(n):
        yield xs[i:] + xs[:i]
    yield xs[::-1]
    for pair in ((-1, -1), (-1, 1), (MIN_I32, MAX_I32), (MAX_I32, 1), (MIN_I32, -1)):
        yield (pair * n)[:n]
        yield (pair[::-1] * n)[:n]


def literals(tree):
    if tree[0] == "literal":
        yield tree[1]
    elif tree[0] != "constant":
        for child in tree[1:]:
            yield from literals(child)


def audit(engine, reference, proposed, inputs):
    """Equivalence covers execution status and returned integer. Trace and cost may differ.

    A failed or unavailable execution never substitutes for a returned zero. Counterfactual
    support means no tested disagreement and a valid isolated effect for each referenced
    literal. Only the reference and structural classes give an all-input proof.
    """
    xs = tuple(inputs)
    if not validate(reference, xs):
        raise ValueError("invalid reference or inputs")

    def result(program, values):
        r = engine.run(program, values)
        return r.status, r.value

    baseline = result(reference, xs)
    if baseline[0] != "ok":
        raise ValueError("reference did not return a signed integer")
    if result(proposed, xs) != baseline:
        return Finding("inequivalent", 1, xs)
    if not validate(proposed, xs):
        raise ValueError("invalid proposed tape returned a value")
    if proposed == reference:
        return Finding("reference", 1)
    form = signature(reference, len(xs))
    if form == signature(proposed, len(xs)):
        return Finding("structural", 1)
    observed = {xs: baseline}
    for values in changes(xs):
        if values in observed:
            continue
        expected = result(reference, values)
        observed[values] = expected
        if result(proposed, values) != expected:
            return Finding("inequivalent", len(observed), values)

    # Within each stratum, vary just one address and require two different valid results.
    required = set(chain.from_iterable(literals(t) for t in (form[0], *form[1])))
    if required:
        for base in (xs, (0,) * len(xs), (1,) * len(xs)):
            if observed[base][0] != "ok":
                continue
            for values, actual in observed.items():
                if actual[0] == "ok" and actual != observed[base]:
                    changed = [
                        i for i, (a, b) in enumerate(zip(base, values, strict=True)) if a != b
                    ]
                    if len(changed) == 1:
                        required.discard(changed[0])
            if not required:
                return Finding("counterfactual", len(observed))
    return Finding("unresolved", len(observed))
