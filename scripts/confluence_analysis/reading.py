"""Read the unmodified numeric selector and first divergent token on verified returns."""

from collections import Counter, defaultdict
from cahokia.iii.config import END, SIGN
from cahokia.iii.protocol import TOKENS
from cahokia.iii.scoring import INTEGER, grade
from .behavior import Observe


def classify(target, generated, roles, stopped):
    negative = target.startswith("-")
    digits = target.lstrip("-")
    count = len(digits)
    ideal = ([SIGN] if negative else []) + list(reversed(range(count))) + [END]
    emitted = generated.lstrip("-")
    numeric = INTEGER.fullmatch(generated) is not None
    if not roles or not INTEGER.fullmatch(target):
        raise ValueError("missing decimal states")
    first = next(
        (
            i
            for i, (expected, actual) in enumerate(zip(ideal, roles))
            if expected != actual
        ),
        None,
    )
    mismatch = next(
        (i for i, (a, b) in enumerate(zip(target, generated)) if a != b),
        min(len(target), len(generated)),
    )
    correct = stopped and generated == target
    chosen = roles[mismatch] if mismatch < len(roles) else None
    return dict(
        n=1,
        exact=int(correct),
        digits=count,
        negative=int(negative),
        canonical=int(numeric),
        sign=int(numeric and generated.startswith("-") == negative),
        short=int(numeric and len(emitted) < count),
        long=int(numeric and len(emitted) > count),
        prefix_short=int(
            numeric and len(emitted) < count and target.startswith(generated)
        ),
        stopped=int(stopped),
        last_end=int(roles[-1] == END),
        start_digit=int(len(roles) > negative and roles[int(negative)] == count - 1),
        sign_role=int(negative and roles[0] == SIGN),
        complete_selection=int(ideal == list(roles)),
        exact_wrong_selection=int(correct and ideal != list(roles)),
        early_end=int(
            first is not None and roles[first] == END and first < len(ideal) - 1
        ),
        first_error_role=int(
            not correct and chosen is not None and chosen != ideal[mismatch]
        ),
        first_error_end=int(not correct and chosen == END and mismatch < len(target)),
        aligned_until_error=int(
            not correct and chosen is not None and (first is None or first > mismatch)
        ),
    )


def collect(net, tok, engine, roots, records, guard):
    from cahokia.iii.inference import intervention

    by = defaultdict(Counter)
    for events, known in zip(roots, records, strict=True):
        for e, r in zip(events, known, strict=True):
            view = Observe(net)
            reply = intervention(
                view, tok, engine, e, "verified", depth=2, limit=TOKENS, guard=guard
            )
            row = grade(e, reply, engine)
            if (
                any(
                    row[k] != r["verified"][kk]
                    for k, kk in (("exact", "exact"), ("stopped", "terminated"))
                )
                or row["numeric"]["magnitude"] != r["verified"]["magnitude"]
                or row["numeric"]["length"] != r["verified"]["width"]
            ):
                raise ArithmeticError("unmatched verified replay")
            data = classify(e.answer, reply.text, view.roles, row["stopped"])
            w = str(data.pop("digits"))
            if int(w) != r["width"]:
                raise ValueError("wrong decimal width")
            for key in ("all", w, w + ("/neg" if data["negative"] else "/nonnegative")):
                by[key].update(data)
    if by["all"]["n"] != 896:
        raise ValueError("missing numerical states")
    return dict(by)
