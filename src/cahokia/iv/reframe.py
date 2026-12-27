"""Rephrase verified training worlds without borrowing any held-out requests."""

from dataclasses import replace

from cahokia.compute.decimal import DecimalReturn
from .batch import encode
from .features import clock_nodes
from .material import prompt_hash
from .worlds import World, Retry, phrase, rng


def original(tokenizer, rows, phase, index, group, limit):
    """Recover the accepted draw from its actual wire text, including length rejections."""
    key = (phase, index, group)
    extra = {128: 0, 256: 4, 512: 13, 1024: 24}[limit]
    if extra and group != index % 4:
        extra = rng("extra", key).randrange(extra + 1)
    texts = tuple(
        tokenizer.decode(list(r.request.tokens[1:-2]), skip_special_tokens=False) for r in rows
    )
    for trial in range(160):
        w = World("train", (key, trial), rows[0].family, phase, extra)
        try:
            cases = w.render()
        except Retry:
            continue
        if tuple(c.text for c in cases) == texts and all(
            c.clock == r.request.clock
            and c.values == r.request.extraction.values
            and c.entities == r.entities
            and c.direct == r.direct
            and (c.tape if c.required else ()) == r.program
            and (not c.supplied or c.supplied == (r.result.value,))
            for c, r in zip(cases, rows, strict=True)
        ):
            return w, cases
    raise ValueError("could not recover a sealed training draw")


def name_spans(t, w, c, item):
    """Known fact boundaries, with both pre- and post-numeral names. No inference parser."""
    if w.family not in ("operations", "revision", "register", "temporal", "comparison"):
        return ()
    encoded = t.encode(c.text, add_special_tokens=False)
    if tuple(encoded.ids) != item.request.tokens[1:-2]:
        raise ValueError("name annotations on a different wire")
    spans = []
    for j, fact in enumerate(w.facts):
        name = w.names[c.entities[j]]
        start = c.text.index(fact)
        stop = start + len(fact)
        literal = item.request.extraction.spans[j]
        if not start <= literal.start < literal.end <= stop or fact.count(name) != 1:
            raise ValueError("ambiguous fact owner")
        lo = start + fact.index(name)
        hi = lo + len(name)
        slots = [k + 1 for k, (a, b) in enumerate(encoded.offsets) if lo < b and a < hi]
        recovered = t.decode([item.request.tokens[k] for k in slots], skip_special_tokens=False)
        if recovered.strip() != name:
            raise ValueError("identifier alignment")
        spans.append((slots[0], slots[-1] + 1))
    return tuple(spans)


def binary_phrase(op, a, b, style):
    """Each syntactic frame supports every binary operation."""
    variants = {
        2: (
            f"adding {b} to {a}",
            f"{a} is raised by {b}",
            f"{a} and {b} are added together",
            f"{a} with {b} added",
            f"the sum obtained by adding {a} to {b}",
        ),
        3: (
            f"subtracting {b} from {a}",
            f"{a} is reduced by {b}",
            f"{b} is subtracted from {a}",
            f"{a} after a deduction of {b}",
            f"the amount left if you take {b} away from {a}",
        ),
        4: (
            f"multiplying {a} by {b}",
            f"{a} is scaled by a factor of {b}",
            f"{b} is multiplied by {a}",
            f"{a} times as much as {b}",
            f"the amount for {b} groups of {a} each",
        ),
        5: (
            f"taking the sign of {a} minus {b}",
            f"you compare {a} to {b} and report the sign",
            f"the sign of {a} minus {b} is taken",
            f"the comparison sign ({a} relative to {b})",
            f"the sign obtained by taking {b} away from {a}",
        ),
        6: (
            f"choosing the smaller of {a} and {b}",
            f"only the lower of {b} and {a} is kept",
            f"the minimum of {a} and {b} is selected",
            f"the lower of {a} and {b}",
            f"the smaller entry in the pair {b}, {a}",
        ),
        7: (
            f"choosing the larger of {a} and {b}",
            f"only the higher of {b} and {a} is kept",
            f"the maximum of {a} and {b} is selected",
            f"the higher of {a} and {b}",
            f"the larger entry in the pair {b}, {a}",
        ),
    }
    return ("the result of ", "the result when ", "the result when ", "", "")[style] + variants[op][
        style
    ]


def new_subject(w, c):
    """Keep a matched grammatical frame across reversals and opcode contrasts."""
    r = w.r("shared-frame")
    style = r.randrange(7)
    if not c.required or style >= 5:
        return None
    op, a, b = c.tape[0]
    if w.family == "register":
        if op != 1:
            return None
        x = w.names[w.entities[a]]
        if len(c.tape) == 1:
            return (
                f"the result of loading {x}",
                f"the result when {x} is loaded",
                f"the result when you load {x} without changing it",
                f"the calculator output after loading {x}",
                f"the value after loading {x}",
            )[style]
        if c.tape[1][:2] != (3, 32):
            raise ValueError("unrecognized load program")
        y = w.names[w.entities[c.tape[1][2]]]
        return (
            f"the result of loading {x} and then removing {y}",
            f"the result when you load {x} and then subtract {y}",
            f"the result when {x} is loaded first and then reduced by {y}",
            f"the balance after loading {x} and subtracting {y}",
            f"the amount left after you load {x}, then take away {y}",
        )[style]
    if w.family not in ("operations", "revision", "temporal", "comparison"):
        return None

    def argument(addr):
        entity = w.entities[addr]
        if w.family in ("temporal", "comparison") and entity != 2:
            return "the selected value"
        old = addr != w.position(entity)
        # On an untouched name, preserve an explicit original request where observable.
        if w.position(entity, True) == w.position(entity):
            old = w.describe(entity, True) in c.text
        if w.position(entity, old) != addr:
            raise ValueError("unrenderable intermediate revision")
        return w.describe(entity, old)

    return binary_phrase(op, argument(a), argument(b), style)


def reword(w, c):
    subject = new_subject(w, c)
    if subject is None:
        return c
    lead, found, _ = c.text.rpartition(w.directive + " ")
    if not found:
        raise ValueError("unmatched training directive")
    return replace(c, text=lead + phrase(w.directive, subject), wording="shared-frame")


def clock_pair(w, cases):
    """Keep most boundary pairs. Set aside matched irrelevant-clock controls."""
    if w.family != "temporal" or w.r("irrelevant-control").randrange(8):
        return cases
    source = cases[0].relation[0]
    times = [clock_nodes(c.clock)[source - 32] for c in cases]
    if None in times:
        return cases
    use = w.r("invariant-side").choice(sorted(set(times)))
    target = [c for c, x in zip(cases, times, strict=True) if x == use]
    if len(target) != 2 or sum(c.required for c in target) != 1:
        raise ValueError("incomplete temporal contrast")
    t = target[0].clock
    other = (
        replace(t, utc=None if t.utc is not None else 1720501213)
        if source == 32
        else replace(t, elapsed=None if t.elapsed is not None else 37)
    )
    return tuple(
        next(replace(c, clock=other) for c in target if c.required == original.required)
        if x != use
        else original
        for original, x in zip(cases, times, strict=True)
    )


def transform(t, engine, before, phase, index, j, limit, deny, audit):
    w, cases = original(t, before, phase, index, j, limit)
    trials = clock_pair(w, cases)
    amended = tuple(reword(w, c) for c in trials)
    if len({(c.text, c.clock, c.supplied) for c in amended}) != len(amended):
        audit.rejections["duplicate_rewording"] += 1
        amended = trials
    if any(prompt_hash(c.text) in deny for c in amended):
        raise ValueError("reserved practical question")
    try:
        rows = [encode(c, t, engine, limit) for c in amended]
    except Retry as e:
        if str(e) != "length":
            raise
        audit.rejections["rephrase_length"] += 1
        amended = trials
        rows = [encode(c, t, engine, limit) for c in amended]
    for i, (c, item, old) in enumerate(zip(amended, rows, before, strict=True)):
        if trials[i] == cases[i] and replace(item, request=old.request) != old:
            raise ValueError("unexpected change to a verified reference")
        if c.text != cases[i].text:
            audit.tables["rewritten"][w.family] += 1
        rows[i] = replace(item, names=name_spans(t, w, c, item))
    if w.family == "temporal" and trials != cases:
        audit.tables["temporal_pairs"]["irrelevant"] += 1
    elif w.family == "temporal":
        audit.tables["temporal_pairs"]["original"] += 1
    return list(amended), rows


def failures(t, engine, groups, phase, index, limit, audit):
    """One supplied lane per reading world. Pair on the wire, including the chosen clock."""
    programs = [
        (c, r)
        for cases, rows in groups
        for c, r in zip(cases, rows, strict=True)
        if r.program and r.length <= limit - 3
    ]
    for j, (cases, rows) in enumerate(groups):
        if rows[0].family != "reading":
            continue
        r = rng("failure", phase, index, j)
        i, keep = r.sample([k for k, x in enumerate(rows) if x.supplied], 2)
        source, valid = (
            programs.pop(r.randrange(len(programs)))
            if programs and r.getrandbits(1)
            else (cases[keep], rows[keep])
        )
        choice = r.getrandbits(1)
        payload = DecimalReturn("unavailable") if choice else engine.run((), ())
        if payload.status != ("unavailable" if choice else "invalid") or payload.value is not None:
            raise ArithmeticError("unexpected executor status")
        c = replace(
            source,
            family="reading",
            tape=(),
            direct=-1,
            supplied=(),
            answer="unknown",
            wording=payload.status,
        )
        item = replace(
            encode(c, t, engine, limit), result=payload, supplied=True, names=valid.names
        )
        if (
            item.length > limit
            or item.request != valid.request
            or not valid.result
            or valid.result.status != "ok"
            or item.places
            or item.answer == valid.answer
        ):
            raise ValueError("invalid return contrast")
        cases[i], rows[i] = c, item
        audit.tables["return_pairs"][payload.status + ":" + source.family] += 1
