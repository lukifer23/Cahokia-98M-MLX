"""Disjoint development roots and qualitative prompts. No model import or protected data."""

from collections import Counter
from dataclasses import asdict
from itertools import product

from cahokia.iii.batch import RejectGroup, arithmetic, operands, verify_event
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, withheld
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import balanced, rng
from cahokia.iii.tokenizer import prompt_ids, answer_ids, exact
from scripts.confluence_next import identifiers
from scripts.deliberation import panel
from scripts.iii_probe.data import edge

SPACE = "compositional-development-v1"
COUNTS = {
    "revised": (64, 10, 6),
    "dispatch": (32, 4, 2),
    "fare": (32, 32, 18),
    "series": (32, 8, 8),
}
STRATA = (
    "Starting at {a}, remove {b}. What is left?",
    "Debit {b} from {a}. What balance does that leave?",
    "How much does {a} exceed {b} by? Keep the sign.",
    "What is {a} net of {b}?",
)
NAMES = tuple(
    a + b
    for a in ("nor", "hal", "sav", "dor", "cam", "zan", "kir", "vim", "mos", "riv", "tal", "wes")
    for b in ("so", "ra", "en", "mi", "to", "un")
)
COMPLETION_LIMIT = 40


def crossed(r, n, positive=False):
    """Signed held-out suffixes, disjoint absolute magnitudes within a situation."""
    return [
        r.choice((1,) if positive else (-1, 1)) * (k * 100 + r.choice((57, 58)))
        for k in r.sample(range(1, 100), n)
    ]


def revised(i, r, names, make):
    stratum = i // 16
    a, b, c, v = crossed(r, 4)
    values = [a, b, c]
    change = balanced((0, 1, 2), i, SPACE, "change")
    current = values.copy()
    current[change] = v
    if 0 in (sum(current[:2]), current[0] - current[1]):
        raise RejectGroup("noncontrast")
    key = balanced((0, 1), i, SPACE, "lookup")
    at = r.randrange(3)
    for flip in range(2):
        order = [flip, 1 - flip]
        order.insert(at, 2)
        slots = [order.index(k) for k in range(3)]
        slots[change] = 3
        body = "; ".join(f"{names[j]}={values[j]}" for j in order)
        head = f"Accounts: {body}. Amend {names[change]} to {v}. "
        for mark, data in (("opening", values), ("amended", current)):
            yield make(
                f"{flip}.{mark}", head + f"Read off the {mark} balance for {names[key]}.", data[key]
            )
        stem = head + "Use final balances. "
        for direction in (0, 1):
            x, y = direction, 1 - direction
            text = stem + STRATA[stratum].format(a=names[x], b=names[y])
            yield make(
                f"{flip}.difference.{direction}",
                text,
                current[x] - current[y],
                ((3, slots[x], slots[y]),),
            )
        text = stem + f"What do {names[0]} and {names[1]} come to together?"
        yield make(f"{flip}.sum", text, sum(current[:2]), ((2, slots[0], slots[1]),))


def dispatch(i, r, names, make):
    x, y, z = crossed(r, 3)
    a, b, c = names
    facts = f"Bins: {a}={x}; {b}={y}; {c}={z}. "
    terms = ("empty", r.choice(panel.CUES))
    left = balanced((0, 1), i, SPACE, "dispatch order")
    op = balanced((2, 3), i, SPACE, "dispatch meaning")
    first, second = (a, b) if left == 0 else (b, a)
    v, w = (x, y) if left == 0 else (y, x)
    for call, cue in product(range(2), repeat=2):
        label = f"Ignore the heading '{terms[cue]}'. "
        head = label + facts if i in PLACEMENT else facts + label
        task = f"{first} on its own"
        if call:
            task = (
                f"{first} together with {second}"
                if op == 2
                else f"{first} after taking away {second}"
            )
        yield make(
            f"{call}.{cue}",
            head + f"Which number represents {task}?",
            (v + w if op == 2 else v - w) if call else v,
            ((op, left, 1 - left),) if call else (),
        )


PLACEMENT = frozenset(rng(SPACE, "placement").sample(range(32), 16))


def fare(i, r, names, make, clock):
    a, b = names[:2]
    x, y, v = crossed(r, 3, True)
    count = r.randrange(2, 49)
    rev = balanced((0, 1), i, SPACE, "fare revision")
    rates = [x, y]
    slots = [0, 1]
    rates[rev] = v
    slots[rev] = 2
    bound = r.choice((10, 100, 1800, 12000)) + r.randint(2, 98)
    inclusive = balanced((0, 1), i, SPACE, "inclusive")
    when = "at most" if inclusive else "under"
    head = f"Rates: {a}={x}; {b}={y}; amend {names[rev]} to {v}. Units={count}. "
    tasks = {
        0: "Quote the rate.",
        2: "Add the rate to the unit count.",
        3: "Take the rate away from the unit count.",
        4: "Price all units at that rate.",
    }
    for flip in (0, 1):
        choice = f"Use {names[flip]} for {when} {bound} seconds elapsed, else {names[1 - flip]}. "
        for k, offset in enumerate((-1, 0, 1, None)):
            elapsed = bound + offset if offset is not None else None
            for op, question in tasks.items():
                text = head + choice + question + " No time? Say unknown."
                program = ()
                if elapsed is None:
                    result = "unknown"
                else:
                    branch = (
                        flip if (elapsed <= bound if inclusive else elapsed < bound) else 1 - flip
                    )
                    value = rates[branch]
                    result = {0: value, 2: count + value, 3: count - value, 4: count * value}[op]
                    if op:
                        program = ((op, 3, slots[branch]),)
                yield make(
                    f"{flip}.{k}.{op}",
                    text,
                    result,
                    program,
                    c=Clock(clock.utc, elapsed, clock.event),
                )


def series(i, r, make):
    n = balanced((3, 4, 5, 6), i, SPACE, "short length")
    xs = crossed(r, 9)
    if min(xs[:n]) > 0 or max(xs[:n]) < 0:
        raise RejectGroup("sign")
    for length in (n, 8):
        # Different extremum traversal. For sums retain display order because
        # reassociating signed additions changes possible overflow.
        interleaved = list(range(0, length, 2)) + list(range(1, length, 2))
        data = xs[:length]
        prefix = "Journal [" + "; ".join(map(str, data)) + "]. "
        for op, term, fn in (
            (2, "grand total", sum),
            (6, "lowest entry", min),
            (7, "highest entry", max),
            (3, "net", sum),
        ):
            order = interleaved if op in (6, 7) else list(range(length))
            step = 2 if op == 3 else op
            tape = ((step, order[0], order[1]),) + tuple(
                (step, 30 + j, order[j]) for j in range(2, length)
            )
            result = fn(data)
            ask = f"State the {term}."
            if op == 3:
                fee = abs(xs[-1])
                result -= fee
                ask = f"State the net after a fee of {fee} is taken from the total."
                tape += ((3, 30 + length, length),)
            yield make(f"{length}.{op}", prefix + ask, result, tape)


def render(f, i, trial):
    root = fingerprint([SPACE, f, i, trial])
    r = rng(SPACE, f, i, trial)
    names = r.sample(NAMES, 3)
    availability = balanced(range(4), i, SPACE, f, "availability")
    clock = Clock(
        r.randrange(1700000000, 1900000000) if availability & 2 else None,
        r.randrange(1, 84000) if availability & 1 else None,
        r.randrange(65536),
    )

    def make(member, text, value, program=(), *, c=clock):
        return Event(root, f, member, text, c, str(value), program)

    if f == "revised":
        return tuple(revised(i, r, names, make))
    if f == "dispatch":
        return tuple(dispatch(i, r, names, make))
    if f == "fare":
        return tuple(fare(i, r, names, make, clock))
    if f == "series":
        return tuple(series(i, r, make))
    raise ValueError("unknown held-out family")


def everyday(trial):
    """Each category fixed prospectively. Numerical facts instantiate from a separate key."""
    f = "practical"
    root = fingerprint([SPACE, f, trial])
    r = rng(SPACE, f, trial)
    a, b, c, d, e, u, g, h, j, k = crossed(r, 10, True)
    a, b = sorted((a, b))
    n = r.randint(2, 14)
    missing = Clock()

    def make(kind, prompt, answer, op=None, clock=missing):
        return Event(root, f, kind, prompt, clock, str(answer), (op,) if op else ())

    yield make("retrieve", f"My pickup code is {u}. What code should I show at the desk?", u)
    yield make(
        "select", f"There are {a} seats upstairs and {b} downstairs. How many are upstairs?", a
    )
    yield make(
        "correct",
        f"The count was {c} crates. We checked again and found {d}. Give the corrected count.",
        d,
    )
    yield make(
        "revise",
        f"We booked {a} tickets and sold {b} online. Correct the booking to {c}. How many in all?",
        c + b,
        (2, 2, 1),
    )
    yield make(
        "sum",
        f"I walked {d} steps before work and {e} after work. How many steps altogether?",
        d + e,
        (2, 0, 1),
    )
    yield make(
        "spend",
        f"I spent {a} cents out of {b} cents. How much do I have left in cents?",
        b - a,
        (3, 1, 0),
    )
    yield make(
        "rate", f"Each box weighs {g} grams. What do {n} boxes weigh in grams?", g * n, (4, 0, 1)
    )
    yield make(
        "missing",
        f"A jar held {h} beads. Some were removed. How many remain? Say unknown if you cannot tell.",
        "unknown",
    )
    boundary = r.randint(25, 180)
    prompt = f"Parking is {j} cents for less than {boundary} seconds and {k} cents after that. What is due? Say unknown if time is missing."
    yield make("elapsed", prompt, j, clock=Clock(None, boundary - 1, 0))
    yield make("untimed", prompt, "unknown", clock=Clock())


def continuations():
    r = rng(SPACE, "completion")
    setting = r.choice(("station", "library", "market"))
    subject = r.choice(("wind", "rain", "snow"))
    seq = r.choice(("values", "numbers", "items"))
    return {
        "prose_story": f"When we reached the {setting} at dawn, the doors were still locked. We decided to",
        "prose_explanation": f"One way to measure the {subject} outdoors is to",
        "python_last": f"def last_or_none({seq}):\n    if not {seq}:\n        return None\n    return",
        "python_total": f"def sum_positive({seq}):\n    total = 0\n    for value in {seq}:\n        if value > 0:\n",
    }


def admission(tok, engine, group, f):
    _, rows, calls = (1, 10, 4) if f == "practical" else COUNTS[f]
    if (
        len(group) != rows
        or sum(e.required for e in group) != calls
        or len({e.member for e in group}) != rows
        or len({e.root for e in group}) != 1
        or len({fingerprint([e.text, e.clock.features()]) for e in group}) != rows
    ):
        raise ValueError("lost or repeated held-out cases")
    keys, edges = set(), set()
    for e in group:
        if e.family != f or e.supplied:
            raise ValueError("unexpected family or supplied operands")
        if (
            len(prompt_ids(tok, e.text)) + int(e.required) + len(answer_ids(tok, e.answer)) - 1
            > 128
        ):
            raise RejectGroup("length")
        xs = operands(e)
        if not e.required and e.answer != "unknown" and int(e.answer) not in xs:
            raise ValueError("missing reference for direct answer")
        verify_event(engine, e)
        keys.add(fingerprint(e.text))
        for _, x, y in arithmetic(e):
            if not (withheld(x) or withheld(y)):
                raise ValueError("arithmetic edge outside the withheld partition")
            edges.add(edge(x, y))
    return keys, edges


def identity(groups, practical, prompts):
    expected = [f for f, (n, _, _) in COUNTS.items() for i in range(n)]
    if (
        len({g[0].root for g in groups}) != 160
        or [g[0].family for g in groups] != expected
        or sum(map(len, groups)) != 2048
        or sum(e.required for g in groups for e in g) != 1280
        or len(practical) != 10
        or sum(e.required for e in practical) != 4
        or prompts != continuations()
    ):
        raise ValueError("wrong held-out assessment")
    for i, group in enumerate(groups[:64]):
        diff = [e for e in group if ".difference." in e.member]
        if (
            len(diff) != 4
            or any(len(operands(e)) != 4 or e.program[0][0] != 3 for e in diff)
            or len(set(e.answer for e in diff)) != 2
            or diff[0].answer != diff[2].answer
            or int(diff[0].answer) != -int(diff[1].answer)
        ):
            raise ValueError("missing role or display contrast")
    if len(set(NAMES)) != len(NAMES) or set(NAMES) & set(
        sum(identifiers.SETS.values(), ()) + panel.NEW
    ):
        raise ValueError("identifier family leaked")
    return dict(
        space=SPACE,
        roots=160,
        autonomous=2048,
        required=1280,
        ordered=256,
        strata=fingerprint(STRATA),
        depth=3,
        practical=len(practical),
        continuations=len(prompts),
        completion_limit=COMPLETION_LIMIT,
        manifest=fingerprint(
            [[[asdict(e) for e in g] for g in groups], [asdict(e) for e in practical], prompts]
        ),
    )


def generate(tok, engine, reserved, guard, *, past_prompts=frozenset(), past_edges=frozenset()):
    seen = set(reserved["forbidden"])
    blocked = set(map(tuple, reserved["blocked"]))
    rejects = Counter()

    def choose(f, i):
        for trial in range(2048):
            if trial % 32 == 0:
                guard()
            try:
                g = tuple(everyday(trial)) if f == "practical" else render(f, i, trial)
                prompts, edges = admission(tok, engine, g, f)
                if (
                    seen & prompts
                    or blocked & edges
                    or past_prompts & prompts
                    or past_edges & edges
                ):
                    raise RejectGroup("collision")
            except RejectGroup as exc:
                rejects[f + "/" + str(exc)] += 1
                continue
            seen.update(prompts)
            blocked.update(edges)
            return g
        raise ArithmeticError(f"cannot reserve fresh {f} {i} after {dict(rejects)}")

    groups = tuple(choose(f, i) for f, (n, _, _) in COUNTS.items() for i in range(n))
    practical = choose("practical", 0)
    prompts = continuations()
    for text in prompts.values():
        key = fingerprint(text)
        if key in seen or key in past_prompts or not 1 <= len(exact(tok, text)) <= 128:
            raise ValueError("invalid continuation")
        seen.add(key)
    seal = dict(
        identity(groups, practical, prompts), rejections=dict(rejects), prior=fingerprint(reserved)
    )
    return dict(
        seal=seal,
        groups=[[asdict(e) for e in g] for g in groups],
        practical=[asdict(e) for e in practical],
        prompts=prompts,
    ), dict(reserved, blocked=sorted(blocked), forbidden=sorted(seen))


def unpack(data):
    def event(row):
        e = Event(
            row["root"],
            row["family"],
            row["member"],
            row["text"],
            Clock(**row["clock"]),
            row["answer"],
            tuple(map(tuple, row["program"])),
        )
        if fingerprint(asdict(e)) != fingerprint(row):
            raise ValueError("different request fields")
        return e

    groups = tuple(tuple(map(event, g)) for g in data["groups"])
    practical = tuple(map(event, data["practical"]))
    prompts = data["prompts"]
    key = identity(groups, practical, prompts)
    if any(data["seal"][k] != v for k, v in key.items()):
        raise ValueError("changed development material")
    return groups, practical, prompts
