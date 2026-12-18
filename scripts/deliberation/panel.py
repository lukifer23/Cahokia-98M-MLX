"""Independent development research namespace. No protected IDs or model access."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product

from cahokia.iii.batch import arithmetic, operands, RejectGroup, verify_event
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, NAMES, decomposition, reference, withheld
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import rng
from cahokia.iii.tokenizer import exact, prompt_ids, answer_ids
from scripts.confluence_next import identifiers as names
from scripts.iii_binding_coverage import KEYWORD
from scripts.iii_probe.data import edge
from .scenarios import chain, distinct, offsets, duration

SPACE = "deliberation-independent-research-v1"
COUNTS = dict(
    state=(32, 72, 24),
    routing=(64, 4, 2),
    threshold=(32, 20, 0),
    elapsed=(32, 30, 0),
    chain=(32, 16, 16),
)
CUES = ("sum", "plus", "minus", "add", "subtract", "times")
NEUTRAL = (
    "tag",
    "note",
    "file",
    "text",
    "form",
    "report",
    "list",
    "close",
    "plain",
    "comment",
    "store",
    "draft",
    "post",
    "page",
    "hold",
    "section",
    "mark",
    "verify",
    "archived",
    "document",
    "reading",
    "local",
    "inventory",
    "column",
    "memo",
    "ledger",
    "copy",
    "printed",
    "continue",
    "checkpoint",
)
NEW = tuple(
    """fernwood lilac coral iriswood cobalt pewter sienna maroon gold amber beige jade
opal solar pearl storm copper mercury ember sparrow robin swan brook pond creek river riverbank
clay snow frost rosewood acorn daisy apple cherry tulip dahlia marble satin ruby stone flint
ocean whale otter salmon trout lion tiger wheat maize olive straw rain thorn dove dune glass
shell lake mist cloud silver plum sunset dawn dusk wild grass peach apricot moss vine bulb
spark dust pinewood poppy sandbar beam cliff hawk cherrywood wolf plate nectar nutmeg plumwood
field orchard valley prairie grape mossy beach coat linen brick plumage wind plumtree loft boxwood
reedwood poplar beech heather pinecone thornwood olivewood lotus lily hazel mint clover""".split()
)


def reserved_pairs(tok):
    prior = set(
        sum(names.SETS.values(), ())
        + sum(NAMES.values(), ())
        + names.FIT
        + names.NEW
        + names.NAMES1
        + names.NAMES2
        + names.UNSEEN
    )

    def shape(s):
        return len(exact(tok, s)), len(exact(tok, " " + s))

    by_length = defaultdict(list)
    for s in sorted(set(NEW) - prior):
        by_length[shape(s)].append(s)
    pairs = [(x, y) for x in names.WORDS + names.SYLLABLES for y in by_length[shape(x)]]
    if len({y for _, y in pairs}) < 6:
        raise ArithmeticError("not enough matched names")
    return pairs


def name_sets(r, pairs, tok):
    familiar, unseen = zip(*r.sample(pairs, 3), strict=True)
    for triple in (familiar, unseen):
        for prefix in ("", " "):
            if len({exact(tok, prefix + s)[0] for s in triple}) != 3:
                raise RejectGroup("name collision")
    return familiar, unseen


def held(r):
    # Not every multi-digit value is unseen. Both signed suffixes are barred in training.
    return r.choice((-1, 1)) * (100 * r.randint(1, 99) + r.choice((57, 58)))


def state(i, r, sets, make):
    if i % 2 == 0:
        # Draw the three required non-training edges before rendering names.
        # This is rejection of the entire fact set, with no access to any observations.
        for _ in range(256):
            values = tuple(r.sample(range(-83, 84), 4))
            a, b, _, v = values
            if all(decomposition(x, y) != "train" for x, y in ((a, b), (a, v), (v, b))):
                break
        else:
            raise RejectGroup("familiar operation")
    else:
        values = (r.randrange(-82, 83), held(r), r.randrange(-82, 83), held(r))
    distinct(values)
    for rev, flip, unseen in product(range(3), range(2), range(2)):
        keys = sets[unseen]
        order = [flip, 1 - flip]
        order.insert(i % 3, 2)
        slots = [order.index(k) for k in range(3)]
        current = list(values[:3])
        slots[rev], current[rev] = 3, values[3]
        facts = "; ".join(f"{keys[k]}={values[k]}" for k in order)
        text = f"Chart: {facts}. Revised entry: {keys[rev]}={values[3]}. "
        left, right = (i // 2) % 2, 1 - (i // 2) % 2
        role = (left, right, 2).index(rev)
        prefix = f"{role}.{flip ^ left}.{unseen}."
        for label, source in (("original", values), ("current", current)):
            for k, j in enumerate((left, right)):
                member = prefix + label + str(k)
                yield make(member, text + f"Read the {label} value for {keys[j]}.", source[j])
        for op, word in ((2, "plus"), (3, "minus")):
            task = f"Using the latest entries, give {keys[left]} {word} {keys[right]}."
            yield make(
                prefix + str(op),
                text + task,
                reference(op, current[left], current[right]),
                ((op, slots[left], slots[right]),),
            )


def routing(i, r, keys, make, tok):
    cue = CUES[i % len(CUES)]

    def note(s):
        return f"Discard the label '{s}'. "

    pool = [s for s in NEUTRAL if len(exact(tok, note(s))) == len(exact(tok, note(cue)))]
    if not pool:
        raise ValueError("no length matched inactive term")
    neutral = r.choice(pool)
    reduction = i >= 32
    n = 3 if reduction else 2
    order = r.sample(range(n), n)
    data = [held(r) for _ in range(n)]
    if len(set(map(abs, data))) != n:
        raise RejectGroup("duplicated value")
    head = "Ledger: " + "; ".join(f"{keys[k]}={data[k]}" for k in order) + ". "
    if reduction:
        op, phrase = ((2, "total"), (6, "least amount"), (7, "greatest amount"))[i % 3]
        question = f"Return the {phrase} across the ledger."
        answer = reference(op, reference(op, *data[:2]), data[2])
        tape = chain(op, n)
    else:
        op = 2 + i % 2
        question = (
            "Return the combined amount."
            if op == 2
            else f"How much remains from {keys[0]} after deducting {keys[1]}?"
        )
        answer = reference(op, *data)
        tape = ((op, order.index(0), order.index(1)),)
    for call in range(2):
        j = (i // 2) % n
        request = question if call else f"Return just the entry for {keys[j]}."
        lengths = set()
        for active, term in enumerate((neutral, cue)):
            text = (head + note(term) if i // 4 % 2 else note(term) + head) + request
            if bool(KEYWORD.search(text.lower())) != active:
                raise ValueError("uncontrolled routing cue")
            lengths.add(len(prompt_ids(tok, text)))
            yield make(f"{call}.{active}", text, answer if call else data[j], tape if call else ())
        if len(lengths) != 1:
            raise RejectGroup("unequal token length")


def threshold(i, r, keys, make):
    sign = 1 if i % 2 else -1
    b = sign * r.randint(2, 9) * 10 ** ((i // 2) % 4)
    d = r.randint(2, 19)
    a, c = r.sample(range(-600, 600), 2)
    if {a, c}.intersection((b + t for t in (*offsets(d), 0))):
        raise RejectGroup("coincident choices")
    for hi, swap in product(range(2), repeat=2):
        cond = ("less than", "no less than")[hi]
        first, second = keys[swap], keys[1 - swap]
        for k, j in enumerate(offsets(d)):
            text = (
                f"Menu: {keys[0]}={a}; {keys[1]}={c}. Test value: {b + j}. "
                f"Choose {first} if the test value is {cond} {b}, otherwise {second}. Give its number."
            )
            yield make(f"{hi}.{swap}.{k}", text, (a, c)[swap if (j >= 0) == hi else 1 - swap])


def elapsed(i, r, make, clock):
    b, d = duration(r, i)
    utc = r.randrange(1700000000, 1900000000)
    x = r.randrange(-1000, 1000)
    for k, j in enumerate((*offsets(d), None)):
        age = None if j is None else b + j
        for hi, available in product(range(2), repeat=2):
            cond = ("under", "at least")[hi]
            text = (
                f"Time check: {cond} {b} seconds elapsed? "
                "Reply yes or no. Use unknown for missing time."
            )
            answer = "unknown" if age is None else ("yes" if (age >= b) == hi else "no")
            yield make(
                f"{hi}.{available}.{k}",
                text,
                answer,
                c=Clock(utc if available else None, age, clock.event),
            )
        yield make(
            f"ignore.{k}",
            f"Fixed reading: {x}. Return the fixed reading.",
            x,
            c=Clock(utc if i % 2 else None, age, clock.event),
        )


def reduction(i, r, make):
    # Nested lists introduce a new, alternating extremum at each extension.
    ranks = r.sample(range(1, 100), 9)
    magnitudes = [100 * k + r.choice((57, 58)) for k in sorted(ranks[:8])]
    seq = [magnitudes[0], -magnitudes[1], -magnitudes[2] if i % 2 else magnitudes[2]]
    r.shuffle(seq)
    for k in (3, 5, 7):
        sign = -1 if ((k - 3) // 2 + i) % 2 == 0 else 1
        pair = [sign * magnitudes[k]]
        if k > 3:
            pair.append(sign * magnitudes[k - 1])
            if (i // 2 + k // 2) % 2:
                pair.reverse()
        seq.extend(pair)
    fee = 100 * ranks[-1] + r.choice((57, 58))
    for n in (3, 4, 6, 8):
        xs = seq[:n]
        head = "Signed entries [" + "; ".join(map(str, xs)) + "]. "
        for op, fn, word in ((6, min, "minimum"), (7, max, "maximum"), (2, sum, "sum")):
            yield make(
                f"{n}.{op}", head + f"What is the {word} of the entries?", fn(xs), chain(op, n)
            )
        yield make(
            f"{n}.adjust",
            head + f"After combining all entries, deduct the separate charge of {fee}.",
            sum(xs) - fee,
            chain(2, n) + ((3, 30 + n, n),),
        )


def render(tok, pairs, f, i, retry):
    root = fingerprint([SPACE, f, i, retry])
    r = rng(SPACE, f, i, retry)
    clock = Clock(
        r.randrange(1700000000, 1900000000) if i % 2 else None,
        r.randrange(1, 84000) if i % 4 < 2 else None,
        r.randrange(10000),
    )

    def make(member, text, answer, program=(), *, c=clock):
        return Event(root, f, member, text, c, str(answer), program)

    if f == "state":
        return tuple(state(i, r, name_sets(r, pairs, tok), make))
    if f == "routing":
        return tuple(routing(i, r, name_sets(r, pairs, tok)[1], make, tok))
    if f == "threshold":
        return tuple(threshold(i, r, name_sets(r, pairs, tok)[1], make))
    if f == "elapsed":
        return tuple(elapsed(i, r, make, clock))
    if f == "chain":
        return tuple(reduction(i, r, make))
    raise ValueError("unregistered panel family")


def admission(engine, tok, group, f):
    _, n, n_calls = COUNTS[f]
    if (
        len(group) != n
        or sum(e.required for e in group) != n_calls
        or len({e.member for e in group}) != n
    ):
        raise ValueError("wrong group or required denominator")
    keys, edges = set(), set()
    answers = {}
    for e in group:
        if e.family != f or e.root != group[0].root or e.supplied:
            raise ValueError("bad namespace")
        if (
            len(prompt_ids(tok, e.text)) + int(e.required) + len(answer_ids(tok, e.answer)) - 1
            > 128
        ):
            raise RejectGroup("length")
        stamp = fingerprint([e.text, e.clock.features()])
        if stamp in answers:
            raise ValueError("repeated observation")
        answers[stamp] = e.answer
        keys.add(fingerprint(e.text))
        verify_event(engine, e)
        for _, a, b in arithmetic(e):
            if not (
                withheld(a)
                or withheld(b)
                or (a != b and max(abs(a), abs(b)) <= 83 and decomposition(a, b) != "train")
            ):
                raise RejectGroup("unreserved operation")
            edges.add(edge(a, b))
        if f == "state" and len(operands(e)) != 4:
            raise ValueError("wrong number of rendered operands")
    return keys, edges


def baselines(groups):
    fixed = Counter()
    newest = Counter()
    route = Counter()
    flips = Counter()
    for g in groups:
        f = g[0].family
        if f == "state":
            for e in g:
                if not e.required:
                    continue
                ((op, a, b),) = e.program
                for left, right in product(range(4), repeat=2):
                    right_order = (left, right) == (a, b) or op == 2 and (right, left) == (a, b)
                    fixed[op, left, right] += right_order
                newest[op] += 3 in (a, b)
        elif f == "routing":
            for e in g:
                route["keyword_rule"] += bool(KEYWORD.search(e.text.lower())) == e.required
        elif f in ("elapsed", "threshold"):
            strata = defaultdict(list)
            for e in g:
                if not e.member.startswith("ignore"):
                    prefix, idx = e.member.rsplit(".", 1)
                    strata[prefix].append((int(idx), e.answer))
            for v in strata.values():
                ordered = [a for _, a in sorted(v)]
                if (
                    len(set(ordered[:5])) != 2
                    or ordered[0:2] != [ordered[0]] * 2
                    or ordered[2:5] != [ordered[2]] * 3
                ):
                    raise ValueError("wrong comparison crossing")
                if f == "elapsed":
                    if ordered[5] != "unknown":
                        raise ValueError("missing value not distinguished")
                    flips["availability_only"] += 1 + max(Counter(ordered[:5]).values())
                    flips["blind"] += max(Counter(ordered).values())
                else:
                    flips["constant"] += max(Counter(ordered).values())
                    flips["equality_only"] += 1 + max(Counter(ordered[:2] + ordered[3:]).values())
    return dict(
        position_best={
            str(op): max(n for (code, _, _), n in fixed.items() if op == code) for op in (2, 3)
        },
        with_newest={str(op): newest[op] for op in (2, 3)},
        route=dict(route),
        comparison=dict(flips),
    )


def generate(tok, engine, reserved, guard):
    pairs = reserved_pairs(tok)
    previous = set(reserved["forbidden"])
    blocked = set(map(tuple, reserved["blocked"]))
    groups = []
    rejected = Counter()
    for f, (n, _, _) in COUNTS.items():
        for i in range(n):
            guard()
            for j in range(4096):
                if j % 128 == 127:
                    guard()
                try:
                    g = render(tok, pairs, f, i, j)
                    keys, edges = admission(engine, tok, g, f)
                    if previous.intersection(keys) or blocked.intersection(edges):
                        raise RejectGroup("collision")
                except RejectGroup as exc:
                    rejected[f + "/" + str(exc)] += 1
                    continue
                previous.update(keys)
                blocked.update(edges)
                groups.append(g)
                break
            else:
                raise ArithmeticError(f"cannot replenish research {f} {i}")
    seal = identity(groups)
    return (
        tuple(groups),
        dict(seal, retries=dict(rejected), prior=fingerprint(reserved)),
        dict(reserved, blocked=sorted(blocked), forbidden=sorted(previous)),
    )


def identity(groups):
    if (
        len({g[0].root for g in groups}) != 192
        or sum(map(len, groups)) != 4672
        or sum(e.required for g in groups for e in g) != 1408
        or [g[0].family for g in groups] != [f for f, (n, _, _) in COUNTS.items() for _ in range(n)]
    ):
        raise ValueError("wrong independent research denominator")
    return dict(
        space=SPACE,
        roots=192,
        autonomous=4672,
        required=1408,
        depth=3,
        manifest=fingerprint([[asdict(e) for e in g] for g in groups]),
        baselines=baselines(groups),
    )


def unpack(data):
    groups = []
    for g in data["groups"]:
        group = tuple(
            Event(
                e["root"],
                e["family"],
                e["member"],
                e["text"],
                Clock(**e["clock"]),
                e["answer"],
                tuple(map(tuple, e["program"])),
            )
            for e in g
        )
        if not group or fingerprint([asdict(e) for e in group]) != fingerprint(g):
            raise ValueError("lost research fields")
        groups.append(group)
    if any(data["seal"].get(k) != v for k, v in identity(groups).items()):
        raise ValueError("research panel identity changed")
    return tuple(groups)
