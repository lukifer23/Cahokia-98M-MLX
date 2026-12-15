"""Counterfactual grammatical families. All parsing ends at audit time."""

from collections import Counter
from dataclasses import replace, asdict
from hashlib import sha256
import re
from cahokia.iii.schedule import rng
from cahokia.iii.events import NAMES
from cahokia.iii.config import canonical, fingerprint, CALL, TURN
from cahokia.iii.batch import encode, operands
from scripts import iii_roles
from scripts.iii_probe.data import rows, draw, oracle_positions
from scripts.iii_select import material
from scripts.iii_analysis.pointer import ends

VERSION = "iii-query-reach-v1"
FORMS = {
    "ordinary": "{x} minus {y}",
    "reduced": "{x} reduced by {y}",
    "reduced_far": "{x} after being reduced by {y}",
    "decreased": "{x} decreased by {y}",
    "decreased_far": "{x} after being decreased by {y}",
    "subtract": "subtract {y} from {x}",
    "subtract_far": "subtract {y} in full from {x}",
    "deduct": "deduct {y} from {x}",
    "deduct_far": "deduct {y} in full from {x}",
    "subtracted": "{y} subtracted from {x}",
    "deducted": "{y} deducted from {x}",
    "tail": "{y} deducted from {x}, please",
    "taken": "{y} taken from {x}",
    "away": "{y} taken away from {x}",
}
NAMES1 = ("water", "wind", "earth", "stone", "field", "river", "winter", "rain", "morning")
NAMES2 = ("marble", "lily", "saffron", "meadow", "sunstone", "thunder", "candle", "sunflower")


def allocate(pool, specs):
    r = rng(VERSION, "allocation")
    triples = [r.sample(v, 3) for v in pool["triples"]]
    pairs = draw(set(map(tuple, pool["pairs"])), 2, 64, r)
    if len(triples) != 32:
        raise ValueError("unexpected inventory")
    groups = []
    for n, values in [(3, triples), (2, pairs)]:
        r.shuffle(values)
        styles = [s for s in specs if s["split"] == "fresh" and len(s["values"]) == n]
        styles.sort(
            key=lambda s: (s["style"], s["clock"]["utc"] is None, s["clock"]["elapsed"] is None)
        )
        for i, v in enumerate(values):
            base = styles[i * (len(styles) // len(values))]
            groups.append(
                dict(
                    base,
                    root=fingerprint([VERSION, n, i]),
                    values=v,
                    wide=None,
                    split="clean",
                    names=r.sample(NAMES["train"], n),
                    alternate=r.sample(NAMES1 if (i + i // 4) % 2 else NAMES2, n),
                )
            )
    return groups


def render(r, s, form):
    x, y = (s["names"][i] for i in r.roles)
    front, tail = r.event.text.rsplit(f"{x} minus {y}.", 1)
    if tail:
        raise ValueError("unexpected prompt")
    if form in ("subtract", "subtract_far", "deduct", "deduct_far"):
        front = front.removesuffix("Find ") + "please "
    text = front + FORMS[form].format(x=x, y=y) + "."
    return replace(r, event=replace(r.event, text=text))


def cases(groups, n, form, rename=False):
    equal_seen = set()
    for spec in groups:
        if len(spec["values"]) != n:
            continue
        s = dict(spec, names=spec["alternate"] if rename else spec["names"])
        if form == "repeat":
            yield from material.variants(s, "same")
        elif form == "equal":
            v = list(s["values"])
            for value in v[:2]:
                key = (s["style"], value, tuple(sorted(s["names"][:2])), tuple(v[2:]))
                if key not in equal_seen:
                    equal_seen.add(key)
                    v[:2] = [value, value]
                    break
            else:
                raise ValueError("exhausted unique equality controls")
            for row in rows(dict(s, values=v), controls=False):
                if set(row.roles) == {0, 1}:
                    yield row
        else:
            for row in rows(s, controls=False):
                yield render(row, s, form)


def panels(groups):
    for n in (3, 2):
        for names in (False, True):
            for form in (*FORMS, "repeat", "equal"):
                if names and form in ("repeat", "equal"):
                    continue
                yield form + ("_new" if names else "") + str(n), list(cases(groups, n, form, names))


def validation(specs):
    groups = [s for s in specs if s["split"] == "validation"]
    for n in (2, 3):
        for form in ("ordinary", "deducted", "away"):
            for names in (False, True):
                yield form + ("_new" if names else "") + str(n), list(cases(groups, n, form, names))


def verify(r, tok, cfg, engine):
    e = r.event
    facts = re.findall(r"([a-z]+)=(-?[0-9]+)", e.text)
    keys = [k for k, _ in facts]
    body = (
        e.text.rsplit(";", 1)[-1]
        .replace(". please ", ". Find please ")
        .split(". Find ")[-1]
        .strip()
        .removesuffix(".")
        .removesuffix(", please")
    )
    forward = re.fullmatch(
        r"([a-z]+) (?:minus|(?:after being )?(?:decreased|reduced) by) ([a-z]+)", body
    )
    reverse = re.fullmatch(
        r"(?:(?:please (?:subtract|deduct) )?)([a-z]+) (?:(?:in full|deducted|subtracted|taken(?: away)?) )?from ([a-z]+)",
        body,
    )
    if bool(forward) == bool(reverse):
        raise ValueError("ambiguous syntax")
    x, y = forward.groups() if forward else reverse.groups()[::-1]
    a, b = keys.index(x), keys.index(y)
    ex = encode(e, tok, engine, cfg.training.event_length)
    if (
        len(keys) != len(set(keys))
        or tuple(int(v) for _, v in facts) != operands(e)
        or len(ends(tok, e.text)) != len(keys)
        or (a, b) != r.labels
        or e.program != ((3, a, b),)
        or ex.fields[:2] != [(3, a, b), (0, -1, -1)]
        or ex.position >= 64
        or ex.x[ex.position] != CALL
        or ex.y[ex.decision + sum(ex.mask) - 1] != TURN
    ):
        raise ValueError("role misalignment")
    return ex.x[: ex.position + 1]


def seal(cfg, tok, engine, aux, pool, guard):
    groups = allocate(pool, aux["specs"])
    digest = sha256()
    counted = {}
    seen = set()
    stream = list(material.order({2: 1536, 3: 8640}))
    if fingerprint(stream) != aux["order"]:
        raise ValueError("changed schedule")
    training = [("fit" + str(n), list(iii_roles.training(aux["specs"], n))) for n in (2, 3)]
    for name, events in [*training, *validation(aux["specs"]), *panels(groups)]:
        c = Counter()
        for i, r in enumerate(events):
            if i % 96 == 0:
                guard()
            e = r.event
            ids = iii_roles.verify if name.startswith("fit") else None
            prompt = ids(r, cfg, tok, engine) if ids else verify(r, tok, cfg, engine)
            k = fingerprint(prompt)
            if k in seen:
                raise ValueError("duplicate tokenized request")
            seen.add(k)
            digest.update(canonical([name, asdict(r), prompt]))
            _, q = oracle_positions(tok, e.text)
            if len(q) != 2:
                raise ValueError("missing name spans")
            c.update(
                n=1,
                negative=int(e.answer.startswith("-")),
                available3=int(q[0] + 3 <= len(prompt) - 4),
                available4=int(q[0] + 4 <= len(prompt) - 4),
            )
            c[f"gap{q[1]-q[0]-1}"] += 1
            c[f"length{len(prompt)}"] += 1
        counted[
            (
                "validation_"
                if events[0].event.root
                in {s["root"] for s in aux["specs"] if s["split"] == "validation"}
                else ""
            )
            + name
        ] = dict(c)
    if len(counted) != 74 or any(not counted["fit3"][f"available{i}"] for i in (3, 4)):
        raise ValueError("missing cell")
    return dict(
        groups=groups,
        counts=counted,
        digest=digest.hexdigest(),
        order=aux["order"],
        names={k: len(tok.encode(" " + k, add_special_tokens=False).ids) for k in NAMES1 + NAMES2},
    )
