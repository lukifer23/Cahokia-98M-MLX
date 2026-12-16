"""Vary identifiers independently from the facts, query roles and required action."""

from dataclasses import replace
from collections import Counter, defaultdict
import re

from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint
from cahokia.iii.events import NAMES
from cahokia.iii.schedule import rng
from scripts.confluence.practice import LEXICON
from scripts.iii_probe.data import FIT, NEW
from scripts.iii_refine.panels import NAMES1, NAMES2
from scripts.iii_select.material import UNSEEN

VERSION = "confluence-identifiers-v1"
WORDS = tuple(
    """sun sky bell bird book card coal cup
disk door drum farm file fox gate gear
hill home ice ink jar key leaf line
log mail moon nest page pen pipe port
ring road rock roof sand ship shoe shop
star team town tree wall wave well yard""".split()
)
SYLLABLES = tuple(
    a + b
    for a in ("zu", "va", "be", "ki", "lu", "do", "pa", "ro", "si", "we", "me", "xo")
    for b in ("vik", "len", "zar", "nim", "dar", "lis", "rek", "pol")
)
SETS = {
    "familiar": NAMES["train"],
    "mixed": LEXICON,
    "words": WORDS,
    "novel": SYLLABLES,
}
PATTERN = re.compile(r"\b([a-z]+)=")
TRAIN = re.compile(r"\b(?:" + "|".join(NAMES["train"]) + r")\b")


def validate():
    held = (
        NAMES["development"] + NAMES["transfer"] + FIT + NEW + NAMES1 + NAMES2 + UNSEEN
    )
    all_keys = LEXICON + WORDS + SYLLABLES
    if (
        len(set(all_keys)) != len(all_keys)
        or set(all_keys).intersection(held)
        or any(not re.fullmatch("[a-z]+", k) for k in all_keys)
    ):
        raise ValueError("identifier collision")


def vocabulary(seed, kind, group):
    block, slot = divmod(group, 4)
    keys = rng(seed, VERSION, "assignment", kind, block).sample(tuple(SETS), 4)
    return SETS[keys[slot]]


def roles(seed, group):
    """Reuse a triple's names for its two-record contrast, independent of rejections."""
    vocab = vocabulary(seed, "action", group)
    return rng(seed, VERSION, "order", group).sample(vocab, 3)


def rename(seed, kind, j, events):
    if (
        kind not in ("records", "binding", "conditional")
        or len({e.root for e in events}) != 1
    ):
        raise ValueError("invalid rename scope")
    choices = vocabulary(seed, kind, j)
    keys = rng(seed, VERSION, "mapping", kind, j).sample(choices, len(NAMES["train"]))
    table = dict(zip(NAMES["train"], keys, strict=True))
    for e in events:
        text = TRAIN.sub(lambda m: table[m[0]], e.text)
        after = replace(e, root=fingerprint([e.root, VERSION, keys]), text=text)
        if (
            e.family != kind
            or len(set(TRAIN.findall(e.text))) < 2
            or [table[k] for k in PATTERN.findall(e.text)] != PATTERN.findall(text)
            or operands(e) != operands(after)
        ):
            raise ValueError("identifier substitution changed facts")
        yield after


class Coverage:
    """Audit tokens actually used as identifiers after all filters."""

    def __init__(self):
        validate()
        self.roles = defaultdict(Counter)
        self.pieces = defaultdict(Counter)
        self.keys = defaultdict(set)

    def add(self, tok, e):
        if e.family not in ("action", "binding", "conditional", "records", "contrast"):
            return
        keys = set(PATTERN.findall(e.text))
        if len(keys) < 2:
            raise ValueError("incomplete accepted facts")
        for k in keys:
            group = next((name for name, items in SETS.items() if k in items), None)
            if group is None:
                raise ValueError("unexpected name in accepted material")
            role = "required" if e.required else "direct"
            name = e.family + "/" + role
            self.keys[name].add(k)
            self.roles[name][group] += 1
            self.pieces[name][
                str(len(tok.encode(" " + k, add_special_tokens=False).ids))
            ] += 1

    def report(self):
        if (
            set(self.roles)
            != {
                "action/direct",
                "action/required",
                "binding/direct",
                "conditional/direct",
                "contrast/direct",
                "records/direct",
                "records/required",
            }
            or any(
                not {"familiar", "novel", "words"} <= set(v)
                for v in self.roles.values()
            )
            or self.keys["action/direct"] != self.keys["action/required"]
            or self.keys["records/direct"] != self.keys["records/required"]
        ):
            raise ValueError("lost identifier coverage after filtering")
        return {
            name: dict(
                unique=len(v), classes=self.roles[name], pieces=self.pieces[name]
            )
            for name, v in self.keys.items()
        }
