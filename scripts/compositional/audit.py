"""Independent checks and contingency tables for accepted, packed rows only."""

from collections import Counter, defaultdict
import operator
import re

from cahokia.iii.batch import operands, arithmetic
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import expression
from scripts.iii_binding_coverage import KEYWORD
from scripts.iii_program_audit import literals
from . import worlds

PREDICATES = {
    "below": operator.lt,
    "at least": operator.ge,
    "at most": operator.le,
    "above": operator.gt,
}
FACT = re.compile(r"\b([a-z]+)(?:=| is now | to )(-?\d+)\b")
CUE = re.compile(r"\bgive only\b", re.IGNORECASE)


def record(e, t):
    """Read rendered chronological assignments without the generator's display index."""
    assignments = [(k, int(v)) for k, v in FACT.findall(e.text)]
    original, live = {}, {}
    for position, (name, value) in enumerate(assignments):
        original.setdefault(name, position)
        live[name] = position
    if tuple(v for _, v in assignments) != operands(e) or len(live) + 1 != len(assignments):
        raise ValueError("missing or ambiguous assignment")
    table = original if t["era"] == "original" else live
    addresses = tuple(table[k] for k in t["wanted"])
    if e.required:
        if e.program[0][1:] != addresses:
            raise ValueError("stale or interchanged reference")
    elif str(assignments[addresses[0]][1]) != e.answer:
        raise ValueError("incorrect version or key")
    if assignments[t["revision"]][0] not in [k for k, v in assignments[: t["revision"]]]:
        raise ValueError("correction before declaration")


def temporal(e, t):
    if "predicate" not in t:
        return
    f = e.family
    x = t["flag"] if f == "conditional" else e.clock.elapsed
    if f == "conditional":
        if (
            operands(e)[-2:] not in ((x, t["bound"]), (t["bound"], x))
            or x == t["bound"]
            and t["offset"] != 2
        ):
            raise ValueError("wrong written flag or threshold")
    elif operands(e)[-1] != t["bound"]:
        raise ValueError("wrong temporal threshold")
    if x is None:
        if e.program or e.answer != "unknown":
            raise ValueError("missing elapsed target")
        return
    truth = PREDICATES[t["predicate"]](x, t["bound"])
    if f == "time":
        answer = t["answers"][int(not truth)]
    else:
        i = t["branch"] ^ int(not truth)
        if f == "conditional":
            answer = t["answers"][i]
        else:
            op = t["operation"]
            xs = operands(e)
            a, b = t["quantity"], t["slots"][i]
            expected = (((op, b, a) if op == 4 else (op, a, b)),) if op else ()
            if i != t["chosen"] or xs[b] != t["prices"][i] or e.program != expected:
                raise ValueError("incorrect temporal branch or operand")
            answer = {0: xs[b], 2: xs[a] + xs[b], 3: xs[a] - xs[b], 4: xs[a] * xs[b]}[op]
    if str(answer) != e.answer:
        raise ArithmeticError("branch and rendered answer disagree")


def table_summary(table):
    """Optimistic one-feature classifier, including all repeated observations."""
    n = sum(sum(v.values()) for v in table.values())
    correct = sum(max(v.values()) for v in table.values())
    return dict(
        n=n,
        correct=correct,
        accuracy=correct / n,
        counts={k: dict(v) for k, v in sorted(table.items())},
    )


class Audit:
    def __init__(self):
        self.tables = defaultdict(lambda: defaultdict(Counter))
        self.counts = defaultdict(Counter)
        self.roots = Counter()
        self.worlds = Counter()
        self.inputs = {}
        self.unique = set()
        self.families = Counter()
        self.revision = defaultdict(dict)
        self.route = defaultdict(list)

    def cross(self, key, feature, label):
        self.tables[key][str(feature)][str(label)] += 1

    def add(self, batch, stream, index):
        for ex in batch.examples:
            e = ex.event
            t = stream.last[e.root, e.member]
            f = e.family
            self.roots[e.root] += 1
            self.worlds[f, t["world"]] += 1
            self.families[f] += 1
            xs = operands(e)
            n = len(e.program)
            actual = tuple(map(float, e.clock.features()))
            key = fingerprint([e.text, actual, ex.payload if e.supplied else None])
            target = fingerprint([e.answer, ex.fields])
            if self.inputs.setdefault(key, target) != target:
                raise ValueError("contradictory training labels for one visible input")
            self.unique.add(fingerprint([e.text, actual]))
            d = batch.depth
            quarter = min(3, (index - 2091) * 4 // 2721)
            self.counts["depth"][str(d)] += 1
            self.counts["length"][str(sum(ex.mask) + ex.mask.index(True))] += 1
            self.counts["availability"][str(e.clock.availability)] += 1
            if e.program:
                arithmetic(e)
                self.counts["echo" if e.supplied else "executed"][
                    str(len(e.answer.lstrip("-")))
                ] += 1
            if not e.required and not e.supplied and "wanted" not in t and "predicate" not in t:
                if "control" in t and t["control"] != "irrelevant":
                    k = t["control"]
                    if k == "noon":
                        truth = e.clock.utc % 86400 < 43200
                    elif k in ("elapsed", "utc"):
                        truth = getattr(e.clock, k) is not None
                    else:
                        raise ValueError("unknown time control")
                    if e.answer != ("yes" if truth else "no"):
                        raise ValueError("incorrect availability or UTC")
                elif e.answer not in map(str, xs):
                    raise ValueError("retrieval answer absent from the display")
            if e.supplied:
                if ex.decision != -1 or e.family != "echo":
                    raise ValueError("supplied return acquired a route")
                continue
            label = "call" if e.required else "direct"
            cue = int(bool(KEYWORD.search(e.text.lower())))
            only = int(bool(CUE.search(e.text)))
            self.counts["word_rule"]["correct"] += int(cue == e.required)
            self.counts["word_rule"]["total"] += 1
            for name, v in (
                ("keyword", cue),
                ("give_only", only),
                ("clock", e.clock.availability),
                ("family", f),
                ("literal_count", len(xs)),
                ("depth", d),
                ("quarter", quarter),
                ("prefix_bin", ex.decision // 8),
                ("first_word", e.text.split()[0].strip(".").lower()),
            ):
                self.cross("routing/" + name, v, label)
            self.cross("routing/by_family_keyword", f + "/" + str(cue), label)
            if f == "route":
                self.route[e.root].append((e, t))
                for name, v in (
                    ("keyword", cue),
                    ("give_only", only),
                    ("directive", t["verb"]),
                    ("clock", e.clock.availability),
                    ("depth", d),
                    ("quarter", quarter),
                    ("operation", t["operation"]),
                    ("setting", t["setting"]),
                    ("wording", t["shell"]),
                    ("position", t["position"]),
                    ("lexicon", t["lexicon"]),
                    ("entities", t["entities"]),
                ):
                    self.cross("focused/" + name, v, label)
            if "wanted" in t:
                record(e, t)
                if f == "records":
                    self.cross("state/directive_clock", t["verb"], e.clock.availability)
                    self.cross("state/wording", t["form"], t["verb"])
                    self.cross("state/clock_lexicon", e.clock.availability, t["lexicon"])
                    self.cross("state/revision_position", t["revision"], label)
                    self.cross("state/renaming", t.get("renamed", 0), label)
                    self.cross("state/identities", t.get("identity", "distinct"), label)
                    if e.required:
                        self.cross("state/opcode_side", e.program[0][0], t["role"])
                        self.cross("state/newest", t["era"], int(t["revision"] in e.program[0][1:]))
                        self.cross("state/roles", t["era"], t["role"])
                    else:
                        self.cross("state/read", str(t["changed"]), t["era"])
                        self.revision[e.root][t["era"]] = t["wanted"]
            temporal(e, t)
            if "predicate" in t:
                self.cross(f + "/condition", t["predicate"], t["offset"])
                if "scale" in t:
                    self.cross(f + "/scale", t["scale"], t["predicate"])
                if f == "integrated":
                    self.cross("integrated/downstream", t["offset"], t["operation"])
                    self.cross("integrated/revisions", t["revised"], t["operation"])
                    self.cross("integrated/branch", t["predicate"], t["branch"])
            if not e.required:
                continue
            self.cross("required/length", d, n)
            self.cross("required/opcode", d, e.program[0][0])
            self.cross("required/arity", f, len(xs))
            self.cross(
                "required/sign",
                d,
                "negative" if int(e.answer) < 0 else "positive" if int(e.answer) > 0 else "zero",
            )
            self.cross("required/opcode_quarter", quarter, e.program[0][0])
            self.cross("required/digits", quarter, len(e.answer.lstrip("-")))
            self.cross("required/clock", f, e.clock.availability)
            if f == "records":
                self.cross("state/order_operation", t.get("order", "edge"), e.program[0][0])
                self.cross("state/style_role", t.get("style", "edge"), t["role"])
                self.cross("state/style_clock", t.get("style", "edge"), e.clock.availability)
                self.cross("state/position_role", t["revision"], t["role"])
                self.cross("state/last_literal", t["era"], int(len(xs) - 1 in e.program[0][1:]))
            if f in ("reduction", "records", "integrated", "action"):
                self.cross(f + "/op_directive", t["verb"], e.program[0][0])
                self.cross(f + "/op_lexicon", t["lexicon"], e.program[0][0])
            self.counts["writes"][str(n)] += 1
            for op, a, b in e.program:
                if a < 32 and b < 32:
                    self.counts["address"][
                        "repeat" if a == b else "equal" if xs[a] == xs[b] else "other"
                    ] += 1
                else:
                    self.counts["address"]["register"] += 1
            if f == "reduction":
                tree, _ = expression(e.program, len(xs))
                if set(literals(tree)) != set(range(len(xs))):
                    raise ArithmeticError("reference lost a list member or adjustment")
                for name, value in (
                    ("setting", t["setting"]),
                    ("directive", t["verb"]),
                    ("depth", d),
                    ("quarter", quarter),
                    ("surface", t["style"]),
                    ("operation", t["operation"]),
                    ("clock", e.clock.availability),
                    ("size", t["size"]),
                    ("structure", t["structure"]),
                ):
                    self.cross("reduction/" + name, value, n)

    def finish(self):
        tables = {k: table_summary(v) for k, v in self.tables.items()}
        for name, table in self.tables.items():
            if name.startswith("focused/") and any(
                v["call"] != v["direct"] for v in table.values()
            ):
                raise ValueError("nuisance variable predicts focused routing: " + name)
        for g in self.route.values():
            if (
                len(g) != 4
                or len({(operands(e), e.clock, t["verb"], t["position"]) for e, t in g}) != 1
            ):
                raise ValueError("unmatched facts, directive or metadata")
            if {(int(e.required), t["cue"]) for e, t in g} != {(0, 0), (0, 1), (1, 0), (1, 1)}:
                raise ValueError("lost inactive routing contrast")
            for cue in (0, 1):
                a, b = [e for e, t in g if t["cue"] == cue]
                if a.answer == b.answer:
                    raise ValueError("ambiguous operation")
        required = dict(
            rows=len(self.inputs),
            contexts=len(self.unique),
            roots=len(self.roots),
            worlds=len(self.worlds),
            routing_groups=len(self.route),
            read_pairs=len(self.revision),
        )
        if (
            required["roots"] != 10884
            or set(self.roots.values()) != {4}
            or len(self.route) != 676
            or len(self.revision) != 1360
            or any(
                set(g) != {"original", "current"} or len(set(g.values())) != 1
                for g in self.revision.values()
            )
            or set(self.tables["focused/directive"]) != set(worlds.DIRECTIVES)
            or any(len(v) != 4 for v in self.tables["state/directive_clock"].values())
            or set(self.tables["state/identities"]) != {"distinct", "equal", "repeat"}
            or set(self.counts["writes"]) != set(map(str, range(1, 9)))
            or any(
                self.counts[category][width] < floor
                for width in ("5", "6")
                for category, floor in (("executed", 450), ("echo", 1000))
            )
            or any(self.counts["address"][k] < 32 for k in ("equal", "repeat", "register"))
            or tables["routing/keyword"]["accuracy"] >= 0.80
            or any(
                tables["reduction/" + k]["accuracy"] > 0.35
                for k in ("setting", "directive", "depth", "quarter", "clock", "surface")
            )
            or any(
                set(v) != set(map(str, range(1, 9)))
                for v in self.tables["reduction/quarter"].values()
            )
            or any(
                self.tables["integrated/downstream"][str(i)]
                != Counter({"0": 169, "2": 169, "3": 169, "4": 169})
                for i in range(4)
            )
        ):
            raise ValueError("insufficient accepted coverage or incidental predictability")
        return dict(
            distinct=required,
            families=dict(self.families),
            coverage={k: dict(v) for k, v in self.counts.items()},
            tables=tables,
        )
