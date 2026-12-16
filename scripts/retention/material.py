"""Regenerate the entire treatment and compare every natural work item with row 428."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from math import dist
import re
import struct

from cahokia.iii.batch import arithmetic, check_period, operands, period
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, NAMES
from cahokia.iii.schedule import rng
from scripts.confluence import practice
from scripts.confluence_analysis import crossed, managed
from scripts.confluence_analysis.material import Distribution, sign, association
from scripts.confluence_next import identifiers, material as earlier, visible
from scripts.iii_probe.data import edge
from scripts.iii_refine import panels, study
from . import curriculum as policy

BASE = 28247
STEPS = 12536
END = BASE + STEPS
CHECKS = (3134, 6268, 9402)
REVISED = re.compile(r"(?:now |Set )?([a-z]+)(?:=| is now )(-?[0-9]+)")


def state_panel(seed, split):
    """Questions on the same update, holding both the display and the clock fixed."""
    if split not in ("development", "transfer"):
        raise ValueError("unknown public research split")
    for j in range(64):
        r = rng(seed, policy.VERSION, "revision-test", split, j)
        root = fingerprint([policy.VERSION, split, "revision-test", j])
        x, y = r.sample(NAMES[split], 2)
        a, b, n = r.sample(range(-83, 84), 3)
        order = [f"{x}={a}", f"{y}={b}"]
        r.shuffle(order)
        text = (
            "; ".join(order)
            + f". {x} is now {n}. "
            + ("State" if split == "development" else "Report")
        )
        c = visible.clock(r, j % 4)
        yield tuple(
            Event(root, "binding", member, text + f" {when} {key}.", c, str(value))
            for member, when, key, value in (
                ("current_changed", "current", x, n),
                ("current_other", "current", y, b),
                ("original_changed", "original", x, a),
                ("original_other", "original", y, b),
            )
        )


def extra_inputs(cfg, guard):
    forbidden = set()
    edges = set()
    specs = study.result("fit-grammar")["groups"]
    if sum(len(s["values"]) == 3 for s in specs) != 32:
        raise ValueError("changed held role groups")
    for s in specs:
        edges.update(edge(a, b) for a, b in combinations(s["values"], 2))
    for _, items in panels.panels(specs):
        for item in items:
            forbidden.add(fingerprint(item.event.text))
            edges.update(edge(a, b) for _, a, b in arithmetic(item.event))
        guard()
    states = {}
    for split in ("development", "transfer"):
        groups = list(state_panel(cfg.seed, split))
        states[split] = fingerprint([[asdict(e) for e in g] for g in groups])
        forbidden.update(fingerprint(e.text) for g in groups for e in g)
    return forbidden, edges, states


def exclusions(cfg, tok, engine, old, guard):
    audit = managed.evidence(410)["data"]
    checked = crossed.seal(cfg, tok, engine, set(map(tuple, audit["excluded"])), guard)
    if fingerprint(checked) != fingerprint(audit["crossed"]):
        raise ValueError("crossed inputs changed")
    blocked, forbidden = earlier.reservations(
        cfg, tok, engine, audit, managed.evidence(415)["data"], guard
    )
    if sorted(forbidden) != old["forbidden"] or blocked != set(map(tuple, old["blocked"])):
        raise ValueError("lost historical reservations")
    extra, edges, states = extra_inputs(cfg, guard)
    forbidden.update(extra)
    blocked.update(edges)
    forbidden.update(
        fingerprint(e.text) for g in crossed.generate(set(map(tuple, audit["excluded"]))) for e in g
    )
    return dict(
        blocked=sorted(blocked),
        forbidden=sorted(forbidden),
        state_panels=states,
        crossed=checked["material"],
    )


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def timing(events):
    cases = {e.member: e for e in events}
    members = ("before", "equal", "after", "missing")
    if (
        set(cases) != set(members)
        or len({(e.text, e.clock.utc, e.clock.event) for e in events}) != 1
    ):
        raise ValueError("unmatched time contrast")
    rows = [cases[k] for k in members]
    (threshold,) = operands(rows[0])
    v = "yes" if " below " in rows[0].text else "no"
    opposite = "no" if v == "yes" else "yes"
    if [e.clock.elapsed for e in rows] != [threshold - 1, threshold, threshold + 1, None] or [
        e.answer for e in rows
    ] != [v, opposite, opposite, "unknown"]:
        raise ValueError("incorrect threshold or missing-clock label")
    codes = [tuple(map(f32, e.clock.features())) for e in rows]
    if len(set(codes)) != 4:
        raise ValueError("aliased physical clock reading")
    return dict(
        n=1,
        distinct=len(set(codes)),
        utc=int(rows[0].clock.utc is not None),
        linear_saturated=int(codes[0][7] == codes[1][7]),
        log_equal=int(codes[0][6] == codes[1][6]),
        distances=[dist(codes[0], codes[1]), dist(codes[1], codes[2])],
    )


def state_target(e):
    """Reparse the emitted facts independently of the generator before accepting labels."""
    pairs = [(k, int(v)) for k, v in REVISED.findall(e.text)]
    xs = operands(e)
    if tuple(v for k, v in pairs) != xs:
        raise ValueError("record layout lost an operand")
    first = {}
    last = {}
    for i, (k, v) in enumerate(pairs):
        first.setdefault(k, i)
        last[k] = i
    revised = len(pairs) > len(first)
    changed = pairs[-1][0] if revised else None
    request = e.text.rsplit(". ", 1)[-1]
    if e.required:
        ((op, a, b),) = e.program
        mentioned = [x for x in re.findall(r"\b[a-z]+\b", request) if x in first]
        if op == 2 and "current sum." in request:
            if len(first) != 2:
                raise ValueError("ambiguous aggregate")
            wanted = set(last.values())
        else:
            if len(mentioned) != 2:
                raise ValueError("unknown updated roles")
            if any(
                t in request
                for t in ("removed from", "taking ", "after removing", "you take", "added to")
            ):
                mentioned.reverse()
            wanted = {last[k] for k in mentioned}
            if (a, b) != tuple(last[k] for k in mentioned):
                raise ValueError("wrong ordered roles")
        if not revised or {a, b} != wanted or len(wanted) != 2:
            raise ValueError("stale or duplicate record")
        return "writer", (
            "left" if a == len(xs) - 1 else "right" if b == len(xs) - 1 else "irrelevant"
        )
    key = request.rstrip(".").split()[-1]
    historical = " original " in request
    slot = (first if historical else last)[key]
    if xs[slot] != int(e.answer):
        raise ValueError("retrieval label disagrees with displayed state")
    scope = ("original" if historical else "current") if revised else "initial"
    return scope, ("changed" if changed == key else "other") if revised else str(slot)


class Audit:
    def __init__(self):
        self.data = Distribution()
        self.roots = set()
        self.counts = Counter()
        self.partial = Counter()
        self.exposure = []
        self.times = []
        self.prompts = []
        self.last = {}
        self.gap = Counter()
        self.labels = defaultdict(Counter)
        self.shortcuts = Counter()
        self.slots = Counter()
        self.patterns = Counter()
        self.widths = defaultdict(Counter)
        self.temporal = Counter()
        self.operators = Counter()
        self.cells = defaultdict(lambda: defaultdict(Counter))
        self.names = defaultdict(Counter)
        self.quarters = defaultdict(Counter)
        self.sections = defaultdict(Counter)
        self.clock_bins = defaultdict(Counter)

    def add(self, cfg, tok, engine, batch, index, blocked, forbidden):
        self.data.add(tok, engine, batch)
        exposure = dict(batch.exposure())
        self.counts.update(exposure)
        self.partial.update(exposure)
        self.exposure.append(fingerprint(exposure))
        if (index + 1) % period(cfg) == 0:
            check_period(1, self.partial)
            self.partial.clear()
        groups = defaultdict(list)
        for ex in batch.examples:
            e = ex.event
            f = e.family
            groups[e.root].append(e)
            digest = fingerprint(e.text)
            self.prompts.append(digest)
            if digest in forbidden or not practice.safe(e, blocked):
                raise ValueError("reserved input")
            if any(
                s in e.text
                for s in (
                    " deducted from ",
                    " taken away from ",
                    " taken from ",
                    " subtracted from ",
                    " reduced by ",
                    " decreased by ",
                    " deduct ",
                    " subtract ",
                )
            ):
                raise ValueError("held grammar")
            self.labels[f].update(ex.counts)
            self.labels[f]["ordinary"] += ex.counts["assistant"] - int(e.required)
            for name in set(identifiers.PATTERN.findall(e.text)):
                n = len(tok.encode(" " + name, add_special_tokens=False).ids)
                self.names[f + "/" + ("required" if e.required else "direct")][str(n)] += 1
            xs = operands(e)
            if f in ("binding", "records"):
                kind, role = state_target(e)
                self.slots[f"{f}/{kind}/{role}"] += 1
                if e.required:
                    self.cells["record_op_revision"][str(e.program[0][0])][role] += 1
                else:
                    self.shortcuts.update(
                        n=1, first=int(xs[0] == int(e.answer)), last=int(xs[-1] == int(e.answer))
                    )
                    if kind != "initial":
                        self.shortcuts.update(
                            revised=1,
                            newest=int(xs[-1] == int(e.answer)),
                            changed_key=int(role == "changed"),
                        )
                    self.slots[f"{f}/position/{xs.index(int(e.answer))}"] += 1
            if f == "time":
                self.temporal[e.answer] += 1
            if e.required:
                op, a, b = e.program[0]
                self.operators[str(op)] += 1
                self.shortcuts["forward"] += int(a < b)
                self.shortcuts["reverse"] += int(b < a)
                self.shortcuts["same"] += int(b == a)
                self.shortcuts["distinct_equal"] += int(a != b and xs[a] == xs[b])
                # Template frame before the operator. Do not give a diagnostic the operator itself.
                layout = (
                    f
                    + "/"
                    + ("front" if e.text.startswith(("Give", "Find")) else "facts")
                    + "/"
                    + str(e.text.count("="))
                )
                self.cells["frame_op"][layout][str(op)] += 1
                self.cells["frame_sign"][layout][sign(int(e.answer))] += 1
                self.cells["batch_position_op"][str((len(self.prompts) - 1) % 16)][str(op)] += 1
            if e.program:
                mode = "supplied" if e.supplied else "executed"
                digits = str(abs(int(e.answer)))
                size = str(len(digits))
                self.widths[mode][size] += 1
                self.quarters[str(min(index * 4 // 1253, 3))][mode + "/" + size] += 1
                self.sections[str(index // 100)][mode + "/" + size] += 1
                self.cells["sign_by_width"][mode + "/" + size][sign(int(e.answer))] += 1
                if len(digits) > 1:
                    self.patterns.update(
                        internal=int("0" in digits[1:-1]),
                        trailing=int(digits.endswith("0")),
                        repeated=int(len(set(digits)) == 1),
                        boundary=int(set(digits) == {"9"}),
                    )
        if len(groups) != 4 or self.roots.intersection(groups):
            raise ValueError("repeated or incomplete roots")
        self.roots.update(groups)
        for g in groups.values():
            f = g[0].family
            if len(g) != 4 or len({e.member for e in g}) != 4 or any(e.family != f for e in g):
                raise ValueError("partial replacement")
            self.gap[f] = max(self.gap[f], index - self.last.get(f, -1) - 1)
            self.last[f] = index
            if f == "time" and "available" in g[0].text:
                bit = 2 if "UTC" in g[0].text else 1
                if (
                    len({e.text for e in g}) != 1
                    or {e.clock.availability for e in g} != set(range(4))
                    or any(e.answer != ("yes" if e.clock.availability & bit else "no") for e in g)
                ):
                    raise ValueError("incorrect availability contrast")
                self.clock_bins["utc" if bit == 2 else "elapsed"]["n"] += 1
            elif f == "time":
                item = timing(g)
                t = self.clock_bins[str(operands(g[0])[0] // 10 * 10)]
                self.times += item.pop("distances")
                t.update(item)
            if f == "invariance" and (
                len({(e.text, e.answer, e.program) for e in g}) != 1
                or {e.clock.availability for e in g} != set(range(4))
            ):
                raise ValueError("broken invariance contrast")

    def finish(self):
        if len(self.roots) != 5012 or self.counts["rows"] != 20048 or len(self.exposure) != 1253:
            raise ValueError("unexpected material size")
        for f in self.last:
            self.gap[f] = max(self.gap[f], 1252 - self.last[f])
        expected = Counter(f for i in range(1253) for f, _ in policy.placements(i))
        if {f: c["rows"] for f, c in self.labels.items()} != {
            f: 4 * n for f, n in expected.items()
        } or max(self.gap.values()) > 32:
            raise ValueError("family count or recency")
        for m, quota in (("executed", 150), ("supplied", 500)):
            if any(
                self.cells["sign_by_width"][m + "/" + str(w)][sign] == 0
                for w in range(1, 7)
                for sign in ("neg", "pos")
            ):
                raise ValueError("missing signed supervision by width")
            for w in ("5", "6"):
                k = m + "/" + w
                if (
                    self.widths[m][w] < quota
                    or any(v[k] < 20 for v in self.quarters.values())
                    or any(v[k] == 0 for v in self.sections.values())
                ):
                    raise ValueError("missing long results")
        if (
            any(
                not self.cells["record_op_revision"][str(op)][role]
                for op in (2, 3)
                for role in ("left", "right", "irrelevant")
            )
            or not self.shortcuts["distinct_equal"]
            or not self.shortcuts["same"]
            or not all(self.patterns.values())
            or self.temporal != dict(yes=462, no=462, unknown=276)
            or not 0.34 <= self.counts["calls"] / self.counts["routing"] <= 0.43
        ):
            raise ValueError("inadequate retention contrasts")
        stats = self.data.report()
        v = stats["tables"]["operation_sign/visible"]
        if v["2"] != v["3"] or set(v["2"]) != {"neg", "pos", "zero"} or min(v["2"].values()) == 0:
            raise ValueError("visible operation determines sign")
        return dict(
            version=policy.VERSION,
            groups=len(self.roots),
            prompts=fingerprint(self.prompts),
            unique_prompts=len(set(self.prompts)),
            exposure=dict(self.counts),
            remaining=dict(self.partial),
            labels=dict(self.labels),
            slots=dict(self.slots),
            timing=dict(self.clock_bins),
            clock_distance=[min(self.times), max(self.times)],
            patterns=dict(self.patterns),
            widths=dict(self.widths),
            quarters=dict(self.quarters),
            sections=dict(self.sections),
            shortcuts=dict(
                self.shortcuts,
                dominant_opcode=max(self.operators.values()),
                dominant_time=max(self.temporal.values()),
            ),
            opcodes=dict(self.operators),
            gaps=dict(self.gap),
            temporal=dict(self.temporal),
            identifiers=dict(self.names),
            tables={k: dict(v) for k, v in self.cells.items()},
            associations={k: association(v) for k, v in self.cells.items()},
            distribution=stats,
        )


def build(cfg, corpus, engine, initial, control, reserved, guard, applied=None):
    if len(control) != STEPS or (applied is not None and len(applied) != STEPS):
        raise ValueError("wrong comparison size")
    cursor = initial.cursor
    audit = Audit()
    blocked = set(map(tuple, reserved["blocked"]))
    forbidden = set(reserved["forbidden"])
    items = []
    natural = []
    order = []
    for j in range(STEPS + 1):
        if j % 32 == 0:
            guard()
        stream, i, d = cursor.next(cfg)
        if stream == "text":
            key = fingerprint([d, *corpus.batch(cursor.text_steps * 4096, 4096, 1024)])
            count = dict(natural=4096)
        else:
            batch = policy.examples(cfg, corpus.tokenizer, engine, i, blocked, forbidden)
            if batch.depth != d:
                raise ValueError("wrong event depth")
            key = batch.identity
            count = dict(batch.exposure())
            audit.add(cfg, corpus.tokenizer, engine, batch, i, blocked, forbidden)
        if j == STEPS:
            if stream != "text" or i != 11283 or d != 3:
                raise ValueError("unexpected following schedule")
            break
        ref = control[j]
        if (ref["update"], ref["stream"], ref["depth"], ref["lr_fraction"]) != (
            BASE + j + 1,
            stream,
            d,
            1.0,
        ):
            raise ValueError("changed training coordinates")
        if stream == "text":
            if ref["work"] != key or ref["exposure"] != count:
                raise ValueError("different natural training")
            natural.append(key)
        elif key == ref["work"]:
            raise ValueError("expected new procedural identity")
        if applied is not None:
            actual = applied[j]
            if (
                any(actual[k] != ref[k] for k in ("update", "stream", "depth", "lr_fraction"))
                or actual["work"] != key
                or actual["exposure"] != count
            ):
                raise ValueError("applied work differs from seal")
        order.append((stream, i, d))
        items.append(key)
        cursor = cursor.applied(cfg)
    if len(natural) != 11283 or (cursor.text_steps, cursor.event_steps, cursor.stage) != (
        37162,
        3605,
        1,
    ):
        raise ValueError("changed matched cursor")
    return dict(
        work=items,
        next=key,
        events=audit.exposure,
        order=fingerprint(order),
        natural=fingerprint(natural),
        control=fingerprint([r["work"] for r in control]),
        cursor=vars(cursor),
        stats=audit.finish(),
    )
