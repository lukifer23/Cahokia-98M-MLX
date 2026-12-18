"""Clock, real allocation, migration and full-world tests without any model observations."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import prod
import os
from unittest import TestCase, skipUnless

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import RejectGroup, arithmetic, operands, verify_event, check_period
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import depth
from scripts import iii_binding_coverage as coverage
from scripts.binding import curriculum as prior
from scripts.deliberation import (
    spec,
    custody,
    curriculum,
    release,
    scenarios,
    panel,
    score,
    runtime,
)
from scripts.retention import curriculum as retention
from tests.iii.support import tokenizer, public_home


class Deliberation(TestCase):
    def test_receipt_limits_and_cursor(self):
        self.assertEqual(custody.receipt()["identity"], custody.RECEIPT)
        self.assertEqual((spec.DEADLINE - spec.RECEIVED, spec.ACTIVE), (108000, 79200))
        self.assertEqual(release.clock([], spec.RECEIVED)["left"], 79200)
        with self.assertRaises(TimeoutError):
            release.clock([], spec.DEADLINE - 90, 120)
        with self.assertRaises(TimeoutError):
            release.clock([], spec.RECEIVED, 79000, 201)
        self.assertEqual(spec.horizon(spec.START, 16, spec.TARGETS), (76369, spec.FINAL))
        cfg = spec.config()
        self.assertEqual(spec.START.next(cfg), ("text", 18823, 1))
        self.assertEqual(spec.FINAL.text_steps * 4096, 283398144)
        self.assertEqual(spec.FINAL.next(cfg), ("text", 43310, 3))
        self.assertFalse(
            replace(spec.FINAL, text_steps=spec.FINAL.text_steps - 1).in_band(cfg, spec.TARGETS)
        )
        with self.assertRaises(ValueError):
            spec.horizon(spec.START, 0, spec.TARGETS)

    def test_complete_map(self):
        old = spec.recipe.config().model
        new = spec.config().model
        self.assertEqual([spec.commitment(d) for d in (1, 2, 3)], [1, 2, 2])
        with self.assertRaises(ValueError):
            spec.commitment(True)
        self.assertEqual(new.summary()["parameters"], 82051792)
        self.assertEqual(sum(map(prod, new.additions().values())), 2083729)
        self.assertEqual(new.summary()["state_bytes"], 718021092)
        mapping = spec.mapping()
        self.assertEqual(
            {k: tuple(v["shape"]) for k, v in mapping["model"].items() if v["mode"] == "copy"},
            old.inventory(),
        )
        self.assertEqual(
            {
                k: (tuple(v["shape"]), v["dtype"])
                for k, v in mapping["optimizer"].items()
                if v["mode"] == "copy"
            },
            old.optimizer_inventory(),
        )
        self.assertEqual(sum(v["mode"] == "zero" for v in mapping["optimizer"].values()), 20)
        self.assertEqual(spec.config().training, spec.recipe.config().training)

    def test_source_cut(self):
        sets = [set(), set()]
        for i in range(prior.FIRST, prior.STOP):
            for f, j in retention.placements(i):
                v = prior.assignments().get((f, j))
                if v:
                    sets[int(i >= curriculum.FIRST)].add((f, v.world))
        self.assertEqual(len(sets[0]), 637)
        self.assertEqual(sets[0] & sets[1], {("conditional", 167)})
        self.assertEqual(prior.assignments()["conditional", 834].variant, 1)
        self.assertEqual(prior.assignments()["conditional", 835], curriculum.CARRY)
        self.assertEqual(spec.BASE, 49161)

    def test_complete_placement(self):
        slots = defaultdict(list)
        cfg = spec.config()
        counts = Counter()
        for i, parts in curriculum.plan().items():
            self.assertEqual(len(parts), 4)
            self.assertEqual(len({s.family for s in parts}), 4)
            for s in parts:
                if s.carried:
                    self.assertEqual(
                        (i, s.family, s.world, s.count, s.part), (2091, "conditional", 167, 2, 0)
                    )
                else:
                    slots[s.family, s.world, s.count].append(s.part)
                counts[s.family, depth(cfg, 1, "event", i)] += 4
        for (_, _, n), v in slots.items():
            self.assertEqual(sorted(v), list(range(n)))
        self.assertEqual(sum(counts.values()), 43536)
        for f in ("records", "integrated", "conditional", "time", "route", "reduction"):
            self.assertGreater(min(counts[f, d] for d in range(1, 4)), 0)
        self.assertEqual(sum(n for (f, d), n in counts.items() if f == "records"), 5440)

    def test_matched_speed_strata(self):
        cfg = spec.config()
        p = spec.START
        for j in range(4):
            seen = Counter()
            for _ in range(400):
                s, _, d = p.next(cfg)
                seen[s, d] += 1
                p = p.applied(cfg)
            self.assertEqual(runtime.strata(spec.BASE + 400 * j + 1), seen)
        self.assertNotEqual(runtime.strata(spec.BASE + 1), runtime.strata(spec.BASE + 801))
        with self.assertRaises(ValueError):
            runtime.block([], 1)


class WorldTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = DecimalEngine()

    def group(self, f, w, parameter=0):
        n = curriculum.WIDTHS[f]
        for i in range(256):
            try:
                group = scenarios.world(f, w, n, parameter, i)
            except RejectGroup:
                continue
            self.assertEqual(len(group), 4 * n)
            for e in group:
                operands(e)
                arithmetic(e)
                verify_event(self.engine, e)
                self.assertLessEqual(len(e.program), 7)
            return group
        self.fail("no valid world")

    def test_crossed_revisions(self):
        for i in range(8):
            events = self.group("records", i)
            for j in range(0, 24, 8):
                for a, b in zip(events[j : j + 4], events[j + 4 : j + 8], strict=True):
                    self.assertEqual(a.answer, b.answer)
                    self.assertEqual(arithmetic(a), arithmetic(b))
                e = events[j + 3]
                _, left, right = e.program[0]
                self.assertEqual(
                    (left == len(operands(e)) - 1, right == len(operands(e)) - 1), (j == 0, j == 8)
                )

    def test_time_and_conditional(self):
        for w in range(8):
            numerical = self.group("conditional", w)
            elapsed = self.group("time", w)
            for g in (numerical, elapsed):
                for k in range(4):
                    a, b, c, d, e = (z.answer for z in g[k:20:4])
                    self.assertEqual(a, b)
                    self.assertNotEqual(b, c)
                    self.assertEqual(c, d)
                    self.assertEqual(d, e)
            for k in range(4):
                self.assertEqual(len({e.text for e in elapsed[k:24:4]}), 1)
                self.assertEqual(elapsed[k + 20].answer, "unknown")
                self.assertIsNone(elapsed[k + 20].clock.elapsed)
            utc = elapsed[24:]
            self.assertEqual([e.clock.elapsed is None for e in utc], [True, False] * 2)
            self.assertEqual(len({e.text for e in utc}), 1)
            for e in utc:
                t = e.clock.utc
                correct = t is not None if w % 2 else t % 86400 < 43200
                self.assertEqual(e.answer, "yes" if correct else "no")
            for k in range(5):
                a, b, c, d = (e.answer for e in numerical[4 * k : 4 * k + 4])
                self.assertEqual((a, b), (d, c))
                self.assertNotEqual(a, b)

    def test_real_executions_and_registers(self):
        for i in range(6):
            for n in (3, 4, 6, 8):
                events = self.group("reduction", i, n)
                for a, b in zip(events[:3], events[4:7], strict=True):
                    self.assertEqual(a.answer, b.answer)
                    self.assertEqual(len(a.program), n - 1)
                    self.assertEqual(operands(a), operands(b)[::-1])
            sequence = self.group("integrated", i)
            self.assertEqual(sum(e.required for e in sequence), 14)
            self.assertEqual(sequence[-2].program[-1], (4, 32, 32))
            self.assertEqual(sequence[-3].program[0], (3, 0, 3))

    def test_routing(self):
        for i in range(48):
            g = self.group("route", i)
            self.assertEqual(len({operands(e) for e in g}), 1)
            self.assertEqual(
                {(e.required, bool(coverage.KEYWORD.search(e.text.lower()))) for e in g},
                {(False, False), (True, True), (False, True), (True, False)},
            )
            self.assertEqual(g[0].answer, g[1].answer)
            self.assertEqual(g[2].program, g[3].program)


@skipUnless(os.environ.get("CAHOKIA_PUBLIC_DELIBERATION") == "1", "isolated full public packing")
class FullPacking(TestCase):
    def test_real_panel_and_training_stream(self):
        with public_home():
            tok = tokenizer()
            engine = DecimalEngine()
            cfg = spec.config()
            initial = dict(blocked=[], forbidden=[])
            groups, seal, locks = panel.generate(tok, engine, initial, lambda: None)
            self.assertEqual(len(groups), 192)
            self.assertEqual(seal["baselines"]["route"]["keyword_rule"], 128)
            self.assertEqual(
                seal["baselines"]["comparison"],
                dict(constant=384, equality_only=384, availability_only=512, blind=384),
            )
            self.assertEqual(seal["manifest"], panel.identity(groups)["manifest"])
            self.assertEqual(max(len(e.program) for g in groups for e in g), 8)
            stream = curriculum.Stream(cfg, tok, engine, locks)
            partial = Counter()
            material = []
            for j in range(curriculum.FIRST, curriculum.STOP):
                batch = stream.batch(j)
                if j == curriculum.FIRST:
                    original = prior.Stream(cfg, tok, engine, locks).batch(j)

                    def pending(t):
                        return {x.event for x in t.examples if x.event.family == "conditional"}

                    self.assertEqual(pending(batch), pending(original))
                    self.assertEqual(len(pending(batch)), 4)
                    self.assertNotEqual(original.identity, batch.identity)
                material.append(batch.identity)
                self.assertEqual(len(batch.examples), 16)
                if j >= curriculum.ALIGNED:
                    partial.update(batch.exposure())
                    if j % 16 == 15:
                        check_period(1, partial)
                        partial.clear()
            self.assertEqual(partial["rows"], 192)
            self.assertEqual(len(set(material)), 2721)
            self.assertEqual(stream.batch(curriculum.FIRST).identity, material[0])
            self.assertNotEqual(fingerprint(initial), fingerprint(locks))
            with self.assertRaises(ValueError):
                stream.batch(curriculum.STOP)
            with self.assertRaises(ValueError):
                score.paired([], [], "state")
