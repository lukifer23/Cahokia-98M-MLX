"""Realized labels and held-out identities, including non-nominal replenishment."""

from collections import Counter
from itertools import product
import unittest

from cahokia.iii.batch import audit, arithmetic, check_period, event_batch, group, period, protected
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.events import transfer_cell, withheld
from cahokia.iii.protocol import Review, panel, metadata, scenario_plan
from cahokia.compute.decimal import DecimalEngine
from tests.iii.support import tokenizer
from tests.iii.study import resolved, unordered


class Realized(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Config.load()
        cls.t = tokenizer()
        cls.e = DecimalEngine()

    def test_longitudinal(self):
        p = panel(self.c, self.t, self.e, Review())
        self.assertEqual(
            fingerprint([metadata(x) for x in p]),
            "a32d15f998be48515a0c87ecc814febb124cfc5626f3eaaff45adbcf67aaf4ff",
        )
        self.assertEqual(sum(len(x.requests) for x in p), 5689)
        for family, n in (("copy", 41), ("echo", 40)):
            values = [s.events[s.requests[0][0]].answer for s in p if s.family == family]
            self.assertEqual(len(values), 64)
            self.assertEqual(sum(len(v.lstrip("-")) <= 3 for v in values), n)

    def test_transfer_factorial_including_replacements(self):
        review = Review(split="transfer")
        for family in ("copy", "echo"):
            for retry in (False, True):
                seen = Counter()
                ops = Counter()
                for i in range(64):
                    s = scenario_plan(self.c, self.t, self.e, review, family, i)
                    if retry:
                        old = s
                        s = scenario_plan(
                            self.c,
                            self.t,
                            self.e,
                            review,
                            family,
                            i,
                            forbidden={fingerprint(s.events[0].text)},
                        )
                        self.assertNotEqual(s.identity, old.identity)
                        self.assertNotEqual(s.events[0].text, old.events[0].text)
                    row = s.events[s.requests[0][0]]
                    value = int(row.answer)
                    self.assertTrue(withheld(value))
                    k = (
                        int(70000 <= abs(value) < 80000),
                        int(value < 0),
                        int(row.member) % 2,
                        int(row.text.startswith("Write ")),
                        row.clock.availability,
                    )
                    cell = transfer_cell(self.c.seed, family, i)
                    self.assertEqual(
                        k, (cell.high, cell.negative, cell.adjacent, cell.style, cell.availability)
                    )
                    seen[k] += 1
                    if row.program:
                        ops[k[0], k[1], row.program[0][0]] += 1
                self.assertEqual(
                    seen, Counter(product(range(2), range(2), range(2), range(2), range(4)))
                )
                if ops:
                    self.assertEqual(
                        ops, Counter({k: 8 for k in product(range(2), range(2), (2, 3))})
                    )

    def test_period_assertions(self):
        self.assertEqual(period(self.c), 16)
        first = audit(self.c, self.t)[0]["exposure"]
        self.assertEqual(
            [
                first[k]
                for k in ("rows", "assistant", "returns", "routing", "calls", "fields", "places")
            ],
            [256, 949, 128, 160, 32, 128, 447],
        )
        for key in (
            "writer/1/2",
            "writer/3/0",
            "route/3/call",
            "route/2/direct",
            "result/1/negative",
            "position/3",
        ):
            with self.assertRaises(ArithmeticError):
                check_period(0, Counter(dict(first, **{key: 0})))
        for stage in range(4):
            for start in (16, 128, 1008):
                c = Counter()
                for i in range(start, start + 16):
                    batch = event_batch(self.c, self.t, self.e, stage, i)
                    c.update(batch.exposure())
                    if stage == 0:
                        for row in batch.examples:
                            if row.event.required:
                                self.assertEqual(row.event.family, "action")
                                self.assertIn(row.event.program[0][0], (2, 3))
                                self.assertLessEqual(abs(int(row.event.answer)), 38)
                check_period(stage, c)

    def test_cross_family_resolved_instructions(self):
        keys = set()
        for split in ("development", "transfer"):
            for i in range(64):
                tests = group(self.c, self.t, self.e, split, "action", i)[0]
                for x in tests:
                    keys.update(resolved(self.e, x.event))
        protected_pairs = unordered(keys)
        rejected = 0
        for stage in range(4):
            for i in range(16):
                batch = event_batch(self.c, self.t, self.e, stage, i)
                rejected += batch.retries.get("arithmetic", 0)
                for x in batch.examples:
                    actual = tuple(resolved(self.e, x.event))
                    self.assertEqual(actual, arithmetic(x.event))
                    self.assertFalse(protected(x.event))
                    self.assertFalse(unordered(actual) & protected_pairs)
        self.assertGreater(rejected, 0)

    def test_tiers_and_substitution_minima(self):
        from cahokia.iii.protocol import TIERS, minimums

        for stage, pairs in enumerate((4, 12, 24, 24)):
            self.assertEqual(minimums(stage)["substitution"], pairs)
            self.assertEqual(minimums(stage)["copy"], 48)
            self.assertEqual(minimums(stage)["echo"], 16)
        self.assertEqual(minimums(2)["joint_edits"], 8)
        for tier, n in TIERS.items():
            settings = Review(roots=n)
            self.assertEqual(settings.tier, tier)
            self.assertEqual(settings.eligible, n == 64)
            self.assertIsNotNone(settings.identity)
            for changed in (
                Review("transfer", n),
                Review("support", n),
                Review(depth=3, roots=n),
                Review(message="zero", roots=n),
            ):
                self.assertNotEqual(settings.identity, changed.identity)
                self.assertFalse(changed.eligible)
        self.assertFalse(Review(roots=63).eligible)

    def test_known_operands_and_unseen_graphs(self):
        work = []
        plans = panel(self.c, self.t, self.e, Review(split="support"), proven=work)
        self.assertEqual(len(work), 77)
        self.assertEqual(len(plans), 128)
        self.assertEqual(sum(len(s.requests) for s in plans), 896)
        examples = set()
        prompts = set()
        for i, digest in enumerate(work):
            batch = event_batch(self.c, self.t, self.e, 0, i)
            self.assertEqual(batch.identity, digest)
            for row in batch.examples:
                prompts.add(row.event.text)
                examples.update(resolved(self.e, row.event))
        for p in plans:
            for test in p.events:
                ops = resolved(self.e, test)
                self.assertNotIn(test.text, prompts)
                self.assertTrue(set(ops[:2]) <= examples)
                if p.family == "fork":
                    self.assertEqual(len(ops), 3)
                    self.assertEqual(test.program[-1][1:], (32, 33))
                    self.assertTrue(
                        all(addr < 2 for _, a, b in test.program[:2] for addr in (a, b))
                    )
                else:
                    self.assertLessEqual(len(ops), 1)
        for i in range(64):
            first, second = plans[i].events, plans[i + 64].events
            self.assertEqual(first[0].clock, second[0].clock)
            self.assertNotEqual(second[0].answer, second[1].answer)
