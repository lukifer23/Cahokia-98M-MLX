"""Public invariants for the prospective event treatment. No evaluation roots required."""

import unittest
from collections import Counter

import numpy as np

from cahokia.compute.decimal import DecimalEngine
from cahokia.iv.features import clock_nodes
from cahokia.iv.grounding import balanced, distinct
from cahokia.iv.reframe import clock_pair, reword
from cahokia.iv.repair_material import BOUNDARY, EVENTS, blocks, start
from cahokia.iv.schedule import MAX_TEXT
from cahokia.iv.spans import extract
from cahokia.iv.worlds import World


class Grounding(unittest.TestCase):
    def test_continuous_schedule(self):
        c = BOUNDARY
        self.assertEqual(c.update, 100356)
        self.assertEqual(c.clocks, [100356] * 3 + [15191])
        self.assertEqual(c.labels, 348835840)
        self.assertEqual(c.next(MAX_TEXT).index, 85165)
        while c.next(MAX_TEXT).stream == "text":
            c = c.advance(c.next(MAX_TEXT))
        first = c.next(MAX_TEXT)
        self.assertEqual((first.phase, first.index), (1, 10589))
        plan = list(blocks())
        self.assertEqual(len(plan), len(set(n for *_, n in plan)))
        self.assertEqual(sum(b - a for p, a, b, n in plan), 46865)
        for phase, n in enumerate(EVENTS):
            indexes = [i for p, a, b, _ in plan if phase == p for i in range(a, b)]
            self.assertEqual(indexes, list(range(start(phase), n)))

    def test_binding_weights_across_micros(self):
        rows = World("train", 14, "revision", 2).render()
        earlier = [r.entities[k] in r.entities[:k] for r in rows for k in range(len(r.entities))]
        mask = np.ones(len(earlier) + 3, dtype=bool)
        mask[-3:] = False
        positive = np.array(earlier + [False] * 3)
        weights = balanced(mask, positive)
        self.assertAlmostEqual(float(weights[positive].sum()), len(earlier) / 2, places=5)
        self.assertAlmostEqual(float(weights[~positive].sum()), len(earlier) / 2, places=5)
        self.assertEqual(weights[~mask].sum(), 0)
        self.assertGreater(float(weights.max()), 1)
        for single in (mask, ~mask):
            np.testing.assert_array_equal(balanced(mask, single), mask)
        np.testing.assert_array_equal(balanced(~(mask | ~mask), positive), np.zeros(mask.shape))

    def test_keep_valid_alternatives(self):
        for op in range(2, 8):
            self.assertEqual(distinct((op, 3, 2), (op, 2, 3)), op in (3, 5))
            self.assertFalse(distinct((op, 1, 1), (op, 1, 1)))
            self.assertTrue(distinct((op, 3, 2), (op, 2, 4)))

    def test_changed_language_and_clocks(self):
        engine = DecimalEngine()
        words = Counter()
        controls = Counter()
        for i in range(200):
            for family in ("revision", "operations", "temporal", "comparison", "register"):
                w = World("train", i, family, 2)
                original = w.render()
                altered = clock_pair(w, original)
                if altered != original:
                    source = original[0].relation[0] - 32
                    self.assertEqual(len({c.clock for c in altered}), 2)
                    self.assertEqual(len({clock_nodes(c.clock)[source] for c in altered}), 1)
                    controls[source] += 1
                    for is_program in (True, False):
                        pair = [c for c in altered if c.required == is_program]
                        self.assertEqual(
                            len({(c.text, c.answer, c.tape, c.direct) for c in pair}), 1
                        )
                for c in altered:
                    revised = reword(w, c)
                    self.assertEqual(c.values, extract(revised.text).values)
                    self.assertEqual(c.tape, revised.tape)
                    self.assertEqual(c.answer, revised.answer)
                    self.assertNotIn("deducted from", revised.text)
                    self.assertNotIn("the replacement entry for", revised.text.lower())
                    if revised.required and "the result " in revised.text:
                        words[revised.tape[0][0]] += 1
                        out = engine.run(revised.tape, revised.values)
                        self.assertEqual((out.status, str(out.value)), ("ok", revised.answer))
        self.assertEqual(set(words), set(range(1, 8)))
        self.assertEqual(set(controls), {0, 1, 2})
