"""Reproducible CPU checks with real semantic worlds and the verified WASM engine."""

from collections import Counter
from dataclasses import replace
from math import inf, nan
import unittest

import numpy as np

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.execution import Clock
from cahokia.iv.acquire import catalog
from cahokia.iv.batch import check_tape
from cahokia.iv.corpus import DOMAINS, WIDTHS, TILE, work
from cahokia.iv.features import numeric, clock_nodes, comparisons, outside
from cahokia.iv.schedule import Cursor, bounds, phases, MAX_TEXT, event_depth, families, bucket
from cahokia.iv.spans import extract
from cahokia.iv.worlds import FAMILIES, draw_world
from cahokia.iv.curate import Clusters, partition
from cahokia.data.mixture import signature


class Contracts(unittest.TestCase):
    def test_numeric(self):
        epoch = 1_800_000_000
        x = np.array([[epoch - 1, epoch, epoch + 1, epoch, 0, -1, 1, 0, 0.25]])
        known = np.array([[1, 1, 1, 1, 1, 1, 1, 0, 1]], dtype=bool)
        features = numeric(x, known)
        self.assertEqual(features.shape, (1, 9, 32))
        self.assertEqual(features[0, -1, 7], 0.25)
        self.assertTrue((features[0, 7] == 0).all())
        self.assertFalse(np.array_equal(features[0, 4], features[0, 7]))
        self.assertTrue(np.array_equal(features[0, 1], features[0, 3]))
        f = comparisons(x, known)[0]
        self.assertGreater(f[2, 1, 0], 0.7)
        self.assertLess(f[0, 1, 0], -0.7)
        self.assertTrue(np.array_equal(f[1, 3, :4], np.zeros(4)))
        self.assertTrue(np.array_equal(f[1, 3, 4:8], np.ones(4)))
        np.testing.assert_array_equal(f[1, 7], [0] * 8 + [1, 0])
        np.testing.assert_array_equal(f[7, 1], [0] * 8 + [0, 1])
        self.assertTrue(np.array_equal(f[5, 6, :4], -f[6, 5, :4]))
        self.assertEqual(clock_nodes(Clock(86401, 0)), (0, 86401, 1))
        self.assertEqual(outside(Clock(2**32, 0)), (False, True, False))
        for v in (nan, inf, -inf):
            with self.assertRaises(ValueError):
                clock_nodes(Clock(v, None))
            with self.assertRaises(ValueError):
                clock_nodes(Clock(1, v))
        with self.assertRaises(ValueError):
            clock_nodes(Clock(None, -1))

    def test_mixed_cursor(self):
        n = TILE * 112
        c = Cursor()
        events = Counter()
        while item := c.next(n):
            if item.stream == "event":
                self.assertEqual(item.index, events[item.phase])
                events[item.phase] += 1
            else:
                self.assertEqual(item.index, c.text)
            c = c.advance(item)
        self.assertEqual(c.text, n)
        self.assertEqual([events[i] for i in range(5)], list(phases(n)))
        self.assertEqual(c.update, n + sum(phases(n)))
        self.assertEqual(c.clocks, 3 * [c.update] + [c.events])
        with self.assertRaises(ValueError):
            replace(c, events=c.events - 3).next(n)
        with self.assertRaises(ValueError):
            Cursor(events=1).next(n)
        for phase, end in enumerate(bounds(MAX_TEXT)):
            for j in range(8):
                self.assertEqual(len(families(phase, j)), 4)
            self.assertEqual(set(sum((families(phase, j) for j in range(8)), ())), set(FAMILIES))
            self.assertEqual(sorted(event_depth(phase, j) for j in range(4)), [1, 2, 2, 3])
        self.assertEqual(set(bucket(4, k) for k in range(2000)), {128, 256, 512, 1024})

    def test_balanced_tiles(self):
        for tile in (0, 1, 128, MAX_TEXT // TILE - 1):
            items = [work(i + tile * TILE) for i in range(TILE)]
            for domain, n in zip(DOMAINS, WIDTHS, strict=True):
                cells = [(offset, d) for k, offset, d in items if k == domain]
                self.assertEqual([v for v, _ in cells], list(range(tile * n, (tile + 1) * n)))
                self.assertEqual(sorted(d for _, d in cells), sorted([1, 2, 2, 3] * (n // 4)))

    def test_public_catalog_and_clusters(self):
        files = catalog()
        self.assertEqual(len(files), 49)
        self.assertEqual(sum(r["size"] for r in files.values()), 8062555910)
        self.assertEqual(len(set(r["sha256"] for r in files.values())), 49)
        d = Clusters()
        text = " ".join("sequence" + str(i) for i in range(180))
        exact, anchors = signature(text)
        d.add(exact, anchors)
        self.assertEqual(d.duplicate(*signature(text.upper())), "exact_duplicate")
        self.assertEqual(d.duplicate(*signature(text + " final")), "near_duplicate")
        self.assertIn(partition(exact.hex()), ("train", "dev", "blind"))

    def test_worlds_and_bounded_engine(self):
        engine = DecimalEngine()
        writes = set()
        operations = set()
        times = set()
        direct = set()
        for i in range(128):
            for family in FAMILIES:
                cases = draw_world("train", i, family, i % 5)
                self.assertEqual(len(cases), 4)
                self.assertEqual(len({c.opening for c in cases}), 1)
                for c in cases:
                    match = extract(c.text)
                    self.assertEqual(match.values, c.values, (family, i, match.reason))
                    self.assertNotEqual(match.status, "unsupported")
                    if c.tape:
                        values = c.supplied or match.values
                        expected = check_tape(c.tape, values)
                        result = engine.run(c.tape, values)
                        self.assertEqual(result.trace, expected)
                        self.assertEqual(str(result.value), c.answer)
                        if c.required:
                            writes.add(len(c.tape))
                            operations.add(c.tape[0][0])
                            if family == "temporal":
                                times.add(c.tape[0][0])
                    elif c.direct >= 0:
                        self.assertEqual(c.answer, str(c.values[c.direct]))
                        if family == "revision":
                            direct.add(c.wording)
                    else:
                        self.assertEqual(c.answer, "unknown")
        self.assertEqual(writes, set(range(1, 9)))
        self.assertEqual(operations, set(range(1, 8)))
        self.assertEqual(times, {2, 3, 4, 6, 7})
        self.assertEqual(direct, {"original", "current"})
        out = engine.run(((2, 0, 1),), (2147483647, 1))
        self.assertEqual((out.status, out.value), ("overflow", None))
        with self.assertRaises(ValueError):
            check_tape(((1, 0, 32),) * 9, (1,))
