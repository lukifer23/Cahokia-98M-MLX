"""Public three-record exposure, causal labels, split isolation and study restrictions."""

from collections import Counter
from dataclasses import replace
from itertools import permutations
from time import monotonic
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import event_batch, operands, protected
from cahokia.iii.config import Config
from cahokia.iii.limits import Limits
from scripts.iii_pair import window
from scripts.iii_route.display import panel, score
from scripts.iii_route.practice import FIRST
from scripts.iii_route.three import apply, placements
from scripts.iii_route.study import triple, routing
from tests.iii.support import public_home, tokenizer


class Three(unittest.TestCase):
    def test_insertions(self):
        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        batches = [event_batch(cfg, tok, engine, 0, i) for i in range(FIRST, FIRST + 256)]
        positions = placements(batches, cfg.seed)
        self.assertEqual(positions, placements(batches, cfg.seed))
        self.assertEqual(len(positions), 128)
        cells, periods = Counter(), Counter()
        for (i, j), pos in positions.items():
            old = batches[i]
            new = apply(cfg, tok, engine, old, [[j, pos]])
            periods[i // 16, old.depth] += 1
            self.assertEqual(old.exposure(), new.exposure())
            for k, (before, after) in enumerate(zip(old.examples, new.examples, strict=True)):
                if k // 4 != j:
                    self.assertEqual(before, after)
                    continue
                a, b = before.event, after.event
                v = operands(b)
                self.assertEqual(len(set(v)), 3)
                self.assertEqual(v[:pos] + v[pos + 1 :], operands(a))
                self.assertEqual(replace(b, text=a.text, program=a.program, root=a.root), a)
                self.assertEqual(before.payload, after.payload)
                self.assertEqual(
                    before.y[before.decision :][: sum(before.mask)],
                    after.y[after.decision :][: sum(after.mask)],
                )
                self.assertFalse(protected(b))
                if b.required:
                    op, x, y = b.program[0]
                    cells[op, x, y] += 1
                    self.assertNotIn(pos, (x, y))
        self.assertEqual(
            periods, {(i, d): n for i in range(16) for d, n in [(1, 2), (2, 4), (3, 2)]}
        )
        self.assertEqual(len(cells), 12)
        self.assertEqual(set(cells.values()), {21, 22})
        with self.assertRaises(ValueError):
            placements(batches[1:], cfg.seed)
        with self.assertRaises(ValueError):
            apply(cfg, tok, engine, old, [[j, pos], [j, pos]])

    def test_panel(self):
        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        with public_home():
            guard = Limits(monotonic() + 60).check
            groups, digest, shared = panel(cfg, tok, engine, guard)
            self.assertEqual(digest, panel(cfg, tok, engine, guard)[1])
        self.assertEqual(len({g[0].root for g in groups}), 64)
        self.assertEqual(len({e.text for g in groups for e in g}), 1536)
        self.assertEqual(
            Counter(g[0].clock.availability for g in groups), {i: 16 for i in range(4)}
        )
        pairs = set()
        for g in groups:
            self.assertEqual(len(set(e.clock for e in g)), 1)
            self.assertEqual({operands(e) for e in g}, set(permutations(operands(g[0]))))
            counts = Counter()
            for direct, use in zip(g[::2], g[1::2], strict=True):
                self.assertTrue(protected(use))
                op, x, y = use.program[0]
                counts[x, y] += 1
                self.assertEqual(op, 3)
                v = operands(use)
                self.assertEqual(int(direct.answer), v[x])
                self.assertEqual(int(use.answer), v[x] - v[y])
                pairs.add(tuple(sorted([v[x], v[y]])))
            self.assertEqual(counts, {k: 2 for k in permutations(range(3), 2)})
        self.assertEqual(len(pairs), 64)
        with self.assertRaises(ValueError):
            score(dict(root=g[0].root, scores=[]), g)

    def test_admission(self):
        self.assertNotEqual(routing.home(), triple.home())
        self.assertEqual(triple.phase("triple"), window.TRAIN)
        self.assertEqual(triple.jobs["triple"], 5400)
        self.assertLess(sum(triple.jobs.values()) - 5400, 1800)
        self.assertEqual(triple.phase("display-control"), window.REVIEW)
        for name in ("control", "routing", "choice-control", "paired"):
            with self.assertRaises(ValueError):
                triple.phase(name)
