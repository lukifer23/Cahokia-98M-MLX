"""No private model, protected data, or generated predictions as fixtures."""

from dataclasses import replace
import os
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import check, sign
from cahokia.iii.checks import cpu_check
from cahokia.iii.config import Config
from scripts.iii_analysis.curriculum import identities
from scripts.iii_foundation.binding import _available, panel
from scripts.iii_probe.data import rows, assign, validate
from scripts.iii_probe.metrics import score, comparison
from scripts.iii_probe.study import limits, DIAG, TRAIN, FINAL
from scripts.iii_route import display
from tests.iii.support import tokenizer


class Probes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.tok, cls.eng = Config.load(), tokenizer(), DecimalEngine()
        args = cls.cfg, cls.tok, cls.eng
        displays, _, _ = display.panel(*args, lambda: None)
        previous = {
            pair
            for group in [*[p.events for _, p in panel(*args)], *displays]
            for pair in identities(group)
        }
        cls.specs = assign(cls.cfg.seed, _available(*args), previous)

    def test_counterfactuals(self):
        seen = set()
        for s in self.specs:
            cases = list(rows(s, controls=False))
            n = len(s["values"])
            self.assertEqual(len(cases), 36 if n == 3 else 4)
            self.assertEqual(len({e.event.text for e in cases}), len(cases))
            self.assertEqual(len({e.labels for e in cases}), n * (n - 1))
            self.assertEqual(len({int(e.event.answer) for e in cases}), n * (n - 1))
            keys = identities(e.event for e in cases)
            self.assertFalse(seen & keys)
            seen.update(keys)
        events = list(rows(self.specs[0]))
        for e in events:
            validate(e, self.cfg, self.tok, self.eng, "test")
        case = events[0]
        with self.assertRaises(ValueError):
            validate(replace(case, roles=case.roles[::-1]), self.cfg, self.tok, self.eng, "test")
        with self.assertRaises((ArithmeticError, ValueError)):
            validate(
                replace(case, event=replace(case.event, answer="0")),
                self.cfg,
                self.tok,
                self.eng,
                "test",
            )
        with self.assertRaises(ValueError):
            check(dict(sign(self.specs[0]), split="fit"))

    def test_strict_scoring(self):
        events = list(rows(self.specs[0], controls=False))
        fixed = score(events, [(0, 1)] * 36)
        self.assertEqual(fixed["both"], 6)
        self.assertEqual(fixed["bidirectional"], 0)
        self.assertEqual(score(events, [r.labels[::-1] for r in events])["both"], 0)
        with self.assertRaises(ValueError):
            score(events, [r.labels[::-1] for r in events], equivalent=True)
        exact = score(events, [r.labels for r in events])
        self.assertEqual(exact["equivariant"], 6)
        self.assertEqual(exact["complete"], 1)
        self.assertEqual(comparison(exact, fixed, "test")["n"], 1)
        with self.assertRaises(ValueError):
            score(events * 2, [(0, 1)] * 72)
        with self.assertRaises(ValueError):
            comparison(dict(exact, width=2), fixed, "different")
        add = [r for r in rows(self.specs[0]) if r.event.program and r.event.program[0][0] == 2]
        self.assertEqual(score(add, [r.labels[::-1] for r in add], equivalent=True)["both"], 6)

    def test_charges(self):
        charges = [dict(id=389, phase=DIAG, finish_utc=1, seconds=7199)]
        self.assertEqual(limits(charges, TRAIN, 100, 1000, 1, 0)[DIAG], 7199)
        with self.assertRaises(PermissionError):
            limits(charges, DIAG, 2, 1000, 1, 0)
        with self.assertRaises(TimeoutError):
            limits(charges, FINAL, 100, 100, 1, 0)
        with self.assertRaises(PermissionError):
            limits(charges, TRAIN, 1, 100, 1, (512 << 20) + 1)

    @unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit MLX CPU checks")
    def test_real_forward_and_probe(self):
        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII
            from scripts.iii_probe.features import capture, check_cache
            from scripts.iii_probe.probe import native
            from scripts.iii_probe.fit import fit, predict, shuffle

            model = CahokiaIII(self.cfg)
            events = list(rows(self.specs[0], controls=False))[:6]
            features = capture(model, self.tok, events, audit=True)
            check_cache(model, self.tok, events[0], features)
            raw = features["native"]
            self.assertEqual(native(raw, 3).shape, (6, 2))
            keys = features["literal"]
            self.assertTrue(mx.allclose(keys, keys[0], atol=1e-5).item())
            self.assertFalse(mx.array_equal(keys, shuffle(keys, 12)).item())
            x = features["first"]
            y = mx.array([list(r.labels) for r in events])
            for k in (keys, None):
                trained, trace = fit(x, y, 3, 731, lambda: None, k, steps=16)
                self.assertLess(trace["objective"]["16"], trace["objective"]["1"])
                self.assertTrue(mx.isfinite(predict(trained, x, k)).all().item())
