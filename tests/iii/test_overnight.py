"""Public examples use the production tokenizer constructor, verifier and field masks."""

import math
import os
import unittest
from collections import Counter

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import arithmetic, operands, protected, verify_event
from cahokia.iii.config import Config, TURN
from scripts.iii_analysis import context, curriculum, natural, routing
from scripts.iii_pair.window import phase, source
from tests.iii.support import tokenizer


class Practice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config.load()
        cls.tok = tokenizer()
        cls.engine = DecimalEngine()

    def examples(self, family, i=0, **kwargs):
        return curriculum.examples(
            self.cfg, self.tok, self.engine, family, "practice", i, **kwargs
        )

    def test_balanced_and_verified(self):
        totals = Counter()
        for family in curriculum.FAMILIES:
            for i in range(48):
                d, rows, _ = self.examples(family, i)
                self.assertEqual(len(rows), 4)
                totals[family, d] += 1
                for row in rows:
                    event = row.event
                    self.assertEqual(row.y[sum(row.mask) + row.decision - 1], TURN)
                    self.assertFalse(protected(event))
                    result = verify_event(self.engine, event)
                    if event.required:
                        self.assertEqual(result.value, int(event.answer))
                        self.assertEqual(row.payload, result.features())
                        self.assertTrue(arithmetic(event))
                        self.assertTrue(row.counts["fields"])
                        if family == "order" and len(event.program) > 1:
                            self.assertEqual(event.program[1][1], 32)
                    else:
                        self.assertEqual(row.counts["fields"], 0)
                if family == "visible":
                    self.assertEqual(len({ex.event.answer for ex in rows}), 1)
                    self.assertEqual(len(curriculum.identities(ex.event for ex in rows)), 2)
                elif family == "choice":
                    self.assertEqual(sum(row.event.required for row in rows), 2)
                    self.assertEqual(len({row.decision for row in rows}), 1)
                    for a, b in zip(rows[::2], rows[1::2], strict=True):
                        self.assertEqual(operands(a.event), operands(b.event))
                        self.assertEqual(len(a.event.answer), len(b.event.answer))
                        self.assertEqual(
                            a.event.answer.startswith("-"), b.event.answer.startswith("-")
                        )
                        self.assertEqual(
                            sorted(a.event.text.split()), sorted(b.event.text.split())
                        )
                        self.assertEqual(
                            bool(routing.FIVE.search(a.event.text)),
                            bool(routing.FIVE.search(b.event.text)),
                        )
                elif family == "order":
                    self.assertEqual(
                        [r.event.answer for r in rows[:2]], [r.event.answer for r in rows[2:]]
                    )
                    self.assertNotEqual(rows[0].event.answer, rows[1].event.answer)
            self.assertEqual([totals[family, d] for d in (1, 2, 3)], [12, 24, 12])

    def test_disjoint_replenishment(self):
        _, first, _ = self.examples("order")
        hold = curriculum.identities(r.event for r in first)
        _, next_rows, retries = self.examples("order", blocked=hold)
        self.assertGreater(retries["prospective holdout"], 0)
        self.assertFalse(hold & curriculum.identities(r.event for r in next_rows))
        self.assertEqual(next_rows, self.examples("order", blocked=hold)[1])
        with self.assertRaises(ValueError):
            curriculum.examples(self.cfg, self.tok, self.engine, "visible", "protected", 0)

    def test_probe_first(self):
        r = curriculum.prepare(
            self.cfg, self.tok, self.engine, self.assert_cpu, practice=240, probe=240
        )
        self.assertEqual(r["prompts"], 5760)
        self.assertEqual(r["overlap"], 0)
        self.assertEqual(r["registered_overlap"], 0)
        self.assertEqual(r["choice"]["routing"]["five"], 960)
        self.assertEqual(r["choice"]["test"]["tokens/correct"], 480)

    def assert_cpu(self):
        self.assertEqual(phase("audit"), "iii-audit")

    def test_context(self):
        seen = Counter()
        for family, _, cases in context.panels(self.cfg, self.tok, self.engine):
            seen[family] += 1
            self.assertEqual(len(cases), 33 if family == "records" else 4)
            if family == "records":
                for name, e, mode in cases:
                    if e.program and name in ("same_value", "stale"):
                        self.assertNotIn(0, e.program[0][1:])
                    if name == "absent":
                        self.assertFalse(e.program)
                        self.assertEqual(mode, "autonomous")
        self.assertEqual(seen, dict(records=64, echo=64))
        self.assertEqual(phase("context"), "iii-pair-evaluation")
        self.assertIn("iii_analysis/context.py", source())

    def test_lexical_and_display_control(self):
        counts = routing.display_baseline(self.cfg, self.tok, self.engine)
        for c in counts.values():
            self.assertEqual(c["n"], 64)
            self.assertEqual(c["five"], 64)
            self.assertEqual(c["supported"], 64 - c["reversed_sub"])

    def test_reorder(self):
        groups = [("public", n) for n in (2, 8, 6)] + [("code", n) for n in (3, 6, 2)]
        proposal = natural.alternative(groups, self.assert_cpu, {"public": 60, "code": 40}, 12)
        self.assertEqual(proposal["first"] + proposal["remainder"], Counter(public=16, code=11))
        self.assertEqual(proposal["index_bytes"], 24)
        with self.assertRaises(ValueError):
            natural.alternative(groups, self.assert_cpu, {"public": 60, "code": 40}, 50)


@unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "opt-in MLX CPU")
class Confidence(unittest.TestCase):
    def test_position_softmax(self):
        import mlx.core as mx
        from scripts.iii_foundation.readout import probabilities

        with mx.stream(mx.cpu):
            raw = mx.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
            x = probabilities(raw, [0, 1])
            self.assertAlmostEqual(x[0], 1 / (1 + math.e + math.exp(2)))
            self.assertAlmostEqual(x[1], 1 / 3)
            self.assertEqual(x, probabilities(raw + mx.array([[-128.0], [256.0]]), [0, 1]))
            with self.assertRaises(ValueError):
                probabilities(raw, [1])
            with self.assertRaises(ArithmeticError):
                probabilities(raw * float("nan"), [1, 2])

    def test_literal_pointer(self):
        import mlx.core as mx
        from cahokia.iii.config import OPS, SLOTS, ADDRESSES, FIELDS
        from cahokia.iii.checks import cpu_check
        from cahokia.iii.objectives import field_losses
        from cahokia.iii.batch import fields_for
        from scripts.iii_analysis.pointer import initial, ends, keys, residual
        from cahokia.iii.tokenizer import prompt_ids

        text = "alpha=-100; beta=0; gamma=+77."
        tok = tokenizer()
        ids = prompt_ids(tok, text)
        self.assertEqual([tok.decode([ids[i]]) for i in ends(tok, text)], list("007"))
        with self.assertRaises(ValueError):
            ends(tok, "value=02.")
        with self.assertRaises(ValueError):
            ends(tok, "a=1.3")
        with cpu_check():
            width = Config.load().model.width
            params = initial(width, 817)
            self.assertEqual(sum(a.size for a in params.values()), 74240)
            h = mx.random.normal((1, width), key=mx.random.key(21))
            states = mx.random.normal((1, 3, width), key=mx.random.key(25))
            raw = mx.random.normal((1, SLOTS, FIELDS), key=mx.random.key(53))
            count = mx.array([2])

            def apply(p):
                return residual(p, keys(p, states), h, raw, count)

            self.assertTrue(mx.array_equal(raw, apply(params)).item())
            labels = mx.array([fields_for(((3, 1, 0), (4, 32, 35)))])

            def objective(p):
                return sum(v[0] for v in field_losses(apply(p), labels, count))

            g = mx.grad(objective)(params)
            self.assertEqual(mx.linalg.norm(g["keys"]).item(), 0)
            for k in ("roles", "slots"):
                self.assertGreater(mx.linalg.norm(g[k]).item(), 0)
            # A nonzero query exercises the structure, without an optimizer or fitted weights.
            variant = dict(params, roles=mx.ones_like(params["roles"]))
            delta = apply(variant) - raw
            self.assertEqual(mx.linalg.norm(delta[:, :, :OPS]).item(), 0)
            offset = delta[:, :, OPS:].reshape(1, SLOTS, 2, ADDRESSES)
            self.assertEqual(mx.linalg.norm(offset[:, :, :, 2:]).item(), 0)
            self.assertGreater(mx.linalg.norm(offset[:, :, :, :2]).item(), 0)
            self.assertGreater(mx.linalg.norm(mx.grad(objective)(variant)["keys"]).item(), 0)
