"""Exercise the accepted v2 stream through a real tokenizer and bounded runtime."""

from collections import Counter
from dataclasses import replace
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import arithmetic, operands, verify_event
from cahokia.iii.config import fingerprint
from scripts.confluence import spec
from scripts.confluence_next import visible as v
from scripts.iii_probe.data import edge
from tests.iii.support import tokenizer


class SignedCurriculum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = spec.config()
        cls.tok = tokenizer()
        cls.engine = DecimalEngine()

    def sample(self, i, op, blocked=frozenset(), reserved=frozenset()):
        return v.accepted(
            self.cfg, self.tok, self.engine, i, op, blocked, reserved, self.retries
        )

    def setUp(self):
        self.retries = Counter()

    def test_after_rejections(self):
        coverage = v.Coverage()
        for i in range(v.FIRST, v.FIRST + 256):
            d, rank = v.ordinal(self.cfg, i)
            for op in (2, 3):
                ex = self.sample(i, op)
                e = ex.event
                self.assertEqual(e.program[0][0], op)
                self.assertEqual(verify_event(self.engine, e).value, int(e.answer))
                self.assertEqual(ex.counts["places"], len(e.answer) + 1)
                coverage.add(e, d)
        self.assertGreater(sum(self.retries.values()), 0)
        counts = coverage.verify()
        self.assertEqual(
            counts["operations"],
            {
                f"{op}/{s}": n
                for op in (2, 3)
                for s, n in (("pos", 120), ("neg", 120), ("zero", 16))
            },
        )
        with self.assertRaises(ValueError):
            coverage.add(e, d)
            coverage.verify()

    def test_edge_and_prompt_exclusion(self):
        for i in (2096, 2152, 2222, 2351):
            for op in (2, 3):
                original = self.sample(i, op).event
                pair = edge(*operands(original))
                banned = {fingerprint(original.text)}
                retry = self.sample(i, op, {pair}, banned).event
                self.assertNotEqual(pair, edge(*operands(retry)))
                self.assertNotEqual(original.text, retry.text)
                self.assertEqual(retry, self.sample(i, op, {pair}, banned).event)
                self.assertEqual(retry, self.sample(i, op, {pair}).event)
                self.assertEqual(retry, self.sample(i, op, reserved=banned).event)
                self.assertEqual(
                    (original.program, original.clock, original.member),
                    (retry.program, retry.clock, retry.member),
                )
                a, b = (int(e.answer) for e in (original, retry))
                self.assertEqual((v.sign(a), v.width(a)), (v.sign(b), v.width(b)))
                with self.assertRaises(ArithmeticError):
                    arithmetic(replace(retry, answer=str(b + 1)))
        with self.assertRaises(ValueError):
            self.sample(2095, 2)
        with self.assertRaises(ValueError):
            self.sample(2096, 4)

    def test_layout_and_arithmetic(self):
        seen = set()
        for i in range(2096, 2112):
            for op in (2, 3):
                e = self.sample(i, op).event
                (instruction,) = e.program
                a, b = operands(e)
                inverse = "subtract" in e.text.lower() or "add it to" in e.text.lower()
                self.assertEqual(instruction, (op, 1, 0) if inverse else (op, 0, 1))
                expected = a + b if op == 2 else b - a if inverse else a - b
                self.assertEqual(int(e.answer), expected)
                seen.add(instruction)
        self.assertEqual(len(seen), 4)
