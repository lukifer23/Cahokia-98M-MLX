"""Symbolic and executable tests. These tapes are known references, never model scores."""

import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iv.scoring import register_use, depend, equal_action, direction
from scripts.iii_program_audit import audit


class SemanticChecks(unittest.TestCase):
    def test_distinct_equal_inputs_and_order(self):
        engine = DecimalEngine()
        values = (7, 7, 11)
        a = ((3, 0, 1),)
        b = ((3, 1, 0),)
        self.assertTrue(direction(a[0], b[0]))
        self.assertFalse(equal_action(a[0], b[0]))
        self.assertEqual(engine.run(a, values).value, engine.run(b, values).value)
        result = audit(engine, a, b, values)
        self.assertEqual(result.category, "inequivalent")
        self.assertNotEqual(result.witness, values)
        self.assertFalse(equal_action((5, 0, 1), (5, 1, 0)))
        for op in (2, 4, 6, 7):
            self.assertTrue(equal_action((op, 0, 1), (op, 1, 0)))
            self.assertEqual(
                audit(engine, ((op, 0, 1),), ((op, 1, 0),), values).category, "structural"
            )

    def test_overwritten_constants_and_full_dependence(self):
        engine = DecimalEngine()
        values = (2, 3, 4, 5, 6, 7, 8, 9, 10)
        steps = [(2, 0, 1)]
        for i in range(1, 8):
            steps.append((2, 31 + i, i + 1))
        steps = tuple(steps)
        self.assertEqual(engine.run(steps, values).value, sum(values))
        self.assertEqual(register_use(steps), {(j, j - 1) for j in range(1, 8)})
        self.assertEqual(depend(steps, len(values)), set(range(9)))
        # 36 is initially the constant ten. It no longer holds ten after the fifth write.
        self.assertFalse(register_use(((4, 0, 36),)))
        replaced = steps[:-1] + ((2, 38, 36),)
        self.assertIn((7, 4), register_use(replaced))
        self.assertNotIn(8, depend(replaced, len(values)))
        self.assertEqual(audit(engine, steps, replaced, values).category, "inequivalent")
        with self.assertRaises(ValueError):
            audit(engine, steps + ((1, 39, 32),), steps, values)

    def test_overflow_in_dead_write(self):
        engine = DecimalEngine()
        load = ((1, 0, 32),)
        unsafe = ((4, 1, 1), (1, 0, 32))
        self.assertEqual(audit(engine, load, unsafe, (5, 3)).category, "inequivalent")
        self.assertEqual(engine.run(unsafe, (5, 2147483647)).status, "overflow")
