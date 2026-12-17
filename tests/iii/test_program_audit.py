"""Supplemental findings under the real bounded WASM executor, independent of model inference."""

from unittest import TestCase

from cahokia.compute import MAX_I32, MIN_I32
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.execution import support
from scripts.iii_program_audit import audit, changes
from scripts import iii_reduction_audit as benchmark
from scripts.retention.development import publication


class ProgramAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = DecimalEngine()

    def result(self, tape, xs):
        r = self.engine.run(tape, xs)
        return r.status, r.value

    def test_reproduced_counts(self):
        x = publication(benchmark.NAME)
        self.assertEqual(x["wasm"], benchmark.DIGEST)
        for split, count in (("development", 384), ("transfer", 381)):
            sums = x["panels"][split]["counts"]
            for key, total in sums["all"].items():
                self.assertEqual(sums["minimum"][key] + sums["maximum"][key], total)
            a = sums["all"]
            self.assertEqual((a["requests"], a["reversed_proved"]), (128, 128))
            self.assertEqual((a["load_probed"], a["any_omission_probed"]), (35, 121))
            self.assertEqual((a["omissions_tested"], a["inequivalent"]), (count, 128 + count))
        with self.assertRaises(ValueError):
            benchmark.public(self.engine, "train")

    def test_frozen_probe_false_positives(self):
        load = ((1, 0, 32),)
        for op, initial, counterexample in (
            (6, (-10, 4, 9), (5, -7, 9)),
            (7, (10, -4, -9), (-5, 7, -9)),
        ):
            full = ((op, 0, 1), (op, 32, 2))
            omitted = ((op, 0, 2),)
            for short in (load, omitted):
                with self.subTest(op=op, n=len(short)):
                    self.assertEqual(self.result(full, initial), self.result(short, initial))
                    self.assertEqual(support(self.engine, full, short, initial), "probed")
                    self.assertNotEqual(
                        self.result(full, counterexample), self.result(short, counterexample)
                    )
                    finding = audit(self.engine, full, short, initial)
                    self.assertEqual(finding.category, "inequivalent")
                    self.assertNotEqual(
                        self.result(full, finding.witness), self.result(short, finding.witness)
                    )

    def test_all_addresses_can_win(self):
        xs = (0, -1, 0, MAX_I32, MIN_I32)
        cases = set(changes(xs))
        for slot in range(len(xs)):
            for target in (min, max):
                self.assertTrue(
                    any(row[slot] == target(row) and row.count(row[slot]) == 1 for row in cases)
                )
        self.assertIn(xs[::-1], cases)
        self.assertIn((0,) * len(xs), cases)

    def test_valid_associative_orders_and_repeated_addresses(self):
        xs = (-4, 5, -4, 0)
        for op in (6, 7):
            ref = ((op, 0, 1), (op, 32, 2), (op, 33, 3))
            self.assertEqual(audit(self.engine, ref, ref, xs).category, "reference")
            for proposed in (
                ((op, 2, 3), (op, 1, 0), (op, 32, 33)),
                ((op, 3, 1), (op, 32, 0), (op, 2, 33), (op, 34, 2)),
                ((1, 2, 32), (op, 0, 32), (op, 1, 3), (op, 34, 33)),
            ):
                self.assertEqual(audit(self.engine, ref, proposed, xs).category, "structural")
            self.assertEqual(
                audit(self.engine, ref, ((op, 0, 1), (op, 32, 3)), xs).category, "inequivalent"
            )

    def test_order_offsets_and_intermediates(self):
        # Read the same two extrema subtrees and retain ordered subtraction and offset.
        ref = ((6, 0, 1), (6, 32, 2), (7, 0, 1), (7, 34, 2), (3, 35, 33), (2, 36, 3))
        alt = ((7, 2, 1), (7, 0, 32), (6, 2, 0), (6, 34, 1), (3, 33, 35), (2, 3, 36))
        values = (2, 2, 2, -3)
        self.assertEqual(audit(self.engine, ref, alt, values).category, "structural")
        for other in (
            alt[:4] + ((3, 35, 33), alt[5]),  # reverse the subtraction
            alt[:4] + ((3, 32, 35), alt[5]),  # intermediate missing the first value
            alt[:-1],  # drop the offset
            alt[:-1] + ((2, 36, 32),),  # overwritten register is no longer zero
        ):
            self.assertEqual(audit(self.engine, ref, other, values).category, "inequivalent")

    def test_unlike_extrema_and_signed_comparison(self):
        for ref, other in (
            (((6, 0, 1), (7, 32, 2)), ((7, 1, 2), (6, 0, 32))),
            (((5, 0, 1),), ((5, 1, 0),)),
            (((4, 0, 1),), ((2, 0, 1),)),
        ):
            result = audit(self.engine, ref, other, (0, 0, 0))
            self.assertEqual(result.category, "inequivalent")
            self.assertNotEqual(
                self.result(ref, result.witness), self.result(other, result.witness)
            )

    def test_overflow_and_execution_errors(self):
        load = ((1, 0, 32),)
        unused = ((2, 0, 33), (1, 0, 32))
        self.assertEqual(self.result(unused, (MAX_I32,)), ("overflow", None))
        self.assertEqual(self.result(load, (0,)), ("ok", 0))
        self.assertEqual(self.result((), (0,)), ("invalid", None))
        self.assertEqual(audit(self.engine, load, unused, (0,)).witness, (MAX_I32,))
        self.assertEqual(audit(self.engine, unused, load, (0,)).category, "inequivalent")
        for invalid in ((), ((8, 0, 0),), ((1, 1, 32),), load * 9):
            self.assertEqual(audit(self.engine, load, invalid, (0,)).category, "inequivalent")
        self.assertRaises(ValueError, audit, self.engine, unused, load, (MAX_I32,))
        # Same mathematical sum but different signed temporary overflow.
        a = ((2, 0, 1), (2, 32, 2))
        b = ((2, 1, 2), (2, 32, 0))
        self.assertEqual(audit(self.engine, a, b, (1, 1, -1)).category, "inequivalent")

    def test_finite_evidence_is_not_a_structural_proof(self):
        x = (0,)
        load = ((1, 0, 32),)
        plus_zero = ((2, 0, 32),)
        cancel = ((3, 0, 0),)
        zero = ((1, 32, 32),)
        self.assertEqual(audit(self.engine, load, plus_zero, x).category, "counterfactual")
        self.assertEqual(audit(self.engine, cancel, zero, x).category, "unresolved")
        self.assertEqual(
            audit(self.engine, ((3, 0, 1),), ((3, 1, 0),), (0, 0)).category, "inequivalent"
        )
