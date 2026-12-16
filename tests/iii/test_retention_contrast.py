"""Post hoc measurements must preserve questions, execution and original admission checks."""

from dataclasses import replace
from unittest import TestCase

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import check
from cahokia.iii.batch import arithmetic, operands, verify_event
from cahokia.iii.config import MINUS, DIGITS, SIGN, END, TURN
from cahokia.iii.events import scenario
from scripts.confluence_next.recipe import config
from scripts.retention import amendment as change, book, contrast, custody


class Explanation(TestCase):
    def test_original_receipt_and_exact_extension(self):
        frozen = {k: a for k, (a, _) in change.CHANGES.items()}
        inputs = dict(
            source=change.ORIGINAL, protocol=custody.protocol(), scripts=frozen, manifest="a" * 64
        )
        chain = {
            "432": change.FAILURE,
            "433": change.reproducibility.FAILED,
            "434": change.reproducibility.DIAGNOSTIC,
        }
        old = {k: b for k, (_, b) in change.CHANGES.items()} | change.OPENING
        v1 = check(change.verify_transition(inputs, old, chain))
        self.assertEqual(v1["version"], "first-cover-evidence-v3")
        new = custody.sources()
        v2 = check(change.verify_transition(inputs, new, chain))
        self.assertEqual(v2["first_cover"], v1["changes"])
        self.assertEqual(v2["version"], contrast.VERSION)
        self.assertNotEqual(v1["identity"], v2["identity"])
        for k in (*change.FOLLOWUP, "retention/contrast.py"):
            with self.assertRaises(ValueError):
                change.verify_transition(inputs, new | {k: old.get(k)}, chain)
        with self.assertRaises(ValueError):
            change.verify_transition(
                inputs, old | {"retention/contrast.py": change.OBSERVER}, chain
            )
        for job in ("contrast-control", "contrast-candidate"):
            self.assertNotIn(job, book.TRAIN)
            with self.assertRaises(PermissionError):
                book.require(job, {"probe-candidate": 438, "transfer-candidate": 439})

    def test_preserve_native_record_semantics(self):
        engine = DecimalEngine()
        cfg = config()
        changed = set()
        for i in range(64):
            for e in scenario(cfg.seed, "development", "records", i):
                y = contrast.reversed_display(e)
                self.assertEqual(e, contrast.reversed_display(y))
                self.assertEqual(operands(e)[2], operands(y)[2])
                self.assertEqual(arithmetic(y), arithmetic(e))
                self.assertEqual(verify_event(engine, e), verify_event(engine, y))
                self.assertEqual(e.text.partition(". ")[2], y.text.partition(". ")[2])
                changed.add(y.text)
        self.assertEqual(len(changed), 256)
        with self.assertRaises(ValueError):
            contrast.reversed_display(replace(e, family="time"))

    def test_first_wrong_token_with_and_without_correct_role(self):
        a, b, c = DIGITS[1:4]
        wanted = [MINUS, a, b, TURN]
        roles = [SIGN, 1, 0, END]
        self.assertEqual(contrast.mismatch(wanted, wanted, roles), None)
        self.assertEqual(
            contrast.mismatch(wanted, [MINUS, a, c, TURN], roles), ("digit_2", "digit", "right")
        )
        self.assertEqual(
            contrast.mismatch(wanted, [MINUS, a, TURN], [SIGN, 0, END]),
            ("digit_2", "turn", "wrong"),
        )
        self.assertEqual(
            contrast.mismatch(wanted, [a, b, TURN], [1, 0, END]), ("minus", "digit", "wrong")
        )
        self.assertEqual(
            contrast.mismatch([a, TURN], [a, b, TURN], [0, 0, END]), ("turn", "digit", "wrong")
        )
        with self.assertRaises(ArithmeticError):
            contrast.mismatch(wanted, [MINUS, a, c, TURN], roles[:2])
