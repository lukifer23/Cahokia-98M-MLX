"""Only the instrumented cover check can succeed the specific failed attempt."""

from unittest import TestCase
from scripts.retention import amendment as change, custody
from cahokia.iii.artifacts import check


class Transition(TestCase):
    def test_rejects_any_other_scientific_change(self):
        current = custody.sources()
        frozen = {k: a for k, (a, _) in change.CHANGES.items()}
        frozen["retention/curriculum.py"] = current["retention/curriculum.py"]
        registered = dict(
            source=change.ORIGINAL, scripts=frozen, protocol=custody.protocol(), manifest="a" * 64
        )
        chain = {
            "432": change.FAILURE,
            "433": change.reproducibility.FAILED,
            "434": change.reproducibility.DIAGNOSTIC,
        }
        obj = check(change.verify_transition(registered, current, chain))
        self.assertEqual(obj["manifest"], registered["manifest"])
        for k in (*frozen, *change.OPENING):
            with self.assertRaises(ValueError):
                change.verify_transition(registered, {**current, k: "0" * 64}, chain)
        with self.assertRaises(ValueError):
            change.verify_transition(registered, current, {})
        with self.assertRaises(ValueError):
            change.verify_transition(dict(registered, protocol="0" * 64), current, chain)
