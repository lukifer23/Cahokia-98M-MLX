"""Keep a historical observation distinct from the closed training record."""

from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_binding_status as snapshot


class BindingStatus(TestCase):
    def test_applied_and_durable(self):
        x = snapshot.verify(snapshot.publication(snapshot.NAME))
        self.assertEqual((x["durable"], x["applied"], x["block_end"]), (44868, 45488, 45447))
        self.assertEqual(x["natural"] - 152215552, 4234 * 4096)
        self.assertEqual(x["applied"] - 40783 - 4234, 471)
        self.assertGreater(x["clock"]["elapsed_left"], x["clock"]["left"])

    def test_reject_relabelled_observation(self):
        x = snapshot.publication(snapshot.NAME)
        del x["identity"]
        for key, value in (
            ("durable", 45488),
            ("checkpoint", snapshot.pause.CHECKPOINT),
            ("applied", 52783),
            ("block_end", 45488),
            ("rate", 3330.0),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                snapshot.verify(sign(dict(x, **{key: value})))
