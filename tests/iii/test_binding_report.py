"""Recheck the public halt using the measured row 451 evidence only."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_binding_report as report


class BindingPause(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report.development.publication(report.NAME)

    def test_exposure_and_pause(self):
        data = report.verify(self.data)
        self.assertEqual(data["update"] - report.START, 21)
        self.assertEqual(report.release.COVER - data["update"], 43)
        self.assertEqual(report.END - data["update"], 35565)
        self.assertEqual(data["cursor"]["text_steps"] * 4096, 152293376)
        self.assertEqual(data["exposure"]["rows"], data["streams"]["event"]["n"] * 16)
        self.assertEqual(data["material"]["counts"]["rows"], 3559 * 16)
        self.assertAlmostEqual(sum(t["charged"] for t in data["attempts"]), 124.167745208)
        self.assertFalse(data["complete"])

    def test_reject_rewritten_history(self):
        for path, change in [
            (("parent",), self.data["control"]),
            (("material", "natural"), self.data["material"]["events"]),
            (("publications", 1, "parent"), self.data["origin"]),
            (("next", "schedule", 1), 11301),
            (("common", 0, "exact", "loss"), False),
            (("attempts", 1, "charged"), 0),
            (("complete",), True),
        ]:
            with self.subTest(path=path):
                obj = deepcopy(self.data)
                field = obj
                for name in path[:-1]:
                    field = field[name]
                field[path[-1]] = change
                del obj["identity"]
                with self.assertRaises(ValueError):
                    report.verify(sign(obj))
