"""Public evidence checks. Every counterexample begins from an actual verified aggregate."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import sign
from scripts import iii_compositional_report as report
from scripts.compositional import policy, release


def resign(v):
    return sign({k: data for k, data in v.items() if k != "identity"})


class Material(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = report.public("material")

    def test_matched_and_replenished(self):
        v = self.record
        t = v["accounting"]
        s = v["data"]
        self.assertEqual(t["attempts"][0]["evidence"], release.FAILURE)
        self.assertEqual(t["attempts"][0]["outcome"], "failed")
        self.assertEqual(t["attempts"][1]["prior"], release.FAILED_PREFIX)
        self.assertEqual(v["origin"], policy.ORIGIN)
        self.assertEqual(s["compare_text"], dict(extension=s["natural"], deliberation=s["natural"]))
        self.assertEqual(s["independent"]["autonomous"], 4672)
        self.assertEqual(s["new"]["ordered"], 256)
        self.assertGreater(s["counts"]["replaced/records/reserved"], 0)
        self.assertEqual(s["audit"]["tables"]["focused/keyword"]["accuracy"], 0.5)
        self.assertEqual(s["audit"]["coverage"]["word_rule"]["total"], 38108)

    def test_reject_relabelled_exposure(self):
        for key in ("bounded/1", "fields", "rows", "routing"):
            v = deepcopy(self.record)
            v["data"]["counts"][key] += 1
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "material")
        for key in ("order", "natural", "research", "fresh"):
            v = deepcopy(self.record)
            v["data"][key] = v["origin"]
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "material")

    def test_charge_and_coverage_must_survive(self):
        v = deepcopy(self.record)
        t = v["accounting"]
        t["charged"] -= t["attempts"][0]["seconds"]
        t["remaining"] += t["attempts"][0]["seconds"]
        with self.assertRaises(ValueError):
            report.validate_report(resign(v), "material")
        for name in (
            "focused/give_only",
            "routing/keyword",
            "integrated/downstream",
            "reduction/quarter",
        ):
            v = deepcopy(self.record)
            cell = next(iter(v["data"]["audit"]["tables"][name]["counts"].values()))
            cell[next(iter(cell))] += 1
            with self.assertRaises(ValueError):
                report.validate_report(resign(v), "material")
