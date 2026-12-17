"""Public design support and identifiable intersections of previously published counts."""

from copy import deepcopy
from unittest import TestCase

from scripts import iii_binding_coverage as audit
from scripts.retention.development import publication


class BindingCoverage(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = audit.collect()

    def test_fixed_sources(self):
        self.assertEqual(self.result, publication(audit.NAME))
        self.assertEqual(
            self.result["training"]["conditional"],
            {"sign": {"gt": 2136, "lt": 2136}, "threshold": {"eq": 712, "lt": 712}},
        )
        t = self.result["training"]["linked_time"]
        self.assertEqual((t["majority"], t["rows"], t["complete"]), (2364, 3152, 0))
        self.assertEqual(self.result["training"]["other_time_rows"], 272)

    def test_scope_and_draws(self):
        with self.assertRaises(ValueError):
            audit.panel("train")
        for split in audit.SPLITS:
            design = self.result["panels"][split]
            self.assertEqual(audit.panel(split, retry=127), design)
            self.assertEqual(design["conditional"], {"sign": {"gt": 128, "lt": 128}})
            self.assertEqual(design["revised"], {"role/2/left": 64, "role/3/right": 64})
            self.assertEqual(design["keyword"]["False"]["direct"], 1216)
            self.assertNotIn("direct", design["keyword"]["True"])
            t = design["time"]
            self.assertEqual((t["majority"], t["groups"], t["complete"]), (192, 64, 0))

    def test_identifiable_history(self):
        h = self.result["historical"]
        for split, no_cue, with_cue in (
            ("development", (153, 85), (1004, 963)),
            ("transfer", (181, 92), (998, 965)),
        ):
            for i, key in enumerate(("parent", "control")):
                cell = h[split][key]
                self.assertEqual(sum(cell["calls_without"].values()), no_cue[i])
                self.assertEqual(cell["calls_with"], with_cue[i])

    def test_decline_unidentifiable_intersection(self):
        previous = publication("iii-extension-result")
        design = self.result["panels"]["development"]
        profile = previous["diagnostics"]["standard"]
        altered = deepcopy(profile)
        altered["after"]["programs"]["edit/required"]["section"]["calls"] -= 1
        with self.assertRaises(ValueError):
            audit.history(design, previous["development"], altered)
        mixed = deepcopy(design)
        mixed["reduction"]["base"] = {"True": 1, "False": 63}
        with self.assertRaises(ValueError):
            audit.history(mixed, previous["development"], profile)
