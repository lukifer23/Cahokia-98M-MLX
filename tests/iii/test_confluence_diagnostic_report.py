"""Exercise the published diagnostic checks against every restored reference."""

from copy import deepcopy
import unittest

from scripts.confluence_analysis import diagnostic_report as diagnostic
from scripts.confluence_analysis.repair_result import aggregate
from tests.iii.test_confluence_repair_result import corrupted


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = aggregate("repair-probes")
        cls.references = [
            aggregate(k)
            for k in ("repair-result", "repair-training", "probes", "retention")
        ]

    def test_reproduction(self):
        diagnostic.verify(self.data, *self.references)
        self.assertNotIn("observations", self.data["routing"])
        self.assertNotIn("observations", self.data["arm"]["roles"])
        self.assertEqual(
            {v["event"] for v in self.data["corrected_derivatives"]},
            {2096, 2097, 2098, 2348, 2350, 2351},
        )
        self.assertEqual(self.data["numerical"]["all"]["n"], 896)

    def test_published_graphs(self):
        for k, svg in diagnostic.graphs(self.data).items():
            output = diagnostic.report.FIGURES / f"iii-confluence-repair-{k}.svg"
            self.assertEqual(output.read_text(), svg)
            self.assertIn("correction", svg.lower())

    def test_changed(self):
        for path, delta in (
            (("study", "material"), "a" * 64),
            (("study", "crossed"), "a" * 64),
            (("arm", "standard", "all/marker", "counts", "n"), -1),
            (("arm", "source", "review"), "a" * 64),
            (("arm", "displacement", "remaining", "parameters"), 1),
            (("arm", "arithmetic", "counts", "opposite/all", "exact"), -1),
            (("numerical", "5", "stopped"), -1),
            (("paired", "confluence", "roles", "away", "delta"), 0.25),
            (("paired", "parent", "roles", "equal", "n"), 1),
            (("depth_effects", "corrected", "away/3", "n"), 1),
            (("routing", "counts", "all/direct/original", "clean"), 1),
            (("corrected_derivatives", 0, "text_norm"), 0.125),
            (("corrected_derivatives", 0, "matched"), "f" * 64),
            (("corrected_derivatives", 3, "parts", "reply", "projection"), 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                diagnostic.verify(corrupted(self.data, path, delta), *self.references)
        changed = deepcopy(self.data)
        changed["corrected_derivatives"] = changed["arm"]["derivatives"]
        with self.assertRaises(ValueError):
            diagnostic.verify(changed, *self.references)
