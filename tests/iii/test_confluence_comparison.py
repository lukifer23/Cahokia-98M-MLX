"""Guard the public comparison against denominator and reference substitution."""

from copy import deepcopy
import unittest
from xml.etree import ElementTree

from cahokia.iii.artifacts import read_json
from scripts.confluence_analysis import report, graphs


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = read_json(report.FIGURES / "iii-confluence-matched.json")

    def test_registered_arithmetic(self):
        report.verify(self.x)
        self.assertEqual(
            self.x["training"],
            read_json(report.FIGURES / "iii-confluence-training.json"),
        )
        self.assertEqual(len(self.x["decision"]["checks"]), 13)
        self.assertEqual(self.x["challenge"]["groups"], 64)
        self.assertEqual(self.x["challenge"]["n"], 896)
        self.assertEqual(self.x["natural"]["documents"], 595182)
        for name, arm in self.x["standard"].items():
            self.assertEqual(arm["presentations"], 5689)
            self.assertEqual(arm["language"]["pooled"]["labels"], 209164)
            self.assertEqual(arm["counts"]["family"]["time"]["direct"], 256)
            self.assertEqual(arm["conditions"]["verified"]["n"], 1472)
            self.assertEqual(arm["conditions"]["marker"]["n"], 1408)
            if name != "parent":
                for s, n in (("text", 2816), ("event", 256)):
                    self.assertEqual(self.x["gradients"][name][s]["n"], n)

    def test_substitution(self):
        for path in (
            ("decision", "checks", "computation"),
            ("decision", "verified_long"),
            ("standard", "confluence", "counts", "family", "time", "false"),
            ("standard", "parent", "primary", "actions", "total"),
            ("standard", "control", "conditions", "verified", "n"),
            ("references", "parent", "checkpoint"),
            ("paired", "parent", "language", "python", "pooled_relative"),
            ("paired", "control", "rates", "required/supported_exact", "delta"),
            ("focus", "base3", "paired", "better"),
            ("focus", "names3", "counts", "pairs"),
            ("natural", "remaining"),
        ):
            with self.subTest(path=path):
                data = deepcopy(self.x)
                target = data
                for k in path[:-1]:
                    target = target[k]
                initial = target[path[-1]]
                target[path[-1]] = (
                    not initial
                    if isinstance(initial, bool)
                    else "0" * 64 if isinstance(initial, str) else initial + 1
                )
                with self.assertRaises(ValueError):
                    report.verify(data)

    def test_scope_remains_distinct(self):
        for name, arm in self.x["standard"].items():
            with self.subTest(arm=name):
                report.verify_standard(arm)
                with self.assertRaises(ValueError):
                    report.verify_denominators(arm, 5696)
                changed = deepcopy(arm)
                changed["official"]["eligible"] = not changed["official"]["eligible"]
                with self.assertRaises(ValueError):
                    report.verify_standard(changed)

    def test_graphs(self):
        for k, svg in graphs.graphs(self.x).items():
            self.assertEqual(
                svg, (report.FIGURES / f"iii-confluence-{k}.svg").read_text()
            )
            self.assertEqual(ElementTree.fromstring(svg).attrib["role"], "img")
