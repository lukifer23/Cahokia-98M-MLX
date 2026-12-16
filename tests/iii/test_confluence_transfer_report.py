"""Verify paired transfer evidence, disjoint continuation cuts and exposure partitions."""

from copy import deepcopy
import unittest

from scripts.confluence_analysis import transfer_report as transfer
from scripts.confluence_analysis.repair_result import aggregate
from tests.iii.test_confluence_repair_result import corrupted


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = aggregate("transfer")
        cls.references = [
            aggregate(k) for k in ("matched", "repair-result", "repair-training")
        ]

    def test_reproduction(self):
        transfer.verify(self.data, *self.references)
        arms = self.data["arms"]
        for v in arms.values():
            self.assertNotIn("official", v["standard"])
            self.assertNotIn("rows", v["completion"])
            self.assertEqual(v["standard"]["presentations"], 5696)
            self.assertEqual(v["standard"]["conditions"]["opposite"]["n"], 64)
            self.assertEqual(v["standard"]["language"], v["depths"]["2"]["language"])
        kinds = {k.split("/")[0] for k in self.data["overlap_counts"]["control"]}
        self.assertEqual(kinds, set(arms["parent"]["completion"]))

    def test_tables_and_charts(self):
        from scripts.confluence_analysis import repair_figure, tables

        charts = repair_figure.render(self.data, transfer=True)
        charts["natural"] = repair_figure.natural(self.data)
        for name, svg in charts.items():
            dest = repair_figure.report.FIGURES / f"iii-confluence-transfer-{name}.svg"
            self.assertEqual(dest.read_text(), svg)
        self.assertEqual(tables.render(), tables.DEST.read_text())
        self.assertIn("## Free continuation", tables.DEST.read_text())

    def test_rejections(self):
        for path, delta in (
            (("revision",), ""),
            (("arms", "corrected", "seconds"), 0.05),
            (("arms", "control", "decision"), "0" * 64),
            (("study", "transfer", "gate_protocol"), True),
            (("study", "transfer", "panel"), self.references[1]["panel"]),
            (("study", "completion", "eligible"), -1),
            (("study", "overlap", "ends", 0), -1),
            (("arms", "corrected", "source", "lineage"), "a" * 64),
            (("arms", "parent", "completion", "python", "counts", "four"), -1),
            (("arms", "control", "completion", "pooled", "counts", "prefix"), 1),
            (("arms", "confluence", "depths", "1", "language", "python", "labels"), 1),
            (("arms", "control", "depths", "2", "language", "python", "nll"), 1),
            (("paired", "parent", "rates", "required/called", "delta"), 0.01),
            (("completion_effects", "control", "python", "first", "n"), 1),
            (("completion_effects", "confluence", "pooled", "controls", "delta"), 2),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                transfer.verify(corrupted(self.data, path, delta), *self.references)
        x = deepcopy(self.data)
        x["overlap_counts"]["corrected"].pop(
            next(iter(x["overlap_counts"]["corrected"]))
        )
        with self.assertRaises(ValueError):
            transfer.verify(x, *self.references)
