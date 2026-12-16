"""Validate actual signed stage counts and re-signed inconsistent derivations."""

from copy import deepcopy
import unittest

from cahokia.iii.artifacts import sign
from scripts.confluence_analysis import (
    elementary_progress as progress,
    elementary_figure as render,
    report,
)
from scripts.confluence_analysis.repair_result import aggregate
from tests.iii.test_confluence_repair_result import corrupted


class Applied(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = aggregate("elementary-progress")
        cls.anchor = aggregate("promotion")

    def test_checked_prefix(self):
        x = self.data
        progress.verify(x, self.anchor)
        self.assertEqual(
            x["publications"][0]["parent"],
            self.anchor["acceptance"]["source"]["checkpoint"],
        )
        self.assertEqual(x["publications"][0]["update"], 28248)
        self.assertTrue(x["blocks"])
        self.assertTrue(x["checks"])
        self.assertEqual(x["update"], x["publications"][-1]["update"])
        self.assertEqual(
            x["counts"]["natural"] + 106000384, x["cursor"]["text_steps"] * 4096
        )
        self.assertEqual(x["counts"]["rows"], 16 * (x["cursor"]["event_steps"] - 2352))

    def test_figures(self):
        doc = report.FIGURES.parent / "iii" / "ELEMENTARY_RESULTS.md"
        self.assertEqual(doc.read_text(), render.markdown(self.data, self.anchor))
        for name, svg in (
            ("health", render.health(self.data, self.anchor)),
            ("blocks", render.graph(self.data)),
        ):
            path = report.FIGURES / f"iii-confluence-elementary-{name}.svg"
            self.assertEqual(svg, path.read_text())
            self.assertIn(
                (
                    f'{self.data["update"]:,}'
                    if name == "blocks"
                    else f'{self.data["checks"][-1]["sample"]["update"]:,}'
                ),
                svg,
            )

    def test_request_transitions(self):
        first, second = self.data["checks"][:2]
        before = first["sample"]["counts"]
        after = second["sample"]["counts"]
        matrix = second["from_previous"]
        progress.verify_transitions(matrix, before, after)
        self.assertEqual(
            (first["sample"]["update"], second["sample"]["update"]), (28479, 30065)
        )
        self.assertEqual(matrix["false/clean"], 2)
        self.assertEqual(matrix["false/miss"], 4)
        self.assertEqual(render.changes(matrix, "joint"), "2 / 3")
        for key in ("false/clean", "joint/joint", "clean/unsupported"):
            modified = matrix.copy()
            modified[key] = modified.get(key, 0) + 1
            with self.assertRaises(ValueError):
                progress.verify_transitions(modified, before, after)

    def test_damaged_prefix(self):
        x = deepcopy(self.data)
        x["blocks"][0]["chain"] = "f" * 64
        with self.assertRaises(ValueError):
            progress.verify(x, self.anchor)
        for path, delta in (
            (("run",), "0" * 64),
            (("promotion",), "a" * 64),
            (("schedule",), "a" * 64),
            (("cursor", "event_steps"), -1),
            (("counts", "natural"), 4096),
            (("counts", "rows"), 16),
            (("publications", 0, "parent"), "0" * 64),
            (("publications", -1, "chain"), "0" * 64),
            (("owners", 0, "initial"), "e" * 64),
            (("owners", 0, "cap"), 18000),
            (("tail",), 1),
            (("blocks", 0, "end"), 1),
            (("blocks", 0, "rate"), 1),
            (("blocks", 0, "gradients", "text", "share", "embedding"), 0.1),
            (("blocks", 0, "gradients", "event", "post"), 1),
            (("blocks", 0, "event_terms", "routing"), 0.001),
            (("blocks", 0, "writer_batches"), -41),
            (("blocks", 0, "control"), 1),
            (("blocks", 0, "clipped", "text"), 361),
            (("blocks", 0, "slow"), not self.data["blocks"][0]["slow"]),
            (("blocks", 0, "counts", "natural"), -4096),
            (("checks", 0, "sample", "update"), -16000),
            (("checks", 0, "sample", "counts", "false"), 1),
            (("checks", 0, "families", "time", "false"), 1),
            (("checks", 0, "sample", "language", "python", "groups"), 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                d = corrupted(self.data, path, delta)
                del d["identity"]
                progress.verify(sign(d), self.anchor)
