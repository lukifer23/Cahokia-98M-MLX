"""The public retention diagnostic links the same requests and language support."""

from copy import deepcopy
import unittest
from cahokia.iii.artifacts import read_json
from scripts.confluence_analysis import report, retention_report as rr, retention_figure


class Aggregate(unittest.TestCase):
    def setUp(self):
        self.base, self.probes, self.data = [
            read_json(report.FIGURES / f"iii-confluence-{k}.json")
            for k in ("matched", "probes", "retention")
        ]

    def test_aggregate_only(self):
        rr.verify(self.data, self.base, self.probes)

        def visit(z):
            if isinstance(z, dict):
                self.assertFalse(
                    z.keys()
                    & {
                        "observations",
                        "scenario",
                        "out",
                        "member",
                        "answer",
                        "text",
                        "output",
                        "tape",
                        "document",
                        "documents",
                        "program",
                        "trace",
                    }
                )
                for v in z.values():
                    visit(v)
            if isinstance(z, list):
                self.assertLessEqual(len(z), 2)
                for v in z:
                    visit(v)

        visit(self.data)
        self.assertEqual(
            retention_figure.graph(self.data),
            (report.FIGURES / "iii-confluence-retention.svg").read_text(),
        )

    def test_tampering(self):
        for key in (
            "numerical/6/n",
            "language/parent/language/python/labels",
            "language/control/paired/pooled/group_mean/n",
            "routing/paired/direct/directive/call/n",
            "routing/counts/binding/direct/original/clean",
            "routing/counts/all/required/utc/joint",
        ):
            broken = deepcopy(self.data)
            branch = broken["arms"]["confluence"]
            while "/" in key:
                name = max((k for k in branch if key.startswith(k + "/")), key=len)
                branch = branch[name]
                key = key[len(name) + 1 :]
            branch[key] += 1
            with self.assertRaises(ValueError):
                rr.verify(broken, self.base, self.probes)
