"""Rebuild and challenge the public results of the three matched inspections."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from cahokia.iii.artifacts import sign, check
from cahokia.iii.artifacts import read_json
from scripts.confluence_analysis import probe_figure, report, supplement, transfer


class Measurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = read_json(report.FIGURES / "iii-confluence-probes.json")
        cls.base = read_json(report.FIGURES / "iii-confluence-matched.json")

    def test_rebuild(self):
        supplement.verify(self.results, self.base)
        self.assertEqual(
            probe_figure.chart(self.results),
            (report.FIGURES / "iii-confluence-probes.svg").read_text(),
        )

        def visit(value):
            if isinstance(value, dict):
                self.assertFalse(
                    set(value)
                    & {
                        "observations",
                        "prompt",
                        "tape",
                        "answer",
                        "tokens",
                        "trace",
                        "program",
                    }
                )
                for v in value.values():
                    visit(v)
            elif isinstance(value, list):
                for v in value:
                    visit(v)

        visit(self.results)
        for arm in self.results["arms"].values():
            self.assertNotIn("hits", arm["depth"]["ordinary/2"])
            self.assertNotIn("tape", arm["standard"]["all/marker"]["counts"])

    def test_rejections(self):
        for chain in (
            ("arms", "confluence", "arithmetic", "counts", "verified/width/5", "exact"),
            ("arms", "control", "standard", "all/autonomous", "counts", "supported"),
            ("arms", "control", "source", "update"),
            ("arms", "parent", "depth", "ordinary/1", "groups"),
            ("arms", "parent", "roles", "equal", "joint"),
            ("arms", "control", "derivatives", 1, "loss"),
            ("control_focus", "names3", "counts", "pairs"),
            ("paired", "control", "roles", "deducted", "n"),
            ("arms", "confluence", "displacement", "blend", "parameters"),
        ):
            data = deepcopy(self.results)
            part = data
            for k in chain[:-1]:
                part = part[k]
            part[chain[-1]] += 9999
            with self.subTest(field=chain), self.assertRaises(ValueError):
                supplement.verify(data, self.base)


class PersistedRequests(unittest.TestCase):
    def test_mixed_tuple_and_saved_request(self):
        plan = sign(dict(budget=dict(tail=8)))
        item = dict(order=(0, 1, 2), roles=(2, 0), group="test")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            result = transfer.preserve(path, plan, dict(rows=[item]))
            row = result["rows"][0]
            self.assertEqual(row, dict(order=[0, 1, 2], roles=[2, 0], group="test"))
            recorded = check(
                read_json(path / "measured" / "9.json"), result["measured"]
            )
            self.assertEqual(recorded["decision"], plan["identity"])
            self.assertEqual(recorded["ledger"], 9)
            self.assertEqual(recorded["data"]["rows"], [row])
            with self.assertRaises(FileExistsError):
                transfer.preserve(path, plan, dict(rows=[]))

    def test_reordered_roles_still_fail(self):
        request = dict(group="test", order=[0, 1, 2], roles=[1, 2])
        key = next(iter(supplement.SIZES))
        data = dict(
            roles=dict(
                summary={key: dict(group_order="test", groups=32)},
                observations={key: [request]},
            )
        )
        for field in ("group", "order", "roles"):
            changed = deepcopy(data)
            changed["roles"]["observations"][key][0][field] = request[field][::-1]
            with self.assertRaisesRegex(ValueError, "changed role request"):
                supplement.paired(data, changed)
