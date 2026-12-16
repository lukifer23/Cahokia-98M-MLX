"""Public block integrity plus a journal with a damaged admission binding."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cahokia.iii.artifacts import read_json
from cahokia.iii.manager import Journal
from scripts.confluence_analysis import report, trajectory as tr


class Aligned(unittest.TestCase):
    def setUp(self):
        self.data = read_json(report.FIGURES / "iii-confluence-repair-blocks.json")
        self.material = read_json(
            report.FIGURES / "iii-confluence-repair-material.json"
        )

    def test_support(self):
        tr.verify(self.data, self.material)
        first = self.data["blocks"][0]
        self.assertEqual(first["start"], 25176)
        self.assertEqual(first["arms"]["repair"]["clipped"], dict(text=249, event=32))
        self.assertEqual(first["arms"]["repair"]["event_nonzero"]["selector"], 31)
        self.assertAlmostEqual(first["arms"]["repair"]["natural_nll"], 3.632760951)
        self.assertEqual(
            set(self.data), {"version", "material", "control_rate", "lineage", "blocks"}
        )

    def test_figure(self):
        from scripts.confluence_analysis.trajectory_figure import graph

        svg = graph(self.data)
        self.assertEqual(
            svg, (report.FIGURES / "iii-confluence-repair-blocks.svg").read_text()
        )
        self.assertIn(f'{self.data["blocks"][-1]["end"]:,}', svg)

    def test_journal(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            a = "1" * 64
            prior = "3" * 64
            plans = {
                i: dict(
                    start=25174 + i,
                    updates=1,
                    budget=dict(tail=i - 1),
                    identity=str(i) * 64,
                )
                for i in (1, 2)
            }
            chain = prior
            for i in plans:
                journal = Journal(root, i, chain, plans[i]["identity"])
                try:
                    journal.append(dict(update=25175 + i))
                    chain = journal.sync()
                finally:
                    journal.close()
            paths = sorted((root / "steps").glob("*.jsonl"))
            self.assertEqual(
                tr.combined(paths, plans.__getitem__, prior, 2)[-1]["identity"], chain
            )
            with self.assertRaisesRegex(ValueError, "broken"):
                tr.combined(paths, plans.__getitem__, a, 2)
            plans[2]["identity"] = a
            with self.assertRaisesRegex(ValueError, "broken"):
                tr.combined(paths, plans.__getitem__, prior, 2)

    def test_modified(self):
        for keys, value in (
            (("lineage",), "0" * 64),
            (("blocks", 0, "end"), 25560),
            (("blocks", 0, "natural"), ""),
            (("blocks", 0, "arms", "control", "rate"), 3330),
            (("blocks", 0, "arms", "repair", "slow"), True),
            (("blocks", 0, "arms", "confluence", "diagnostic"), True),
            (("blocks", 0, "arms", "repair", "gradient", "event", "n"), 33),
            (
                ("blocks", 0, "arms", "repair", "gradient", "text", "median"),
                float("nan"),
            ),
            (("blocks", 0, "arms", "control", "clipped", "text"), 353),
            (("blocks", 0, "arms", "repair", "labels", "routing"), 431),
            (("blocks", 0, "arms", "repair", "labels", "calls"), 163),
            (("blocks", 0, "arms", "repair", "event_nonzero", "writer"), 33),
            (
                ("blocks", 0, "arms", "repair", "chain"),
                self.data["blocks"][0]["arms"]["control"]["chain"],
            ),
        ):
            data = deepcopy(self.data)
            row = data
            for k in keys[:-1]:
                row = row[k]
            row[keys[-1]] = value
            with self.subTest(path=keys), self.assertRaises(ValueError):
                tr.verify(data, self.material)
        with self.assertRaises(ValueError):
            tr.verify(dict(self.data, blocks=[]), self.material)

    def test_incomplete(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "1.jsonl"
            p.write_text('{"incomplete"')
            ticket = dict(start=25175, budget=dict(tail=0))
            with self.assertRaisesRegex(ValueError, "incomplete block"):
                tr.combined([p], lambda _: ticket, "0" * 64, 1, incomplete=True)
            ticket["start"] += 1
            with self.assertRaisesRegex(ValueError, "unaligned attempt"):
                tr.combined([p], lambda _: ticket, "0" * 64, 1, incomplete=True)
