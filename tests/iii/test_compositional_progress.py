"""Recount every dated status observation against the production cursor."""

from copy import deepcopy
from unittest import TestCase

from scripts import iii_compositional_progress as status
from scripts import iii_compositional_report as report
from scripts.deliberation import spec
from tests.iii.test_compositional_report import resign


class Observations(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = report.public("progress")

    def test_production_cursor_and_first_save(self):
        seen = self.series["observations"]
        q = report.public("qualification")
        self.assertEqual(seen[0]["ledger"], q["accounting"]["tail"] + 1)
        self.assertEqual(seen[0]["start"], q["data"]["through"])
        self.assertEqual(seen[0]["durable"], seen[0]["start"] + 1)
        self.assertEqual(seen[0]["blocks"], 0)
        self.assertIsNone(seen[0]["rate"])
        self.assertEqual(seen[1]["blocks"], 1)
        self.assertGreater(seen[1]["rate"], 0)
        cfg = spec.config()
        cursor = spec.START
        wanted = {r[k] for r in seen for k in ("applied", "durable")}
        for update in range(spec.BASE + 1, max(wanted) + 1):
            cursor = cursor.applied(cfg)
            if update in wanted:
                self.assertEqual(cursor, status.position(update))
                self.assertEqual(cursor.text_steps * 4096, status.targets(update))

    def test_uncovered_or_duplicated_observation(self):
        for field in ("durable", "natural", "saved_natural", "blocks", "deadline"):
            r = deepcopy(self.series["observations"][1])
            r[field] += 1
            with self.assertRaises(ValueError):
                status.verify(resign(r))
        v = deepcopy(self.series)
        v["observations"].append(v["observations"][-1])
        with self.assertRaises(ValueError):
            status.verify_series(resign(v))

    def test_first_rotation_and_blocks(self):
        rows = self.series["observations"]
        page = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for i, row in enumerate(rows[1:4], 1):
            self.assertEqual(i, row["blocks"])
            end = spec.BASE + 400 * i
            self.assertIn(f"| {end - 399:,}–{end:,} | {i} | {row['rate']:,.2f} |", page)
        r = rows[3]
        self.assertGreater(r["durable"], rows[2]["durable"])
        self.assertEqual(r["applied"] - r["durable"], 49)
        self.assertEqual(r["natural"] - r["saved_natural"], 44 * 4096)
        for n in (
            r["applied"],
            r["durable"],
            r["natural"],
            r["saved_natural"],
            r["memory"]["peak"],
        ):
            self.assertIn(f"{n:,}", page)

    def test_published_first_block(self):
        z = self.series["observations"][1]
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for key in ("reference", "rate"):
            self.assertIn(f"{z[key]:,.2f}", doc)
        for key in ("durable", "applied", "saved_natural", "natural"):
            self.assertIn(f"{z[key]:,}", doc)
        v = deepcopy(z)
        v["rate"] = None
        with self.assertRaises(ValueError):
            status.verify(resign(v))
