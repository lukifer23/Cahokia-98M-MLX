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

    def test_stops_bind_the_same_suffix(self):
        first, second = self.series["stops"][:2]
        self.assertEqual(first["id"], 471)
        self.assertEqual(second["id"], 472)
        self.assertEqual(first["applied"], 52688)
        self.assertEqual(first["durable"], 52307)
        self.assertEqual(first["pending"], 381)
        self.assertEqual(first["restored"], report.public("qualification")["data"]["checkpoint"])
        self.assertEqual(first["checkpoint"], second["restored"])
        self.assertEqual(first["continuity"], second["continuity"])
        self.assertEqual(first["tail_digest"], second["tail_digest"])
        self.assertEqual(second["serialized"], [])
        self.assertEqual(status.targets(first["applied"]), 196100096)
        a, b = [status.position(first[k]) for k in ("applied", "durable")]
        self.assertEqual(a.text_steps - b.text_steps, 343)
        self.assertEqual(a.event_steps - b.event_steps, 38)
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for row in (first, second):
            self.assertEqual(row["error"], "LimitExceeded")
            self.assertTrue(row["ac"])
            self.assertEqual(row["thermal"], 0)
            self.assertGreaterEqual(row["minimum_free_percent"], 15)
            self.assertGreater(min(row["last_two_swap_mib"]) - row["first_swap_mib"], 1024)
            self.assertIn(
                f"| {row['id']} | {row['seconds']:,.3f} | {row['applied']:,} | "
                f"{row['durable']:,} | {row['first_swap_mib']:,.2f} | "
                f"{row['max_swap_mib']:,.2f} | {row['samples']} |",
                doc,
            )

    def test_reject_changed_head_and_duplicated_recovery_ticket(self):
        for key in ("checkpoint", "continuity", "restored", "tail_digest", "decision"):
            record = deepcopy(self.series)
            a, b = record["stops"][:2]
            b[key] = a["decision"] if key == "decision" else a["evidence"]
            with self.assertRaises(ValueError):
                status.verify_series(resign(record))
        for key in ("applied", "pending", "start", "max_swap_mib"):
            record = deepcopy(self.series)
            record["stops"][1][key] += 1
            with self.assertRaises(ValueError):
                status.verify_series(resign(record))
