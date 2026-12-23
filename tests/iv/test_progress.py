"""Replay the real published qualification without an owner, corpus or device."""

import unittest

from scripts.iv_progress import check, FIGURES, read


class Progress(unittest.TestCase):
    def test_qualified_exposure(self):
        data = read(FIGURES / "iv-qualification.json")
        self.assertEqual(check(data), 512)
        self.assertTrue(data["qualified"])
        self.assertEqual(data["clocks"], [512, 512, 512, 64])
        self.assertEqual(data["labels"], 448 * 4096)
        self.assertEqual(data["totals"]["presentations"], 64 * 16)
        self.assertTrue(data["ledger"]["closed_at_boundary"])
        self.assertGreater(data["next_attempt"]["job"], data["ledger_row"])
        self.assertEqual(data["next_attempt"]["clocks"], [513, 513, 513, 64])
        self.assertEqual(data["abandoned"], 0)
        self.assertIn(32, [pos for pos, _ in data["saves"]["through_qualification"]])

    def test_reject_changed_measurements(self):
        for field, key in (
            ("totals", "halt"),
            ("text", "clipped"),
            ("ledger", "training_seconds"),
            ("events", "mean_clip"),
            ("baseline", "bytes"),
            ("qualification", "labels"),
        ):
            with self.subTest(field=field, key=key):
                data = read(FIGURES / "iv-qualification.json")
                data[field][key] += 1
                with self.assertRaises(ValueError):
                    check(data)
