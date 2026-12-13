import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cahokia.campaign import BUDGET_SECONDS, compute_session, ledger_report
from cahokia.runtime.supervisor import review_window


class ReviewScheduleTest(unittest.TestCase):
    def test_resume_spends_only_time_until_next_review(self):
        self.assertEqual(review_window(757), 3600 - 757)
        self.assertEqual(review_window(757, successor=True), 24 * 3600 - 757)
        self.assertEqual(review_window(5 * 3600), 3600)
        self.assertEqual(review_window(23 * 3600, successor=True), 3600)
        self.assertEqual(review_window(24 * 3600 + 24, successor=True), 24 * 3600 - 24)
        self.assertEqual(review_window(6 * 3600, successor=True), 18 * 3600)


class AccountingTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, CAHOKIA_HOME=directory))
        self.database = Path(directory) / "campaign.sqlite3"

    def test_exception_closes_failed_session_without_interruption_penalty(self):
        with self.assertRaisesRegex(RuntimeError, "already holds"):
            with compute_session("first"):
                with compute_session("second"):
                    self.fail("nested session was admitted")
        report = ledger_report()
        self.assertIsNone(report["open_session"])
        self.assertEqual(report["phases"]["first"]["outcomes"], {"failed": 1})
        with compute_session("third") as remaining:
            self.assertEqual(remaining, BUDGET_SECONDS - report["ledger_seconds"])
        self.assertEqual(ledger_report()["phases"]["first"], report["phases"]["first"])

    def test_recovery_at_budget_exhaustion_is_durable(self):
        with compute_session("first"):
            pass
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE compute SET finish_utc=NULL, seconds=?, outcome=NULL", (BUDGET_SECONDS - 15,))
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                with compute_session("second"):
                    self.fail("exhausted budget admitted")
            report = ledger_report()
            self.assertIsNone(report["open_session"])
            self.assertEqual(report["ledger_seconds"], BUDGET_SECONDS)
            self.assertEqual(report["phases"]["first"]["outcomes"], {"interrupted": 1})
