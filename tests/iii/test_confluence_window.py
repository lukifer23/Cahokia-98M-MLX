"""Reconcile the public endpoint without accessing the private campaign."""

from copy import deepcopy
import unittest

from scripts.confluence_analysis import window


class Window(unittest.TestCase):
    def test_cover(self):
        pause, resumed, final = window.load()
        self.assertEqual(resumed["updates"], 1903)
        self.assertEqual(resumed["counts"]["natural"], 7147520)
        self.assertEqual(final["counts"]["natural"], 11534336)
        chart = (window.FIGURES / "iii-confluence-training.svg").read_text()
        self.assertEqual(chart, window.chart(pause, resumed, final))
        with self.assertRaises(ValueError):
            window.chart(
                pause, dict(resumed, charged_rate=resumed["synchronized_rate"]), final
            )

    def test_prefix(self):
        pause, _, final = window.load()
        for k in ("saves", "seconds", "restore_seconds", "peak"):
            changed = deepcopy(final)
            changed["attempts"]["407"][k] += 1
            with self.assertRaises(ValueError):
                window.resume(pause, changed)
        with self.assertRaises(ValueError):
            window.resume(dict(pause, checkpoint=final["checkpoint"]), final)
