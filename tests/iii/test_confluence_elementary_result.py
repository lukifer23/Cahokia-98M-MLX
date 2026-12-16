"""Recompute the elementary and retention decisions from the real published endpoint."""

from copy import deepcopy
import unittest

from cahokia.iii.artifacts import sign
from cahokia.iii.protocol import minimums
from scripts.confluence_analysis import elementary_result as final
from scripts.confluence_analysis.repair_result import aggregate
from tests.iii.test_confluence_repair_result import corrupted


class ElementaryResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = aggregate("elementary-result")
        cls.cert = aggregate("promotion")
        cls.steps = aggregate("elementary-progress")

    def test_stated_outcome(self):
        x = self.x
        final.verify(x, self.cert, self.steps)
        self.assertFalse(x["in_band"])
        self.assertEqual(x["longitudinal"]["minimum"], minimums(1))
        self.assertEqual(x["decision"]["official"]["minimum"], minimums(0))
        self.assertEqual(
            set(x["paired"]), {"parent", "control", "confluence", "corrected"}
        )
        self.assertEqual(x["training"]["checkpoint"], x["receipt"]["initial"])
        self.assertEqual(
            x["training"]["total"] + x["training"]["natural"]["remaining"], 944656384
        )
        self.assertLess(x["training"]["total"] * 10, 3 * 944656384)
        self.assertEqual(len(x["longitudinal"]["criteria"]), 14)
        self.assertEqual(len(x["decision"]["checks"]), 13)

    def test_record_loss(self):
        data = self.x["records"]
        self.assertEqual(data["sum_multiply"]["after"], 61)
        self.assertEqual(data["difference_updated"]["after"], 4)
        self.assertEqual(data["both"]["paired"]["losses"], 25)
        self.assertEqual(data["latest_both"]["after"], 48)
        self.assertEqual(data["difference_joint"]["paired"]["gains"], 1)
        self.assertEqual(data["difference_joint"]["paired"]["losses"], 37)

    def test_public_review(self):
        from scripts.confluence_analysis import elementary_review

        files = elementary_review.render(self.x)
        self.assertEqual(len(files), 3)
        for path, content in files.items():
            self.assertEqual(content, path.read_text())
            self.assertIn(f'{self.x["training"]["update"]:,}', content)

    def test_rejects_changed_results(self):
        x = deepcopy(self.x)
        x["standard"]["identity"] = "0" * 64
        with self.assertRaises(ValueError):
            final.verify(x, self.cert, self.steps)
        for path, delta in (
            (("version",), ""),
            (("in_band",), True),
            (("longitudinal", "passed"), not x["longitudinal"]["passed"]),
            (
                ("longitudinal", "criteria", "actions"),
                not x["longitudinal"]["criteria"]["actions"],
            ),
            (
                ("decision", "checks", "false_calls"),
                not x["decision"]["checks"]["false_calls"],
            ),
            (("training", "applied"), "f" * 64),
            (("training", "previous"), "a" * 64),
            (("training", "total"), 4096),
            (("training", "next", "schedule", 1), -1),
            (("training", "natural", "windows", "remaining", "python", "targets"), -1),
            (("training", "material", "depths", "text/2"), 1),
            (
                (
                    "training",
                    "material",
                    "signs",
                    next(iter(x["training"]["material"]["signs"])),
                ),
                1,
            ),
            (("training", "attempts", 0, "seconds"), 1),
            (("training", "attempts", 0, "storage", "temporary"), -1),
            (("training", "gradients", "event", "labels", "routing"), -1),
            (("training", "streams", "text", "clipped"), -1),
            (("training", "concentration", "event", "upper", "n"), 1),
            (
                (
                    "training",
                    "concentration",
                    "text",
                    "rest",
                    "mean_share",
                    "embedding",
                ),
                0.02,
            ),
            (("training", "movement_schedule"), "1" * 64),
            (("training", "relative_event_movement", "blend", "n"), 1),
            (("training", "zero_selector", "batches"), 1),
            (("training", "reader_batches"), -1600),
            (("training", "objective", "fields"), 0.01),
            (("training", "charged_rate"), 1),
            (
                ("training", "tensors", "optimizer"),
                self.cert["acceptance"]["source"]["tensors"]["optimizer"],
            ),
            (("records", "sum_joint", "before"), 1),
            (("records", "difference_updated", "paired", "gains"), 1),
            (("records", "both", "after"), 1),
            (("receipt", "result"), "c" * 64),
            (("receipt", "peak"), 11 * 2**30),
            (("panel",), "a" * 64),
            (("standard", "counts", "total", "wrong_value"), 1),
            (("standard", "conditions", "required", "n"), -1),
            (("focus", "same3", "counts", "n"), 1),
            (("focus_delta", "away", "n"), 1),
            (
                (
                    "transitions",
                    "corrected",
                    next(iter(x["transitions"]["corrected"])),
                ),
                1,
            ),
            (("paired", "control", "before"), "f" * 64),
            (("paired", "corrected", "rates", "required/called", "delta"), 0.01),
            (("paired", "corrected", "language", "python", "pooled_relative"), 0.01),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                d = corrupted(self.x, path, delta)
                del d["identity"]
                final.verify(sign(d), self.cert, self.steps)
