"""Check the published training and paired results without loading any model."""

from copy import deepcopy
import unittest

from scripts.confluence_analysis import repair_result as result
from scripts.confluence_analysis import repair_training as training


def corrupted(data, path, delta):
    changed = deepcopy(data)
    row = changed
    for key in path[:-1]:
        row = row[key]
    k = path[-1]
    row[k] = delta if type(delta) in (str, bool) else row[k] + delta
    return changed


class Decisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = result.aggregate("matched")
        cls.old = result.aggregate("probes")
        cls.material = result.aggregate("repair-material")
        cls.blocks = result.aggregate("repair-blocks")
        cls.train = result.aggregate("repair-training")
        cls.result = result.aggregate("repair-result")

    def check_training(self, x):
        training.verify(x, self.material, self.blocks)

    def check_review(self, x):
        result.verify(x, self.train, self.material, self.base, self.old)

    def test_realized(self):
        self.check_training(self.train)
        self.check_review(self.result)
        self.assertEqual(len(self.blocks["blocks"]), 8)
        self.assertEqual(self.train["attempts"][0]["start"], 25175)
        self.assertEqual(self.train["attempts"][-1]["applied"], 28247)
        self.assertEqual(len(self.result["decision"]["checks"]), 13)
        self.assertEqual(
            self.result["decision"]["passed"],
            all(self.result["decision"]["checks"].values()),
        )
        self.assertEqual(len(self.result["standard"]["official"]["criteria"]), 10)
        self.assertEqual(
            self.train["counts"]["natural"], self.base["training"]["counts"]["natural"]
        )
        self.assertNotEqual(
            self.train["checkpoint"], self.base["training"]["checkpoint"]
        )
        self.assertEqual(
            self.train["gradients"]["event"]["components"]["blend"]["nonzero"],
            sum(
                b["arms"]["repair"]["event_nonzero"]["blend"]
                for b in self.blocks["blocks"]
            ),
        )
        self.assertNotIn("hits", self.result["focus"]["base3"])

    def test_training(self):
        for path, delta in (
            (("concentration", "repair", "event", "upper", "objective", "reply"), 1),
            (
                ("concentration", "control", "text", "rest", "mean_share", "embedding"),
                0.1,
            ),
            (("concentration", "confluence", "text", "upper", "depth", "2"), 1),
            (("concentration", "repair", "event", "rest", "post", "reader"), 10000),
            (("concentration", "repair", "event", "upper", "clipped"), -1),
            (("movement_updates", 1), 1),
            (("relative_event_movement", "blend", "n"), 1),
            (("relative_event_movement", "embedding", "median"), -1.0),
            (("previous",), self.train["checkpoint"]),
            (("material",), "a" * 64),
            (("attempts", 1, "initial"), "a" * 64),
            (("attempts", 0, "peak"), 11 * 2**30),
            (("attempts", 1, "seconds"), 1),
            (("counts", "routing"), 1),
            (("counts", "natural"), -4096),
            (("cursor", "text_steps"), -1),
            (("charged_rate",), 1),
            (("synchronized_rate",), -1),
            (("streams", "text", "losses", "natural", "nll"), 1),
            (("gradients", "event", "components", "blend", "nonzero"), -1),
            (("gradients", "event", "multiplier", "median"), 0.05),
            (("gradients", "event", "post", "p90"), 0.1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.check_training(corrupted(self.train, path, delta))

    def test_review(self):
        for path, delta in (
            (("patterns", "control", "time", "all_present"), 1),
            (("patterns", "corrected", "invariance", "official"), 1),
            (("patterns", "parent", "integrated", "missing_correct"), 1),
            (("patterns", "confluence", "conditional", "n"), 1),
            (("panel",), "a" * 64),
            (("documents",), "a" * 64),
            (("exposure", "applied"), -1),
            (("standard", "checkpoint"), self.base["training"]["checkpoint"]),
            (("standard", "counts", "total", "clean"), 1),
            (("standard", "conditions", "verified", "n"), -1),
            (("paired", "confluence", "rates", "required/robust", "delta"), 0.01),
            (("paired", "parent", "rates", "direct/clean", "n"), 1),
            (("paired", "control", "rates", "swapped/exact", "presentations"), 1),
            (("paired", "control", "language", "python", "improved"), 1),
            (("focus", "base3", "counts", "pairs"), 1),
            (("focus_delta", "confluence", "names3", "ties"), 1),
            (("decision", "passed"), not self.result["decision"]["passed"]),
            (("decision", "verified_long"), -1),
            (("receipts", "review-repair", "loss"), 0.0001),
            (("receipts", "verify-repair", "tensors", "optimizer"), "a" * 64),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.check_review(corrupted(self.result, path, delta))
        for key, ok in self.result["decision"]["checks"].items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check_review(
                    corrupted(self.result, ("decision", "checks", key), not ok)
                )
