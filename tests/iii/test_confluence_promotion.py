"""Check the two transition proofs, exposure and provenance with public data only."""

import unittest

from scripts.confluence_analysis import promotion
from scripts.confluence_analysis.repair_result import aggregate
from tests.iii.test_confluence_repair_result import corrupted


class Transition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = aggregate("promotion")

    def test_transition(self):
        x = self.data
        promotion.verify(x)
        self.assertEqual(x["before"]["schedule"], ["text", 25879, 3])
        self.assertEqual(x["advanced"]["schedule"], ["text", 0, 2])
        self.assertEqual(x["acceptance"]["cursor"]["text_steps"] * 4096, 106000384)
        self.assertEqual(x["planned"]["cursor"]["text_steps"], 25879 + 14400)
        self.assertEqual(x["planned"]["cursor"]["event_steps"], 2352 + 1600)
        self.assertEqual(x["health"]["counts"]["required"], 23)
        self.assertEqual(x["health"]["counts"]["direct"], 18)

    def test_rejects_changes(self):
        for path, delta in (
            (("receipt",), ""),
            (("protocol",), "0" * 64),
            (("peak",), 11 * 2**30),
            (("seconds",), 420),
            (("acceptance", "source", "tensors", "optimizer"), "b" * 64),
            (("acceptance", "source", "checkpoint"), "a" * 64),
            (("acceptance", "cursor", "start_text"), 1),
            (("acceptance", "verified"), "a" * 64),
            (("acceptance", "rates", 0), 0.001),
            (("before", "schedule", 2), -1),
            (("before", "loss"), 1e-8),
            (("advanced", "schedule", 1), 1),
            (("advanced", "work"), self.data["before"]["work"]),
            (("advanced", "fraction"), -0.01),
            (("health", "update"), -1),
            (("planned", "depths", "event/2"), 1),
            (("planned", "exposure", "natural"), -4096),
            (("planned", "exposure", "rows"), -16),
            (("planned", "cursor", "event_steps"), 1),
            (("planned", "signs", next(iter(self.data["planned"]["signs"]))), -1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                promotion.verify(corrupted(self.data, path, delta))
