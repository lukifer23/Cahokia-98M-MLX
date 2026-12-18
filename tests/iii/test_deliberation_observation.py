"""Frontier of the dated record while training was still active."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import read_json, sign
from scripts import iii_deliberation_observation as obs


class Observation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = obs.verify(read_json(obs.core.FIGURES / f"{obs.NAME}.json"))

    def test_text_order_and_exposure(self):
        x = self.s
        self.assertEqual(x["natural"] - 183570432, 16506880)
        self.assertEqual(x["applied"] - x["durable"], 393)
        self.assertEqual(x["cursor"]["event_steps"] - obs.spec.START.event_steps, 461)
        self.assertEqual(x["cursor"]["text_steps"] - obs.spec.START.text_steps, 4145)
        self.assertEqual(x["applied"] - obs.spec.BASE - 400 * x["blocks"], 206)

    def test_first_block_includes_qualification(self):
        x = self.s
        self.assertEqual(x["start"] - obs.spec.BASE, 128)
        self.assertEqual(len(x["rates"]), 11)
        self.assertTrue(all(r > 0.95 * x["reference"] for r in x["rates"]))
        self.assertAlmostEqual(min(x["rates"]), 3150.61, places=2)
        self.assertAlmostEqual(x["median"], 3191.70, places=2)

    def test_first_whole_batch_and_latest_save(self):
        x = obs.verify(read_json(obs.core.FIGURES / f"{obs.QUARTER}.json"), quarter=True)
        s = obs.core.public("segment")
        q = x["quarter"]
        self.assertLess((q["targets"] - 4096) * 4, obs.spec.TARGETS)
        self.assertGreaterEqual(q["targets"] * 4, obs.spec.TARGETS)
        self.assertEqual(q["first"], 63556)
        self.assertEqual(q["saved_targets"], 237076480)
        self.assertEqual(x["natural"] - s["targets"], 1216 * 4096)
        self.assertEqual(x["cursor"]["event_steps"] - s["cursor"]["event_steps"], 135)
        self.assertEqual(x["rates"][:34], [v["rate"] for v in s["blocks"]])
        self.assertEqual(x["blocks"], 37)
        self.assertGreater(min(x["rates"]), 0.95 * x["reference"])
        with self.assertRaises(ValueError):
            obs.quarter_steps(s, q["first"] - 1, x["applied"])
        with self.assertRaises(ValueError):
            obs.verify(self.s, quarter=True)

    def test_changed_or_reordered_observations(self):
        for label, value in (
            ("rates", self.s["rates"][::-1]),
            ("natural", self.s["natural"] + 4096),
            ("applied", self.s["applied"] + 1),
            ("durable", self.s["applied"]),
            ("row_seconds", self.s["elapsed"]),
        ):
            altered = deepcopy(self.s)
            altered.pop("identity")
            altered[label] = value
            with self.subTest(label=label), self.assertRaises(ValueError):
                obs.verify(sign(altered))
