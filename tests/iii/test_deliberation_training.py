"""Regression checks over measured Deliberation training, storage and power samples."""

from copy import deepcopy
from math import isclose
from statistics import median
from unittest import TestCase

from cahokia.iii.artifacts import read_json, sign
from scripts import (
    iii_deliberation_report as report,
    iii_deliberation_resources as resources,
    iii_deliberation_training as training,
)


def change(record, path, value):
    data = deepcopy(record)
    del data["identity"]
    obj = data
    for name in path[:-1]:
        obj = obj[name]
    if obj[path[-1]] == value:
        raise ValueError("the negative control must change a measurement")
    obj[path[-1]] = value
    return sign(data)


class DeliberationTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = report.public("segment")
        cls.q = report.public("qualification")
        cls.disk = resources.check_storage(
            read_json(report.FIGURES / "iii-deliberation-segment-storage.json"), cls.s
        )
        cls.samples = resources.check_telemetry(
            read_json(report.FIGURES / "iii-deliberation-segment-telemetry.json"), cls.s
        )

    def test_inherited_position_and_first_cover(self):
        s = self.s
        self.assertEqual(s["attempts"][1]["restored"], self.q["proof"])
        self.assertEqual(s["publications"][2]["update"], 49290)
        self.assertEqual(s["targets"], 183099392 + 12240 * 4096)
        self.assertEqual(s["counts"]["rows"], 1360 * 16)
        self.assertEqual(s["through"], 62761)
        self.assertEqual(s["proof"]["next"]["schedule"][:2], ["text", 31063])
        self.assertEqual(s["proof"]["durable"], s["publications"][-1]["update"])
        self.assertEqual(s["proof"]["checkpoint"], s["attempts"][-1]["checkpoint"])
        self.assertGreater(len(s["health"]), 0)

    def test_diagnostic_windows(self):
        s = self.s
        b = s["blocks"]
        self.assertEqual(len(b), 34)
        self.assertEqual([b[0]["start"], b[-1]["end"]], [49162, 62761])
        self.assertEqual(b[0]["tickets"], [457, 458])
        self.assertEqual(len(b[1]["tickets"]), 1)
        self.assertTrue(isclose(sum(v["seconds"] for v in b), s["synchronized_seconds"]))
        self.assertLess(s["charged_rate"], s["synchronized_rate"])
        self.assertGreater(median(r["rate"] for r in b), 0)
        for r in b:
            self.assertEqual(r["diagnostic"], "strata" in r)
            self.assertEqual(r["diagnostic"], r["rate"] <= 0.95 * s["reference"])
            self.assertEqual(r["slow"], r["rate"] <= 0.90 * s["reference"])

    def test_seven_digit_returns_count_at_every_position(self):
        c = self.s["counts"]
        self.assertEqual(c["length/7"], 20)
        self.assertEqual(sum(c.get(f"digit/6/{d}", 0) for d in range(10)), 20)
        self.assertEqual(sum(v for k, v in c.items() if k.startswith("length/")), c["returns"])
        # Preserve the total while moving one seven-digit result into the six-digit bin.
        bad = deepcopy(self.s)
        bad["counts"]["length/7"] -= 1
        bad["counts"]["length/6"] += 1
        with self.assertRaises(ValueError):
            training.verify_exposure(bad)

    def test_mixed_batches_and_gradient_accounting(self):
        s = self.s
        self.assertEqual(set(s["practice"]), {"reduction", "integrated", "other"})
        self.assertEqual(sum(v["n"] for v in s["practice"].values()), 1360)
        self.assertEqual(s["rank"]["event"]["upper"]["n"], 170)
        for name in ("text", "event"):
            for part in s["rank"][name].values():
                self.assertLessEqual(sum(part["post"].values()), sum(part["pre"].values()))
                self.assertTrue(
                    isclose(sum(part["objective"].values()), part["loss"], abs_tol=1e-6)
                )

    def test_reject_unreconciled_changes(self):
        for path, value in (
            (("attempts", 1, "replayed"), 1),
            (("attempts", 1, "natural"), self.q["targets"]),
            (("attempts", 1, "streams", "text"), 0),
            (("attempts", 1, "restored", "next", "loss"), 0.0),
            (
                ("attempts", 1, "restored", "tensors", "model"),
                self.q["proof"]["tensors"]["optimizer"],
            ),
            (("publications", 2, "parent"), self.q["origin"]),
            (("proof", "next", "fraction"), 0.0),
            (("proof", "tensors", "optimizer"), ""),
            (("blocks", 0, "tickets"), [458]),
            (("blocks", 1, "rate"), 1.0),
            (("blocks", 1, "cold_event"), 41),
            (("rank", "event", "upper", "n"), 171),
            (("practice", "integrated", "n"), 0),
            (("health", 0, "exact"), 25),
            (("validation_seconds",), self.s["charged"] + 1800),
        ):
            bad = change(self.s, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                training.verify_training(bad)

    def test_storage_and_power_cross_checks(self):
        self.assertEqual(self.disk["publications"]["durable"], 49161)
        self.assertEqual(self.disk["source_pin"], report.spec.TRANSITION)
        self.assertGreater(self.disk["linked"]["source"], 0)
        self.assertFalse(self.disk["current"]["pinned"])
        self.assertEqual(self.disk["current"]["durable"], 62761)
        self.assertEqual(
            self.disk["totals"]["allocated"], self.disk["usage"]["project_allocated_bytes"]
        )
        self.assertGreater(self.disk["linked"]["origin"], 0)
        for ticket in self.s["attempts"]:
            v = self.samples["tickets"][str(ticket["ledger"])]
            self.assertEqual(v["on_ac"], v["n"])
            self.assertLessEqual(v["peak"]["maximum"], ticket["memory"]["peak"])

    def test_reject_unmatched_inventory_or_telemetry(self):
        for path, value in (
            (("current", "durable"), 49161),
            (("linked", "origin"), 0),
            (("linked", "source"), 0),
            (("allocation", "serialization"), 0),
            (("allocation", "future_pin"), 0),
            (("successor", "rolling pair"), 0),
        ):
            bad = change(self.disk, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                resources.check_storage(bad, self.s)
        for path, value in (
            (("tickets", "458", "on_ac"), 0),
            (("tickets", "458", "peak", "maximum"), 2**40),
            (("tickets", "457", "first"), 49161),
            (("training",), self.q["identity"]),
        ):
            bad = change(self.samples, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                resources.check_telemetry(bad, self.s)

    def test_milestone_chain_and_residual_updates(self):
        t = report.public("training")
        self.assertEqual(t["attempts"][-1]["restored"], self.s["proof"])
        self.assertEqual(t["through"], 76369)
        self.assertEqual(t["proof"]["next"]["schedule"], ["text", 43310, 3])
        self.assertEqual(t["blocks"][:34], self.s["blocks"])
        self.assertEqual(t["blocks"][34]["tickets"], [459])
        self.assertEqual(t["through"] - t["blocks"][-1]["end"], 8)
        self.assertEqual(t["targets"], 183099392 + 24487 * 4096)
        self.assertEqual(t["counts"]["rows"], 2721 * 16)
        self.assertEqual(t["counts"]["length/7"], 38)
        self.assertEqual(sum(t["counts"].get(f"digit/6/{d}", 0) for d in range(10)), 38)
        self.assertEqual(t["proof"]["durable"], t["through"])
        self.assertEqual([p["update"] for p in t["publications"][-2:]], [75349, 76369])
        with self.assertRaises(ValueError):
            training.verify_training(
                change(
                    t, ("proof", "tensors", "optimizer"), self.s["proof"]["tensors"]["optimizer"]
                )
            )

    def test_milestone_pin_and_last_ticket_telemetry(self):
        t = report.public("training")
        s = resources.check_storage(
            read_json(report.FIGURES / "iii-deliberation-training-storage.json"), t
        )
        a = resources.check_telemetry(
            read_json(report.FIGURES / "iii-deliberation-training-telemetry.json"), t
        )
        self.assertTrue(s["current"]["pinned"])
        self.assertGreater(s["linked"]["pins"], 0)
        self.assertEqual(s["allocation"]["future_pin"], 0)
        self.assertEqual(s["allocation"]["active_growth"], s["allocation"]["serialization"])
        self.assertEqual(s["ledger"], t["attempts"][-1]["after"])
        self.assertEqual(a["tickets"]["459"]["on_ac"], a["tickets"]["459"]["n"])
        for key, replacement in (
            (("linked", "pins"), 0),
            (("current", "pinned"), False),
            (("current", "previous"), 62761),
            (("allocation", "active_growth"), 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resources.check_storage(change(s, key, replacement), t)

    def test_shared_inputs_are_scoped_and_isolated(self):
        self.assertIsNone(report._digests.get())
        with report.replay():
            result = report.public("training")
            seen = report._digests.get()
            self.assertEqual(seen["training"], result["identity"])
            self.assertEqual(seen["segment"], self.s["identity"])
            result["proof"].clear()
            self.assertEqual(report.public("training")["proof"]["durable"], 76369)
            # A different authentic digest must reject a still-well-formed dependency.
            seen["segment"] = self.q["identity"]
            with self.assertRaises(ValueError):
                report.public("segment")
        self.assertIsNone(report._digests.get())
