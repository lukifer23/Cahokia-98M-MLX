"""Regression checks on the measured schedules, not a substitute training fixture."""

from collections import Counter
from copy import deepcopy
from unittest import TestCase

from scripts import iii_compositional_health as health
from scripts import iii_compositional_recovery as recon
from scripts import iii_compositional_report as report
from scripts import iii_compositional_progress as progress
from scripts.compositional import portable, policy
from scripts.deliberation import spec


class SustainedTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        packet = report.public("retirement")
        cls.t = packet["accounting"]
        cls.d = packet["data"]
        cls.entries = {r["id"]: r for r in cls.t["attempts"]}

    def test_coverage(self):
        d = self.d
        self.assertEqual(d["through"], 55494)
        self.assertEqual(d["applied"], 6333)
        self.assertEqual(d["added"], 5700 * 4096)
        self.assertEqual(d["counts"]["rows"], 633 * 16)
        self.assertEqual(d["targets"], progress.targets(55494))
        self.assertEqual(len(d["blocks"]), 15)
        self.assertEqual(d["cursor"], vars(progress.position(55494)))
        self.assertEqual(d["blocks"][-1]["end"] + 333, d["through"])
        self.assertGreater(d["counts"]["tape/8"], 0)
        self.assertGreater(d["counts"]["tape/7"], 0)
        self.assertEqual(d["counts"]["returns"], sum(d["counts"][f"tape/{n}"] for n in range(1, 9)))
        self.assertEqual(d["next"]["schedule"], list(progress.position(55494).next(spec.config())))
        self.assertEqual(
            sum(r["seconds"] for r in self.t["attempts"] if r["job"] in {"train", "qualify"}),
            d["charged"],
        )
        for stage in ("recovery", "power"):
            self.assertEqual(d[stage], report.public(stage)["identity"])
        for i, row in enumerate(d["blocks"]):
            self.assertEqual(row["start"], spec.BASE + i * 400 + 1)
            self.assertEqual(row["end"], row["start"] + 399)
            self.assertAlmostEqual(row["rate"] * row["seconds"], 360 * 4096)
        self.assertFalse(any(a["slow"] and b["slow"] for a, b in zip(d["blocks"], d["blocks"][1:])))

    def test_reconstruction_crosses_registrations_only_with_verifiable_reset(self):
        d = self.d
        stop, trial, failed, saved, fresh = (self.entries[i] for i in range(480, 485))
        self.assertEqual(stop["fault"], "AC disconnected")
        self.assertEqual(trial["fault"], "interrupted replay mismatch in gradient_norm")
        self.assertEqual(failed["fault"], "Metal command buffer reset")
        self.assertEqual(failed["interval"], saved["interval"])
        self.assertEqual(saved["interval"]["previous"], trial["window"])
        self.assertEqual(
            (failed["window"], saved["window"]), (report.PORTABLE_WINDOW, report.DEVICE_WINDOW)
        )
        self.assertEqual(saved["interval"]["events"], 16)
        self.assertEqual(
            (failed["partial"]["n"], failed["partial"]["exact"], failed["partial"]["positions"]),
            (4, 4, 0),
        )
        self.assertEqual((stop["applied"], stop["durable"]), (54472, 54316))
        self.assertEqual((saved["reconstructed"], saved["goal"] - saved["start"]), (156, 0))
        self.assertEqual(fresh["restored"], saved["checkpoint"])
        self.assertEqual(fresh["start"], saved["durable"])
        record = next(v for v in d["replacements"] if v["ledger"] == 483)
        self.assertEqual(record["summary"]["exact"], 29)
        self.assertEqual(record["summary"]["first_difference"], 54337)
        self.assertEqual(record["screens_on_original"], [])
        self.assertEqual(record["next"]["schedule"], ["text", 23603, 3])
        self.assertEqual(record["actual"]["natural"]["n"], 140 * 4096)
        self.assertEqual(record["actual"]["termination"]["n"], 16 * 16)
        self.assertNotEqual(
            record["original"]["natural"]["nll"], record["actual"]["natural"]["nll"]
        )
        self.assertEqual(self.t["attempts"][0]["id"], policy.TAIL + 1)
        for field, change in (("decision", failed["decision"]), ("window", trial["window"])):
            rows = deepcopy(self.entries)
            rows[483][field] = change
            with self.subTest(field=field), self.assertRaises(ValueError):
                recon.verify_replacement_authority(rows[483], rows)
        for key, value in (
            ("fault", "AC disconnected"),
            ("checkpoint", saved["checkpoint"]),
            ("interval", {}),
        ):
            rows = deepcopy(self.entries)
            rows[482][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                recon.verify_replacement_authority(rows[483], rows)

    def test_battery_does_not_change_backend(self):
        row = self.entries[483]
        self.assertEqual(row["supply"], portable.SUPPLY)
        self.assertGreater(row["battery"], 0)
        self.assertLess(row["battery"], row["samples"])
        self.assertFalse(row["ac"])
        self.assertEqual(row["device"], self.entries[470]["device"])
        for key, value in (
            ("battery", 0),
            ("battery", row["samples"] + 1),
            ("ac", True),
            ("device", dict(device="cpu", mlx=row["device"]["mlx"])),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                t = deepcopy(self.t)
                next(v for v in t["attempts"] if v["id"] == 483)[key] = value
                report.verify_accounting(t, "train")

    def test_measured_pair_totals_and_label_loss(self):
        d = self.d
        self.assertGreater(len(d["periodic"]), 3)
        for sample in d["periodic"]:
            before = health.nearest(health.historical(), sample["update"])
            for group, metric, count in (("direct", "clean", 18), ("required", "joint", 23)):
                paired = Counter()
                for k, values in sample["paired"].items():
                    if k.startswith(group + "/"):
                        paired.update(values)
                self.assertEqual(paired["n"], count)
                self.assertEqual(
                    paired["gains"] - paired["losses"], sample[metric] - before[metric]
                )
                self.assertEqual(paired["ties"] + paired["losses"] + paired["gains"], count)
        for k in d["losses"]:
            for model, windows in (
                (d["losses"], [r["losses"] for r in d["trends"]]),
                (d["previous_losses"], d["previous_windows"]),
            ):
                n = sum(v[k]["n"] for v in windows)
                self.assertEqual(model[k]["n"], n)
                self.assertAlmostEqual(model[k]["mean"], sum(v[k]["nll"] for v in windows) / n)
        v = deepcopy(d)
        v["previous_windows"][0]["natural"]["n"] += 1
        with self.assertRaises(ValueError):
            report.verify_control_losses(v)
        v = deepcopy(d)
        v["replacements"][0]["summary"]["exact"] += 1
        with self.assertRaises(ValueError):
            recon.verify_replacements(v, self.t)
