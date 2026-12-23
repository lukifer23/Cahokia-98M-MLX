"""Replay actual public IV observations without an owner, corpus or device."""

import unittest
from xml.etree import ElementTree as ET

from scripts.iv_forecast import forecast, RESERVE
from scripts.iv_health import validate
from scripts.iv_review import THRESHOLDS, STAGES, check_report, language
from scripts.iv_learning import figure
from scripts.iv_usefulness import DOMAINS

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

    def test_sustained_exposure_and_figure(self):
        d = read(FIGURES / "iv-progress.json")
        q = read(FIGURES / "iv-qualification.json")
        self.assertGreater(check(d), check(q))
        for key in (
            "lineage",
            "revision",
            "origin",
            "initial_model",
            "qualification",
            "target",
            "planned_events",
        ):
            self.assertEqual(d[key], q[key])
        self.assertEqual(d["health"][0], q["health"][0])
        self.assertEqual(d["saves"]["through_qualification"], q["saves"]["through_qualification"])
        svg = figure(d)
        self.assertEqual(svg, (FIGURES / "iv-learning.svg").read_text())
        labels = "".join(ET.fromstring(svg).itertext())
        window = d["blocks"][-1]
        for name in ("operation_correct", "write_correct"):
            a, n = window[name]
            self.assertIn(f"{a / n:.1%}", labels)
            window[name][0] -= 1
            with self.assertRaises(ValueError):
                check(d)
            window[name][0] += 1
        self.assertIn(f"{d['labels']:,} natural targets", labels)

    def test_health_from_committed_measurements(self):
        d = read(FIGURES / "iv-progress.json")
        h = read(FIGURES / "iv-health.json")
        self.assertEqual(validate(h, d), d["position"])
        self.assertEqual(sum(h["parameters"].values()), 98_939_487)
        groups = h["windows"]
        self.assertEqual(groups["event_ramp"]["event"]["end"]["clocks"], [2048] * 3 + [256])
        self.assertEqual(groups["first_2048"]["text"]["start"]["update"], 2049)
        for group in (
            g["event"] for k, g in groups.items() if k.endswith("depth-1") and "event" in g
        ):
            self.assertEqual(
                group["components"]["interface.carry"]["zero_gradients"], group["applications"]
            )
        self.assertGreater(
            groups["post"]["event"]["components"]["interface.carry"]["update_ratio"]["mean"], 0
        )
        self.assertEqual(set(groups["post"]["event"]["components"]), set(h["parameters"]))
        for label in ("previous", "role", "action", "order", "place", "answer", "same"):
            self.assertGreater(groups["post"]["event"]["labels"][label], 0)
        tail = groups["post"]["event"]["event_tail"]
        self.assertEqual(tail["peak"]["norm"], groups["post"]["event"]["preclip"]["max"])
        tail["peak"]["norm"] += 1
        with self.assertRaises(ValueError):
            validate(h, d)
        tail["peak"]["norm"] -= 1
        groups["post"]["event"]["components"]["binding"]["share"] += 0.01
        with self.assertRaises(ValueError):
            validate(h, d)

    def test_cost_from_the_single_schedule(self):
        d = read(FIGURES / "iv-progress.json")
        f = read(FIGURES / "iv-forecast.json")
        self.assertEqual(forecast(d, f["extended"]), f)
        self.assertEqual(f["reserve"], RESERVE)
        self.assertEqual(sum(f["extended"].values()), 208)
        self.assertEqual(sum(f["remaining"].values()) + d["position"], 330536)
        self.assertEqual(sum(p["events"] for p in f["phase_plan"]), 62056)
        self.assertEqual(
            f["minimum_future_targets_per_second"],
            (d["target"] - d["labels"]) / f["pretraining_seconds"],
        )
        self.assertAlmostEqual(
            f["scenarios"]["3"]["seconds"] - f["scenarios"]["0"]["seconds"],
            3 * f["unpriced_prefix_updates"] * f["training_overhead_factor"],
        )

    def test_sealed_development_design_and_fixed_bytes(self):
        plan = read(FIGURES / "iv-review-design.json")
        self.assertEqual(plan["thresholds"], THRESHOLDS)
        self.assertEqual(plan["dev"], read(FIGURES / "iv-events.json")["panels"]["dev"]["sha256"])
        for stage in ("opening", "main"):
            n = STAGES[stage]
            counts = plan["counts"][str(n)]
            self.assertEqual(counts["direct"] + counts["reader"], 4 * n)
            self.assertLess(counts["ordered_revised"], counts["ordered"])
            self.assertLess(counts["register"], counts["required"])
        d = read(FIGURES / "iv-progress.json")
        start = d["health"][0]["language"]
        last = d["health"][-1]["language"]
        ratios = language(start, last)
        self.assertAlmostEqual(1 + ratios["pooled"], last["bpb"] / start["bpb"])
        self.assertAlmostEqual(
            1 + ratios["python"],
            last["domains"]["python"]["nll"] / start["domains"]["python"]["nll"],
        )
        last["domains"]["python"]["labels"] += 1
        with self.assertRaises(ValueError):
            language(start, last)

    def test_opening_evidence(self):
        r = read(FIGURES / "iv-opening.json")
        self.assertEqual(check_report(r), 30_683)
        self.assertEqual(r["continuity"]["clocks"], [30_683] * 3 + [3835])
        self.assertTrue(r["native_continue"])
        auto = r["dev"]["autonomous"]
        self.assertEqual(auto["numeric_agreement"]["count"], 20)
        self.assertEqual(auto["strict"]["count"], 10)
        self.assertEqual(auto["correct_by_chance"], 10)
        self.assertEqual(
            r["diagnostics"]["verified"]["count"], r["diagnostics"]["verified"]["total"]
        )
        for section, key in (
            (r["dev"]["marker_changes"]["strict"], "ties"),
            (r["language"], "bytes"),
            (r["continuity"]["first_resumed"], "update"),
            (r["exploratory"], "correct_number_disproved"),
            (auto["proof"], "reference"),
        ):
            with self.subTest(field=key):
                section[key] += 1
                with self.assertRaises(ValueError):
                    check_report(r)
                section[key] -= 1
        r["continuity"]["first_resumed"]["private"] = True
        with self.assertRaises(ValueError):
            check_report(r)

    def test_extra_practical_reservation(self):
        extra = read(FIGURES / "iv-practical-extra.json")
        original = read(FIGURES / "iv-events.json")
        self.assertEqual(extra["domains"], DOMAINS)
        self.assertEqual(extra["requests"], sum(extra["domains"].values()))
        self.assertEqual(extra["requests"], sum(extra["labels"].values()))
        self.assertEqual(extra["roots"], extra["requests"] - DOMAINS["time"] // 2)
        self.assertEqual(extra["lineage"], read(FIGURES / "iv-progress.json")["lineage"])
        self.assertEqual(extra["prior"], original["practical"])
        self.assertNotEqual(extra["prior"], extra["sha256"])
        self.assertEqual(extra["checked"]["instruction_prompts"], 30310)
        self.assertEqual(extra["labels"]["computation"], 16)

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
