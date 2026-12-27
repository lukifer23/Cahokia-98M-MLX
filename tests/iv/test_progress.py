"""Replay actual public IV observations without an owner, corpus or device."""

import unittest
from xml.etree import ElementTree as ET

from scripts.iv_forecast import forecast, RESERVE
from cahokia.iv.spec import additions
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

    def test_assignment_exposure_and_motion(self):
        from math import prod

        d = read(FIGURES / "iv-progress.json")
        h = read(FIGURES / "iv-health.json")
        m = read(FIGURES / "iv-binding-motion.json")
        self.assertEqual(m["lineage"], d["lineage"])
        old, new = m["endpoints"]
        self.assertEqual(new["event"] - old["event"], 42)
        if d["position"] == 58630:
            self.assertEqual(d["previous"], new["generation"])
        for k, stats in m["components"].items():
            self.assertEqual(stats["parameters"], prod(additions()[k]))
            self.assertEqual(stats["nonzero_first"], stats["parameters"])
            self.assertEqual(stats["nonzero_second"], stats["parameters"])
            self.assertGreater(stats["net_change_over_weight"], 0)
            self.assertGreater(stats["second_mean"], 0)
        first, opening, latest = h["binding_windows"][:3]
        self.assertEqual(
            first["labels"]["same"], h["windows"]["first_2048"]["event"]["labels"]["same"]
        )
        self.assertEqual(first["first"], 2049)
        self.assertEqual(opening["last"], 30683)
        self.assertEqual(latest["last"], new["update"])
        self.assertEqual((latest["positives"], latest["labels"]["same"]), (4152, 92300))
        self.assertEqual(latest["repeated_assignments"], 3860)
        latest["labels"]["version"] += 1
        with self.assertRaises(ValueError):
            validate(h, d)

    def test_same_trajectory_grounding_repair(self):
        from scripts.iv_progress import CHANGE, executable
        from scripts.iv_material_report import check_repair

        d = read(FIGURES / "iv-progress.json")
        h = read(FIGURES / "iv-health.json")
        report = read(FIGURES / "iv-repair.json")
        self.assertEqual(check_repair(report, d), 749840)
        resume = report["resume"]
        self.assertEqual(executable(CHANGE["after"]), d["revision"])
        self.assertEqual(executable(resume["first"]), CHANGE["revision"])
        self.assertEqual(resume["first_restored"], 100613)
        self.assertEqual(resume["first_event"], 100359)
        starts = {r["job"]: r for r in d["resumptions"]}
        self.assertEqual(starts[59]["work"], resume["restored_work"])
        self.assertEqual(starts[60]["first"], 101880)
        swap = d["resource_readings"]["swap_mib_by_job"]["59"]
        self.assertGreater(swap["peak"] - swap["baseline"], 1024)
        for n, total in (("64", 135), ("320", 674)):
            for name in ("missing", "invalid"):
                row = report["main_controls"][n][name]["unknown"]
                self.assertEqual((row["count"], row["total"]), (0, total))
        self.assertEqual(h["grounding"]["first_256"]["applications"], 43)
        self.assertEqual(h["grounding"]["first_256"]["rates"]["first_correct"], [109, 296])
        a = report["matched"]
        self.assertEqual(a["incoming_path"]["rates"]["both_revised"], [0, 172])
        self.assertEqual(a["bounded_path"]["rates"]["false_link"], [217, 877])
        self.assertEqual(a["bounded_path"]["first_gradient"], report["checks"][0]["preclip"])
        self.assertTrue(
            any(
                x["source"] == "grounded production"
                for x in read(FIGURES / "iv-forecast.json")["prices"].values()
            )
        )
        h["grounding"]["all"]["rates"]["both_revised"][1] += 1
        with self.assertRaises(ValueError):
            validate(h, d)
        resume["restored_work"] = resume["next_work"]
        with self.assertRaises(ValueError):
            check_repair(report, d)
        d["treatment"]["revision"] = d["revision"]
        with self.assertRaises(ValueError):
            check(d)

    def test_managed_stop_matches_committed_exposure(self):
        d = read(FIGURES / "iv-progress.json")
        self.assertGreaterEqual(check(d), 109545)
        repair, stop = d["managed_pauses"][:2]
        self.assertEqual((repair["job"], repair["durable"]), (45, d["treatment"]["after"]))
        self.assertEqual(
            stop,
            dict(job=60, reason="managed SIGTERM", applied=109545, durable=109545, previous=109494),
        )
        if d["ledger_row"] == stop["job"]:
            self.assertIsNone(d["next_attempt"])
            self.assertEqual(d["clocks"], [109545, 109545, 109545, 16784])
            self.assertEqual(d["abandoned"], 0)
        for key, value in (
            ("applied", 109546),
            ("durable", 109494),
            ("previous", 109546),
            ("job", 45),
        ):
            with self.subTest(key=key):
                changed = dict(d, managed_pauses=[repair, {**stop, key: value}])
                with self.assertRaisesRegex(ValueError, "managed stop"):
                    check(changed)

    def test_journal_elapsed_blocks(self):
        d = read(FIGURES / "iv-progress.json")
        t = d["blocks_of_400"]
        slow = t["windows"][131]
        self.assertEqual(slow["gaps_over_15s"], 95)
        self.assertGreater(slow["elapsed"], slow["synchronized"])
        for x in t["windows"][133:135]:
            self.assertEqual(x["gaps_over_15s"], 0)
        f = read(FIGURES / "iv-forecast.json")
        self.assertAlmostEqual(f["elapsed_campaign_seconds"] + f["wall_remaining"], 14 * 86400)
        self.assertGreater(f["elapsed_training_seconds"], d["application_seconds"])
        slow["longest_interval"] = 0
        with self.assertRaises(ValueError):
            check(d)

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
        groups = r["exploratory"]["assignment_cohorts"]
        for k in ("assignments", "predecessors"):
            self.assertEqual(groups["revised"][k], dict(count=0, total=48, roots=12, rate=0))
            self.assertEqual(groups["unrevised"][k], dict(count=176, total=176, roots=44, rate=1))
        self.assertEqual(groups["revised"]["pair"]["count"], 2)
        self.assertEqual(groups["revised"]["pair_given_operation"]["count"], 0)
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

    def test_main_decision_and_overlap(self):
        d = read(FIGURES / "iv-progress.json")
        r = read(FIGURES / "iv-main.json")
        self.assertEqual(check_report(r), 81068)
        if d["position"] == r["update"]:
            self.assertEqual(r["generation"], d["generation"])
            self.assertEqual(r["continuity"]["clocks"], d["clocks"])
            self.assertEqual(d["labels"], 283000832)
            f = r["exposure_floor"]
            self.assertEqual(
                (f["first"], f["later"] + f["first"]), (d["totals"]["calls"], d["totals"]["action"])
            )
        self.assertEqual(r["continuity"]["first_resumed"]["clocks"], [81069] * 3 + [11977])
        self.assertTrue(r["native_continue"])
        self.assertEqual(r["supplement"]["persistent"], ["computation"])
        delta = r["versus_opening"]["strict"]
        self.assertEqual(
            [delta[k] for k in ("left", "right", "gains", "losses", "ties")], [10, 17, 11, 4, 96]
        )
        self.assertGreater(delta["interval95"][0], 0)
        x = r["exploratory"]
        self.assertLess(x["investigation"]["strict_by_group"]["other"]["interval95"][0], 0)
        self.assertEqual(x["assignment_overlap"]["revised"]["assignments"]["count"], 0)
        self.assertEqual(x["assignment_cohorts"]["revised"]["assignments"]["total"], 280)
        for section, key in (
            (r["shared_roots"]["strict"], "count"),
            (r["relative_bpb_change"], "pooled"),
            (x["assignment_changes"]["retrieval"], "gains"),
            (x["linked_records"]["marker_pairs"]["revision"], "version"),
            (x["investigation"]["subtraction"]["programs"], "1"),
            (r["exposure_floor"], "first"),
        ):
            original = section[key]
            section[key] += 1
            with self.subTest(field=key), self.assertRaises(ValueError):
                check_report(r)
            section[key] = original
        r["supplement"]["persistent"].clear()
        with self.assertRaises(ValueError):
            check_report(r)

    def test_main_semantic_alternatives_and_training_input(self):
        r = read(FIGURES / "iv-main.json")
        x = r["exploratory"]
        a = x["investigation"]
        result = a["training"]["contains"]["the result"]
        self.assertEqual(result["1"], a["training"]["first_operations"]["1"])
        self.assertNotIn("3", result)
        self.assertEqual(x["instructions"]["op3.5"]["selected"], {"1": 70})
        sub = a["subtraction"]
        self.assertEqual(sub["programs"], {"1": 15, "1/3": 55})
        self.assertEqual(sub["load_then_subtract"]["correct"], sub["strict_two_step"])
        self.assertEqual(sub["strict_two_step"], 6)
        self.assertEqual(x["linked_records"]["contrasts"]["version"]["both"]["count"], 10)
        reader = r["dev"]["reader"]
        for key in ("verified", "swapped"):
            self.assertEqual(reader[key]["faithful"]["rate"], 1)
        for key in ("invalid", "missing"):
            self.assertLess(reader[key]["termination"]["rate"], 0.03)
            self.assertIsNone(reader[key]["faithful"])

    def test_generated_prefix_exposure(self):
        d = read(FIGURES / "iv-progress.json")
        f = read(FIGURES / "iv-forecast.json")
        h = read(FIGURES / "iv-health.json")
        groups = [v["event"] for k, v in h["windows"].items() if k.endswith("/generated")]
        self.assertGreater(f["generated_prefix_updates"], 0)
        self.assertEqual(sum(g["applications"] for g in groups), f["generated_prefix_updates"])
        for key in ("prefix_action", "prefix_halt", "compatibility"):
            self.assertGreater(d["totals"][key], 0)
            self.assertEqual(sum(g["labels"].get(key, 0) for g in groups), d["totals"][key])
        if d["position"] == 81068:
            self.assertEqual(f["generated_prefix_updates"], 98)
            self.assertEqual(f["unpriced_prefix_updates"], 1626)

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
