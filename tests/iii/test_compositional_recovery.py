"""The signed stop and public screens are immutable observations, even after recovery."""

from unittest import TestCase

from cahokia.iii.config import fingerprint
from scripts import iii_compositional_health as health, iii_compositional_report as report
from scripts.compositional import policy, reconstitution as rebuild, release
from scripts.iii_compositional_progress import position


class Recovery(TestCase):
    def test_original_journal_and_bounded_operation(self):
        q = report.public("progress")
        for stop, identity in zip(q["stops"][:2], rebuild.FAILURES[:2], strict=True):
            self.assertEqual(stop["evidence"], identity)
            self.assertEqual(stop["durable"], rebuild.SAVED)
            self.assertEqual(stop["applied"], rebuild.APPLIED)
            self.assertEqual(stop["window"], rebuild.PRIOR)
            # A public snapshot cannot authorize rebuilding a checkpoint.
            with self.assertRaises(PermissionError):
                rebuild.scope(stop, ())
        self.assertNotEqual(fingerprint(q["observations"]), rebuild.BOUNDARY)
        self.assertEqual(rebuild.APPLIED - rebuild.SAVED, 381)
        self.assertEqual(policy.JOBS["train"].reserve, 22800)
        self.assertLessEqual(rebuild.SECONDS, policy.JOBS["train"].cap)
        self.assertEqual(position(rebuild.APPLIED).text_steps * 4096, 196100096)

    def test_real_probe_schedule_and_strict_original_comparator(self):
        from scripts.deliberation import spec

        scheduled = [position(j - 1).next(spec.config()) for j in rebuild.PROBES]
        self.assertEqual(scheduled[0], ("text", 21654, 1))
        self.assertEqual([s[2] for s in scheduled[1:]], [2, 1, 2, 3])
        self.assertTrue(all(s[0] == "event" for s in scheduled[1:]))
        self.assertEqual(set(rebuild.FIXED) & set(rebuild.NUMERICAL), set())
        self.assertIn("exposure", rebuild.FIXED)
        self.assertIn("gradient_norm", rebuild.NUMERICAL)
        self.assertIn("clip_multiplier", rebuild.NUMERICAL)
        sealed = release.source()["files"]
        for module in ("reconstitution", "reexecute", "worker", "teacher", "history", "judgement"):
            self.assertIn(f"scripts/compositional/{module}.py", sealed)

    def test_nearest_time_independent_health_comparison(self):
        control = health.historical()
        for update, key, clean, joint in ((50365, 50356, 11, 16), (51922, 51903, 9, 14)):
            match = health.nearest(control, update)
            self.assertEqual((match["update"], match["clean"], match["joint"]), (key, clean, joint))
            self.assertEqual(match, health.nearest(reversed(control), update))


class NumericalJournal(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.article = report.public("recovery")

    def test_failed_ordinary_replays_remain_failed(self):
        a = self.article["accounting"]["attempts"]
        failures = [x for x in a if x["id"] in (471, 472, 473, 474)]
        self.assertEqual([x["outcome"] for x in failures], ["failed"] * 4)
        self.assertEqual([x["evidence"] for x in failures], list(rebuild.FAILURES))
        self.assertEqual(sum(x["seconds"] for x in a), self.article["accounting"]["charged"])
        self.assertEqual(len({x["decision"] for x in a}), len(a))
        for item in a:
            if item["id"] in (472, 473, 474):
                self.assertEqual(item["start"], item["applied"])
                self.assertEqual(item["restored"], item["checkpoint"])
                self.assertEqual(item["pending"], 381)
                self.assertFalse(item["serialized"])

    def test_tensors_and_exposure_are_distinct_evidence(self):
        data = self.article["data"]
        self.assertNotEqual(data["chain"], data["journal"])
        self.assertEqual(data["exposure"]["natural"], 343 * 4096)
        self.assertEqual(data["exposure"]["rows"], 38 * 16)
        self.assertEqual(sum(x["text"]["n"] for x in data["intervals"]), 343)
        self.assertEqual(sum(x["event"]["n"] for x in data["intervals"]), 38)
        self.assertEqual(data["summary"]["first_difference"], 52337)
        self.assertEqual(data["changes"]["gradient_norm"]["first"], 52337)
        self.assertEqual([v["entries"] for v in data["probes"]], [0, 267, 418, 56, 757])
        self.assertEqual(data["probes"][0]["norms"][0], data["probes"][0]["norms"][1])
        self.assertEqual(data["probes"][0]["by_tensor"], {})
        self.assertEqual(data["positions"], 0)

    def test_reject_changed_counts_truncation_and_false_exact_replay(self):
        from copy import deepcopy
        from scripts import iii_compositional_recovery as audit

        for key in ("intervals", "summary", "probes", "actual", "positions", "journal"):
            d = deepcopy(self.article["data"])
            if key == "summary":
                d[key]["exact"] = 381
            elif key == "intervals":
                d[key][0]["last"] -= 1
            elif key == "probes":
                d[key][1]["entries"] = 0
            elif key == "actual":
                d[key]["fields"]["n"] += 1
            elif key == "journal":
                d[key] = d["chain"]
            else:
                d[key] = 381
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(d, self.article["accounting"])

    def test_admission_revision_and_durations(self):
        from copy import deepcopy

        t = self.article["accounting"]
        self.assertEqual(report.executable(474), (report.WINDOW, report.REVISION, report.SOURCE))
        self.assertEqual(
            report.executable(475),
            (self.article["window"], self.article["revision"], self.article["source"]),
        )
        for what in ("source", "window", "reserve", "maximum"):
            bad = deepcopy(t)
            job = bad["attempts"][-1]
            job[what] = bad["attempts"][1][what]
            with self.subTest(field=what), self.assertRaises(ValueError):
                report.verify_accounting(bad, "train")
                from scripts import iii_compositional_recovery as audit

                audit.verify(self.article["data"], bad)

    def test_early_report_matches_the_paired_screens(self):
        d = self.article["data"]["interim"]
        doc = (report.FIGURES.parent / "iii" / "COMPOSITIONAL_TRAINING.md").read_text()
        for s in d["periodic"]:
            old = health.nearest(health.historical(), s["update"])
            for label, v in (("III.2", old), ("III.3", s)):
                self.assertIn(
                    f"| {label} at {v['update']:,} | {v['clean']} | {v['false']} | {v['calls']} | {v['joint']} | {v['exact']} |",
                    doc,
                )
        for name, windows in d["early"].items():
            self.assertIn(f"{windows[-1]['natural']['mean']:.5f}", doc)
            if name == "candidate":
                for k in ("opcode", "routing"):
                    for part in windows[:2]:
                        self.assertIn(f"{part[k]['mean']:.5f}", doc)
        last = d["periodic"][-1]
        self.assertEqual((last["false"], last["clean"], last["joint"]), (4, 9, 14))
        self.assertEqual(last["paired"]["required/register"]["losses"], 2)
        self.assertEqual(
            sum(last["paired"][f"required/{k}"]["gains"] for k in ("records", "reduction")), 2
        )
        self.assertEqual({s.split("/")[0] for s in last["false_cases"]}, {"time"})

    def test_documented_loss_and_norm_differences(self):
        from collections import Counter

        d = self.article["data"]
        doc = (report.FIGURES.parent / "iii" / "COMPOSITIONAL_TRAINING.md").read_text()
        groups = Counter()
        for pair in d["probes"]:
            groups.update(pair["groups"])
            self.assertEqual(pair["norms"][0], pair["norms"][1])
        self.assertEqual(dict(groups), dict(embedding=1480, refiner=6, selector=12))
        for k, label in (("text", "Text"), ("event", "Procedural")):
            a = d["summary"]["streams"][k]
            loss = a["loss"]
            self.assertEqual(a["clip_switches"], 0)
            self.assertIn(
                f"| {label} | {a['n']} | {loss['before']:.6f} | {loss['after']:.6f} | "
                f"{loss['mean_absolute']:.6f} | {loss['maximum']:.6f} |",
                doc,
            )
        self.assertIn(d["checkpoint"], doc)
        self.assertIn(f"{self.article['accounting']['attempts'][-1]['seconds']:.3f}", doc)
        self.assertIn(str(d["next"]["loss"]), doc)
        self.assertIn("iii-compositional-recovery.svg", doc)

    def test_first_windows_and_loss_on_saved_path(self):
        doc = (report.FIGURES.parent / "iii" / "COMPOSITIONAL_TRAINING.md").read_text()
        d = self.article["data"]
        windows = d["interim"]["early"]
        for key, label in (
            ("opcode", "Opcode and halt"),
            ("left", "Left address"),
            ("right", "Right address"),
            ("routing", "Routing"),
            ("direct", "Direct tokens"),
            ("returned", "Returned tokens"),
            ("termination", "Termination"),
        ):
            a, b = (w[key] for w in windows["candidate"][:2])
            p, q = (w[key] for w in windows["previous"][:2])
            self.assertIn(
                f"| {label} | {a['n']:,} | {b['n']:,} | {a['mean']:.5f} | {b['mean']:.5f} | "
                f"{b['mean'] / a['mean'] - 1:+.1%} | {q['mean'] / p['mean'] - 1:+.1%} |",
                doc,
            )
        x = windows["candidate"][-1]["natural"]
        original, replacement = (d[k]["natural"] for k in ("original", "actual"))
        self.assertEqual(original["n"], replacement["n"])
        self.assertEqual(replacement["n"], 343 * 4096)
        mean = (x["nll"] - original["nll"] + replacement["nll"]) / x["n"]
        self.assertIn(f"{mean:.5f} on III.3", doc)


class PowerInterval(TestCase):
    def test_unique_volatile_suffix(self):
        a = rebuild.POWER
        record = report.public("progress")
        stop = next(row for row in record["stops"] if row["id"] == a.stop)
        first = report.public("recovery")
        self.assertEqual(stop["start"], rebuild.APPLIED)
        self.assertEqual(stop["restored"], first["data"]["checkpoint"])
        self.assertEqual(stop["window"], first["window"])
        self.assertEqual(stop["evidence"], rebuild.POWER_FAILURES[0])
        self.assertEqual(stop["fault"], "AC disconnected")
        self.assertEqual(a.previous, first["window"])
        self.assertEqual((a.saved, a.applied), (stop["durable"], stop["applied"]))
        self.assertGreater(a.saved, rebuild.PRESSURE.applied)
        self.assertEqual(a.probes, ())
        self.assertEqual(a.replay, a.stop + 1)
        self.assertNotEqual(a.work, rebuild.WORK)
        self.assertNotEqual(a.boundary, rebuild.BOUNDARY)
        start = position(a.saved)
        end = position(a.applied)
        self.assertEqual(end.event_steps - start.event_steps, a.events)
        self.assertEqual(end.text_steps - start.text_steps, 534)
        self.assertEqual(end.event_steps - start.event_steps, 59)
        self.assertEqual(end.text_steps * 4096, 202100736)
        self.assertTrue(all(s["update"] < a.saved for s in stop["periodic"]))
        for r in record["stops"]:
            with self.assertRaises(PermissionError):
                rebuild.scope(r, (), a)

    def test_preceding_decisions_cannot_reconstruct_the_power_stop(self):
        for row in report.public("recovery")["accounting"]["attempts"]:
            self.assertLess(row["id"], rebuild.POWER.stop)
            self.assertNotIn(row["evidence"], rebuild.POWER_FAILURES)
            self.assertNotEqual(row["prior"], rebuild.POWER_PREFIX)
        for record in report.public("progress")["observations"]:
            self.assertLess(record["applied"], rebuild.POWER.applied)
            self.assertNotEqual(record["checkpoint"], rebuild.POWER.boundary)
