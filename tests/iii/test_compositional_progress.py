"""Recount every dated status observation against the production cursor."""

from copy import deepcopy
from unittest import TestCase

from scripts import iii_compositional_progress as status
from scripts import iii_compositional_report as report
from scripts.deliberation import spec
from tests.iii.test_compositional_report import resign


class Observations(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = report.public("progress")

    def test_production_cursor_and_first_save(self):
        seen = self.series["observations"]
        q = report.public("qualification")
        self.assertEqual(seen[0]["ledger"], q["accounting"]["tail"] + 1)
        self.assertEqual(seen[0]["start"], q["data"]["through"])
        self.assertEqual(seen[0]["durable"], seen[0]["start"] + 1)
        self.assertEqual(seen[0]["blocks"], 0)
        self.assertIsNone(seen[0]["rate"])
        self.assertEqual(seen[1]["blocks"], 1)
        self.assertGreater(seen[1]["rate"], 0)
        cfg = spec.config()
        cursor = spec.START
        wanted = {r[k] for r in seen for k in ("applied", "durable")}
        for update in range(spec.BASE + 1, max(wanted) + 1):
            cursor = cursor.applied(cfg)
            if update in wanted:
                self.assertEqual(cursor, status.position(update))
                self.assertEqual(cursor.text_steps * 4096, status.targets(update))

    def test_uncovered_or_duplicated_observation(self):
        for field in ("durable", "natural", "saved_natural", "blocks", "deadline"):
            r = deepcopy(self.series["observations"][1])
            r[field] += 1
            with self.assertRaises(ValueError):
                status.verify(resign(r))
        v = deepcopy(self.series)
        v["observations"].append(v["observations"][-1])
        with self.assertRaises(ValueError):
            status.verify_series(resign(v))

    def test_first_rotation_and_blocks(self):
        rows = self.series["observations"]
        page = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for i, row in enumerate(rows[1:4], 1):
            self.assertEqual(i, row["blocks"])
            end = spec.BASE + 400 * i
            self.assertIn(f"| {end - 399:,}–{end:,} | {i} | {row['rate']:,.2f} |", page)
        r = rows[3]
        self.assertGreater(r["durable"], rows[2]["durable"])
        self.assertEqual(r["applied"] - r["durable"], 49)
        self.assertEqual(r["natural"] - r["saved_natural"], 44 * 4096)
        for n in (
            r["applied"],
            r["durable"],
            r["natural"],
            r["saved_natural"],
            r["memory"]["peak"],
        ):
            self.assertIn(f"{n:,}", page)

    def test_published_first_block(self):
        z = self.series["observations"][1]
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for key in ("reference", "rate"):
            self.assertIn(f"{z[key]:,.2f}", doc)
        for key in ("durable", "applied", "saved_natural", "natural"):
            self.assertIn(f"{z[key]:,}", doc)
        v = deepcopy(z)
        v["rate"] = None
        with self.assertRaises(ValueError):
            status.verify(resign(v))

    def test_stops_bind_the_same_suffix(self):
        first, second = self.series["stops"][:2]
        self.assertEqual(first["id"], 471)
        self.assertEqual(second["id"], 472)
        self.assertEqual(first["applied"], 52688)
        self.assertEqual(first["durable"], 52307)
        self.assertEqual(first["pending"], 381)
        self.assertEqual(first["restored"], report.public("qualification")["data"]["checkpoint"])
        self.assertEqual(first["checkpoint"], second["restored"])
        self.assertEqual(first["continuity"], second["continuity"])
        self.assertEqual(first["tail_digest"], second["tail_digest"])
        self.assertEqual(second["serialized"], [])
        self.assertEqual(status.targets(first["applied"]), 196100096)
        a, b = [status.position(first[k]) for k in ("applied", "durable")]
        self.assertEqual(a.text_steps - b.text_steps, 343)
        self.assertEqual(a.event_steps - b.event_steps, 38)
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for row in (first, second):
            self.assertEqual(row["error"], "LimitExceeded")
            self.assertTrue(row["ac"])
            self.assertEqual(row["thermal"], 0)
            self.assertGreaterEqual(row["minimum_free_percent"], 15)
            self.assertGreater(min(row["last_two_swap_mib"]) - row["first_swap_mib"], 1024)
            self.assertIn(
                f"| {row['id']} | {row['seconds']:,.3f} | {row['applied']:,} | "
                f"{row['durable']:,} | {row['first_swap_mib']:,.2f} | "
                f"{row['max_swap_mib']:,.2f} | {row['samples']} |",
                doc,
            )

    def test_reject_changed_head_and_duplicated_recovery_ticket(self):
        for key in ("checkpoint", "continuity", "restored", "tail_digest", "decision"):
            record = deepcopy(self.series)
            a, b = record["stops"][:2]
            b[key] = a["decision"] if key == "decision" else a["evidence"]
            with self.assertRaises(ValueError):
                status.verify_series(resign(record))
        for key in ("applied", "pending", "start", "max_swap_mib"):
            record = deepcopy(self.series)
            record["stops"][1][key] += 1
            with self.assertRaises(ValueError):
                status.verify_series(resign(record))

    def test_same_process_and_new_decision(self):
        recovery = report.public("recovery")["accounting"]
        post = recovery["tail"] + 1
        rows = self.series["observations"]
        indices = [i for i, row in enumerate(rows) if row["ledger"] == post]
        first, second = indices[:2]
        head = recovery["attempts"][-1]
        self.assertEqual(rows[first]["durable"], head["durable"] + 1)
        self.assertEqual(rows[first]["checkpoint"], rows[second]["checkpoint"])
        self.assertEqual(rows[first]["decision"], rows[second]["decision"])
        self.assertNotEqual(rows[first]["checkpoint"], head["checkpoint"])
        self.assertNotEqual(rows[first]["decision"], head["decision"])
        for i, key, value in (
            (first, "start", head["durable"] - 1),
            (first, "decision", head["decision"]),
            (second, "checkpoint", rows[0]["checkpoint"]),
            (second, "decision", rows[0]["decision"]),
            (second, "elapsed", rows[first]["elapsed"]),
            (second, "row_seconds", rows[second]["row_seconds"] - 1),
        ):
            with self.subTest(key=key, value=value):
                v = deepcopy(self.series)
                v["observations"][i] = resign(dict(rows[i], **{key: value}))
                with self.assertRaises(ValueError):
                    status.verify_series(resign(v))

    def test_speed_on_both_sides_of_the_interruption(self):
        observed = {v["blocks"]: v for v in self.series["observations"]}
        stop = self.series["stops"][0]["applied"]
        page = (report.FIGURES.parent / "iii/PERFORMANCE.md").read_text()
        for i in (8, 9, 10):
            row = observed[i]
            end = spec.BASE + 400 * i
            post = min(400, max(0, end - stop))
            self.assertEqual(post, {8: 0, 9: 73, 10: 400}[i])
            ratio = row["rate"] / row["reference"]
            self.assertIn(
                f"| {i} | {end - 399:,}–{end:,} | {400 - post} | {post} | "
                f"{row['rate']:,.2f} | {ratio:.2%} |",
                page,
            )

    def test_power_stop_and_preceding_screen(self):
        from scripts import iii_compositional_health as health

        record = next(r for r in self.series["stops"] if r["id"] == 476)
        self.assertEqual(record["fault"], "AC disconnected")
        self.assertEqual(record["pending"], 593)
        self.assertEqual((record["applied"], record["durable"]), (54315, 53722))
        self.assertEqual([p[0] for p in record["serialized"]], [52689, 53722])
        self.assertEqual(record["restored"], report.public("recovery")["data"]["checkpoint"])
        a, b = (status.position(record[k]) for k in ("applied", "durable"))
        self.assertEqual((a.text_steps - b.text_steps, a.event_steps - b.event_steps), (534, 59))
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        self.assertIn(f"{record['seconds']:,.3f} seconds", doc)
        for k in ("durable", "applied"):
            self.assertIn(f"{status.targets(record[k]):,}", doc)
        (recent,) = record["periodic"]
        self.assertLess(recent["update"], record["durable"])
        self.assertEqual(recent["paired"]["required/register"]["after"], 4)
        self.assertEqual(recent["false"], 0)
        old = health.nearest(health.historical(), recent["update"])
        for label, s in (("III.2", old), ("III.3", recent)):
            self.assertIn(
                f"| {label} at {s['update']:,} | {s['clean']} | {s['false']} | {s['calls']} | "
                f"{s['joint']} | {s['exact']} | {s['pooled']:.6f} | {s['python']:.6f} |",
                doc,
            )
        for k in ("python", "pooled"):
            self.assertIn(f"{abs(recent[k] / old[k] - 1):.2%}", doc)
        with self.assertRaises(ValueError):
            bad = deepcopy(self.series)
            bad["stops"][2]["periodic"][0]["false"] += 1
            status.verify_series(resign(bad))

    def test_interrupted_reconstruction_preserves_scope_and_battery_observation(self):
        r = next(t for t in self.series["stops"] if t["id"] == 478)
        q = next(t for t in self.series["stops"] if t["id"] == 476)
        self.assertTrue(r["ac"])
        a = r["abandoned"]
        self.assertIs(a["on_ac"], False)
        self.assertEqual((a["positions"], a["through"], a["count"]), (0, 54127, 405))
        self.assertEqual((a["exact"], a["first_difference"]), (84, 53807))
        self.assertEqual(a["streams"], dict(text=364, event=41))
        self.assertEqual(r["pending"], 593)
        self.assertEqual(r["checkpoint"], q["checkpoint"])
        self.assertEqual(a["changes"]["loss"], 320)
        self.assertEqual(a["changes"]["gradient_norm"], 321)
        doc = (report.FIGURES.parent / "iii/COMPOSITIONAL_TRAINING.md").read_text()
        for seconds in (r["seconds"], a["synchronized"]):
            self.assertIn(f"{seconds:,.3f}", doc)
        for key, wrong in (
            ("on_ac", True),
            ("positions", 405),
            ("count", 593),
            ("through", 54315),
            ("work", r["schedule"]),
            ("exact", 405),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(self.series)
                t = next(t for t in bad["stops"] if t["id"] == 478)
                t["abandoned"][key] = wrong
                status.verify_series(resign(bad))

    def test_training_after_the_portable_amendment(self):
        rows = self.series["observations"]
        old = next(r for r in rows if r["ledger"] == report.LAST_AC_TICKET)
        new = next(r for r in rows if r["ledger"] > report.LAST_PORTABLE_TICKET)
        self.assertEqual(old["start"], report.public("power")["data"]["through"])
        self.assertEqual((old["durable"], new["start"], new["durable"]), (54316, 54472, 54473))
        self.assertEqual(new["revision"], report.DEVICE_REVISION)
        self.assertNotEqual(new["decision"], old["decision"])
        self.assertGreater(new["natural"], new["saved_natural"])
        self.assertEqual(new["saved_natural"], status.targets(new["start"]) + 4096)
        for key in ("window", "revision"):
            with self.subTest(key), self.assertRaises(ValueError):
                status.verify(resign(dict(new, **{key: old[key]})))
        for record, flag in ((old, False), (new, 1)):
            resources = dict(record["resources"], on_ac=flag)
            with self.assertRaises(ValueError):
                status.verify(resign(dict(record, resources=resources)))
