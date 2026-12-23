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
