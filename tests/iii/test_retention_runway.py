"""Keep the prior releases replayable and the new material strictly prospective."""

from collections import Counter
from unittest import TestCase

from cahokia.iii.artifacts import check
from cahokia.iii.accounting import exclusive
from cahokia.iii.admission import run_path
from tests.iii.support import public_home
from scripts.retention import manager
from cahokia.iii.schedule import Cursor
from scripts.retention import amendment as change, book, custody, curriculum, runway, trajectory
from scripts.retention.report import FIGURES, NAME, read_json, verify


class Preparation(TestCase):
    def test_source_and_order(self):
        frozen = dict(
            source=change.ORIGINAL,
            protocol=custody.protocol(),
            manifest="e" * 64,
            scripts={k: v for k, (v, _) in change.CHANGES.items()},
        )
        chain = {
            "432": change.FAILURE,
            "433": change.reproducibility.FAILED,
            "434": change.reproducibility.DIAGNOSTIC,
        }
        current = custody.sources()
        old = current | change.FOLLOWUP
        old.pop("retention/runway.py")
        before = check(change.verify_transition(frozen, old, chain))
        after = check(change.verify_transition(frozen, current, chain))
        registered = check(change.verify_transition(frozen, current | change.PREPARATION, chain))
        self.assertNotIn("archived", registered)
        self.assertEqual(after["preparation_sources"], change.PREPARATION)
        self.assertEqual(after["archived"], change.ARCHIVE)
        self.assertEqual(registered["preparation"], after["preparation"])
        self.assertNotIn("preparation", before)
        self.assertEqual(after["preparation"], change.RUNWAY)
        self.assertEqual(after["observer_sources"], change.FOLLOWUP)
        self.assertEqual(before["observer"], after["observer"])
        for key in [*change.PREPARATION, "retention/runway.py", "retention/worker.py"]:
            with self.assertRaises(ValueError):
                change.verify_transition(frozen, current | {key: "0" * 64}, chain)
        with self.assertRaises(ValueError):
            change.verify_transition(frozen, current | change.FOLLOWUP, chain)
        self.assertNotIn("runway", book.TRAIN)
        ready = {"probe-control", "transfer-control"}
        spec = book.require("runway", ready)
        self.assertEqual(spec.phase, "iii-confluence-analysis")
        self.assertGreaterEqual(spec.reserve, book.JOBS["verify"].cap)
        for jobs in (ready - {"probe-control"}, ready | {"runway"}, ready | {"verify"}):
            with self.assertRaises(PermissionError):
                book.require("runway", jobs)

    def test_historical_report_rejects_active_compute_or_missing_history(self):
        with public_home() as home, exclusive(run_path() / "run.lock"):
            with (
                exclusive(home / "compute.lock"),
                self.assertRaisesRegex(RuntimeError, "already held"),
            ):
                manager.historical_report()
            with self.assertRaisesRegex(PermissionError, "missing ledger"):
                manager.historical_report()

    def test_full_continuation_order(self):
        record = verify(read_json(FIGURES / (NAME + ".json")))
        start = Cursor(**record["cursor"])
        total = record["inputs"]["targets"]
        plan = trajectory.band_projection()
        self.assertEqual((plan["steps"], plan["natural"], plan["events"]), (35586, 32027, 3559))
        # Check indices only. The private schedule binds the actual batch identities.
        ids = list(range(plan["steps"]))
        v = runway.coordinates(start, total, ids)
        self.assertEqual(sum(v["streams"].values()), len(ids))
        self.assertEqual([z["end"] for z in v["slices"]], [52783, 64783, 76369])
        self.assertEqual(v["slices"][-1]["cursor"], v["end"])
        self.assertEqual(v["end"]["text_steps"] * 4096, plan["targets"])
        self.assertEqual(v["end"]["event_steps"], 7164)
        self.assertEqual(start.event_steps - start.start_event, 1253)
        counts = Counter(f for j in range(1253, 4812) for f, _ in curriculum.placements(j))
        self.assertEqual(sum(counts.values()) * 4, 56944)
        self.assertEqual(set(counts), set(curriculum.MIX))
        with self.assertRaises(ValueError):
            runway.coordinates(start, total, ids[:12000])
        with self.assertRaises(ValueError):
            runway.coordinates(start, total, ids + [len(ids)])
