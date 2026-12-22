"""Prospective authority, historical receipts and the immutable III.2 baseline."""

from datetime import datetime, UTC
from unittest import TestCase

from cahokia.iii.artifacts import check, read_json
from scripts.compositional import policy as p, custody
from scripts.deliberation import spec


class Policy(TestCase):
    def test_closed_reference(self):
        folder = custody.ROOT / "docs/figures"
        last = check(
            read_json(folder / "iii-deliberation-result.json"),
            "f214f84dcc60817f19c377647e03811e5f23ffc37be0aec71418b1beeb5364a0",
        )
        disk = check(
            read_json(folder / "iii-deliberation-result-storage.json"),
            "e1ac4a2b3110d80e645bdbd4e864050f7a9b75232d8ae399c983fe0b7c95b477",
        )
        self.assertEqual(last["ledger"]["after"]["digest"], p.PREFIX)
        self.assertEqual(
            (disk["ledger"], disk["origin_pin"], disk["current"]["checkpoint"]),
            (p.PREFIX, p.ORIGIN, p.COMPARATOR),
        )
        self.assertEqual(
            (disk["run"], disk["source_pin"], disk["tail"]), (p.LINEAGE, spec.TRANSITION, p.TAIL)
        )
        self.assertEqual(len(spec.config().model.optimizer_inventory()), 194)
        self.assertEqual(len(spec.config().model.inventory()), 136)
        self.assertEqual(spec.config().model.summary()["parameters"], 82051792)

    def test_clock(self):
        r = check(p.receipt(), "2c813bff610bd7b4dd3d77154ed06615c6895d9af2b2bcb3bb032ede161fbc5e")
        self.assertEqual(
            datetime.fromtimestamp(r["received"], UTC).isoformat(), "2026-12-22T21:02:20+00:00"
        )
        self.assertEqual(
            (r["operator_deadline"] - p.RECEIVED, p.DEADLINE - p.RECEIVED), (108000, 86400)
        )
        self.assertEqual(p.clock([], p.RECEIVED)["left"], 79200)
        self.assertEqual(p.RESERVE, sum(p.JOBS[k].cap for k in p.POST) + 600)
        with self.assertRaises(TimeoutError):
            p.clock([], p.DEADLINE - 200, 120, 0)
        with self.assertRaises(TimeoutError):
            p.clock([], p.RECEIVED, 79200 - p.RESERVE + 1, p.RESERVE)
        with self.assertRaises(PermissionError):
            p.history([])

    def test_exact_slices_and_no_followup(self):
        prefix = read_json(custody.ROOT / "docs/figures/iii-deliberation-result.json")["ledger"][
            "after"
        ]
        done = {}
        position = spec.BASE
        for job, expected in zip(
            (*p.PRE, "train", "train", *p.POST),
            (49161, 49161, 49161, 49289, 62761, 76369, *([76369] * len(p.POST))),
            strict=True,
        ):
            b = dict(applied=position, durable=position, tail=[])
            j = p.JOBS[job]
            self.assertEqual(p.scope(job, j.cap, prefix, done, b), (position, expected))
            with self.assertRaises(PermissionError):
                p.scope(job, j.cap + 1, prefix, done, b)
            with self.assertRaises(PermissionError):
                p.scope(job, j.cap, dict(prefix, other_remaining_seconds=0), done, b)
            if job != "train":
                done[job] = True
            position = expected
        self.assertIsNone(p.next_job(done, b))
        for job in p.JOBS:
            with self.assertRaises(PermissionError):
                p.scope(job, 120, prefix, done, b)
        self.assertEqual(p.next_job({"prepare"}, b, {"ledger": 466}), "repair")
