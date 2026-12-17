"""Public release boundaries, actual grouped events and historical aggregate identities."""

from collections import Counter, defaultdict
from datetime import UTC, datetime
from unittest import TestCase

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import exclusive
from cahokia.iii.artifacts import check, write_json, PROJECT_BYTES, RESERVE, FLOOR
from cahokia.iii.limits import LimitExceeded
from scripts.binding import release as r, storage, custody as c, material, curriculum
from scripts.binding.__main__ import status
from scripts.confluence_next.recipe import config
from scripts.retention import development as dev, extension, material as old, curriculum as control
from tests.iii.support import public_home, tokenizer


class BindingRelease(TestCase):
    def test_registration_and_exclusion(self):
        with public_home() as home:
            self.assertFalse(status()["registered"])
            self.assertFalse(c.folder().exists())
            self.assertNotIn(c.folder(), [extension.folder(), c.prior.folder()])
            with self.assertRaises(PermissionError):
                r.preflight("inspect")
            with self.assertRaises(FileNotFoundError):
                r.proposal("seal")
            with exclusive(home / "compute.lock"):
                with self.assertRaisesRegex(RuntimeError, "already held"):
                    r.proposal("seal")
            old_window = extension.authority(
                c.report.UTC_START, c.report.REVISION, c.prior.sources()
            )
            write_json(c.folder() / "window.json", old_window)
            with self.assertRaises(ValueError):
                r.read_window(pinned=False)

    def test_only_new_authority(self):
        w = check(r.authority(r.RECEIVED, c.ORIGIN))
        self.assertEqual(w["active"], 64800)
        self.assertEqual(w["deadline"] - w["start"], 86400)
        self.assertEqual((w["tail"], w["updates"], w["endpoint"]), (449, 35586, 76369))
        self.assertEqual(w["parent"], extension.handoff()["endpoint"])
        self.assertNotEqual(w["parent"], c.prior.CONTROL)
        self.assertEqual(development()["checkpoint"], w["control"])
        self.assertEqual(w["natural"], dev.publication("iii-extension-training")["natural"])
        self.assertIn("scripts/binding/worker.py", w["source"]["files"])
        self.assertFalse(w["composition"])
        for k, v in (("parent", c.prior.CONTROL), ("natural", w["order"]), ("active", 64801)):
            with self.assertRaises(ValueError):
                check(w | {k: v})
        with self.assertRaises(ValueError):
            r.authority(r.RECEIVED + 1, c.ORIGIN)
        with self.assertRaises(ValueError):
            r.authority(r.RECEIVED - 1, c.ORIGIN)

    def test_time_and_abandonment(self):
        begin = datetime.fromtimestamp(r.RECEIVED, UTC).isoformat()
        row = dict(start_utc=begin, finish_utc=None, id=450, seconds=23.5)
        self.assertEqual(r.account([row], r.RECEIVED + 30)["left"], 64800 - 38.5)
        with self.assertRaises(ValueError):
            r.account([dict(row, id=451)], r.RECEIVED)
        with self.assertRaises(TimeoutError):
            r.account([row], r.RECEIVED + 30, 60000, 4800)
        with self.assertRaises(TimeoutError):
            r.account([], r.DEADLINE - 10000, 2000, 8400)
        self.assertEqual(r.account([], r.RECEIVED, 18000, 8400)["left"], 64800)

    def test_equal_endpoint_never_implies_control_ancestry(self):
        h = extension.handoff()
        p = dict(
            identity=h["endpoint"],
            lineage=h["lineage"],
            update=h["update"],
            next=h["next"],
            progress=dict(exposure=dict(natural=h["cursor"]["text_steps"] * 4096)),
        )
        z = development()
        ctrl = dict(identity=z["checkpoint"], lineage=z["run"], parent=z["previous"], update=76369)
        c.anchors(p, ctrl)
        for invalid in (dict(p, identity=c.prior.CONTROL), ctrl, dict(p, update=40784)):
            with self.assertRaises(ValueError):
                c.anchors(invalid, ctrl)

    def test_step_alignment(self):
        w = extension.handoff()["next"]["work"]
        first = dict(work=w, stream="text", update=40784, lr_fraction=1.0)
        self.assertFalse(material.order_changes([w], [first]))
        with self.assertRaisesRegex(ValueError, "natural"):
            material.order_changes([development()["next"]["work"]], [first])
        with self.assertRaises(ValueError):
            material.order_changes([w], [dict(first, update=40785)])
        with self.assertRaises(ValueError):
            material.order_changes([w], [])

    def test_monotonic_stage(self):
        done = {}

        def at(k):
            return r.next_job(done, dict(durable=k))

        self.assertEqual(at(r.START), "seal")
        done["seal"] = 450
        self.assertEqual(at(r.COVER - 1), "qualify")
        self.assertEqual(at(r.COVER), "train")
        self.assertEqual(at(52783), "train")
        self.assertEqual(at(64783), "train")
        self.assertEqual(at(76368), "train")
        self.assertEqual(r.next_job(done, dict(durable=76368), c.PREVIOUS), "repair")
        for op in r.POST:
            self.assertEqual(at(r.END), op)
            done[op] = True
        self.assertIsNone(at(r.END))
        with self.assertRaises(ValueError):
            extension.horizon(
                "train",
                dict(durable=r.COVER, applied=r.COVER + 1, tail=[]),
                extension.handoff()["prepared"]["slices"],
            )

    def test_reserves(self):
        raw = development()["storage"]
        costs = [raw[k] for k in ("active_growth", "production", "future_pin", "serialization")]
        use = dict(
            project_cap_bytes=PROJECT_BYTES,
            project_allocated_bytes=PROJECT_BYTES,
            free_space_floor_bytes=FLOOR,
            additional_peak_bytes=RESERVE,
            available_bytes=FLOOR + storage.MAXIMUM,
        )
        space = storage.projection(use, *costs)
        self.assertLessEqual(space["reserved_ceiling"], PROJECT_BYTES + 10 * 2**30)
        self.assertEqual(storage.MAXIMUM, 52580963840)
        peak = sum(costs) + RESERVE + space["evidence"]
        self.assertLess(space["reserved_ceiling"] - PROJECT_BYTES - peak, storage.MIB)
        for v in (
            dict(use, available_bytes=FLOOR + peak - 1),
            dict(use, project_allocated_bytes=storage.MAXIMUM),
        ):
            with self.assertRaises(LimitExceeded):
                storage.projection(v, *costs)

    def test_real_supervision_boundary(self):
        with public_home():
            cfg = config()
            tok, engine = tokenizer(), DecimalEngine()
            stream = curriculum.Stream(cfg, tok, engine, dict(blocked=[], forbidden=[]))
            coverage = defaultdict(Counter)
            audit = old.Audit()
            pending = defaultdict(dict)
            for i in range(1248, 1296):
                if i == 1253:
                    self.assertEqual(audit.partial["rows"], 80)
                if i < 1253:
                    batch = control.examples(cfg, tok, engine, i, set(), set())
                else:
                    batch = stream.batch(i)
                    material.realize(stream, batch, i, pending, coverage)
                audit.add(cfg, tok, engine, batch, i, set(), set())
            self.assertEqual(audit.counts["rows"], 48 * 16)
            self.assertFalse(audit.partial)
            self.assertGreater(coverage["records"]["matched_displays"], 0)


def development():
    return check(dev.publication("iii-extension-result"), c.RESULT)
