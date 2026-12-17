"""Prospective elementary continuation. No enrollment and no private model in the tests."""

from datetime import UTC, datetime
import os
from unittest import TestCase, skipUnless

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import exclusive
from cahokia.iii.artifacts import check, sign, write_json, FLOOR, PROJECT_BYTES, RESERVE
from cahokia.iii.config import fingerprint
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.schedule import Cursor
from scripts.confluence_next import recipe
from scripts.retention import (
    custody,
    curriculum,
    extended_storage as disk,
    extension as ext,
    result,
    development as dev,
)
from tests.iii.support import public_home, tokenizer


class Extension(TestCase):
    def test_inactive_home_and_prior_authority(self):
        with public_home() as home:
            self.assertFalse(ext.status()["registered"])
            self.assertNotEqual(ext.folder(), custody.folder())
            self.assertNotEqual(ext.folder(), custody.home())
            with self.assertRaises(PermissionError):
                ext.preflight("inspect")
            with self.assertRaises(FileNotFoundError):
                ext.proposal("train", None, False)
            self.assertFalse(ext.folder().exists())
            with exclusive(home / "compute.lock"):
                with self.assertRaisesRegex(RuntimeError, "already held"):
                    ext.proposal("train", None, False)
            # Even a perfectly valid historical object cannot open this manager.
            write_json(ext.folder() / "window.json", custody.WINDOW)
            with self.assertRaises(ValueError):
                ext.read_window()

    def test_authority_binds_source_schedule_and_start_once(self):
        src = custody.sources()
        data = dev.publication(result.NAME)
        rev = data["receipt"]["revision"]
        t = custody.DEADLINE + 100
        spec = check(ext.authority(t, rev, src))
        self.assertNotEqual(spec["identity"], custody.WINDOW["identity"])
        self.assertEqual(spec["last"], ext.END)
        self.assertEqual(spec["first"], ext.START + 1)
        self.assertEqual(set(spec["jobs"]), {"train", "review"})
        self.assertFalse(spec["composition"])
        self.assertEqual((spec["deadline"] - spec["start"], spec["active"]), (64800, 57600))
        self.assertEqual(spec["handoff"], ext.handoff()["identity"])
        for key in [
            "retention/extension.py",
            "retention/extended_worker.py",
            "retention/extended_storage.py",
            "retention/curriculum.py",
            "retention/runway.py",
        ]:
            self.assertIn(key, src)
            self.assertNotEqual(
                ext.authority(t, rev, src | {key: "0" * 64})["identity"], spec["identity"]
            )
        self.assertNotEqual(ext.authority(t + 1, rev, src)["identity"], spec["identity"])
        with self.assertRaises(ValueError):
            check(dict(spec, active=spec["active"] + 1))

    def test_slices_pause_and_uncovered_tail(self):
        data = ext.handoff()
        self.assertEqual(ext.START, data["update"])
        self.assertEqual(ext.END, data["projection"]["update"])
        slices = data["prepared"]["slices"]
        for sl in slices:
            for start in (sl["start"], sl["start"] + 723, sl["end"] - 1):
                p = dict(applied=start, durable=start, tail=[])
                self.assertEqual(ext.horizon("train", p, slices), sl["end"])
                with self.assertRaises(PermissionError):
                    ext.horizon("review", p, slices)
        p = dict(applied=ext.END, durable=ext.END - 1, tail=["uncovered"])
        self.assertEqual(ext.horizon("train", p, slices), ext.END)
        with self.assertRaises(PermissionError):
            ext.horizon("review", p, slices)
        with self.assertRaises(ValueError):
            ext.horizon("train", dict(p, tail=[]), slices)
        q = dict(p, durable=ext.END, tail=[])
        self.assertEqual(ext.horizon("review", q, slices), ext.END)
        for name in ("train", "promote"):
            with self.assertRaises(PermissionError):
                ext.horizon(name, q, slices)

    def test_elapsed_active_and_recovery_reserve(self):
        t = custody.DEADLINE + 100

        def iso(d):
            return datetime.fromtimestamp(t + d, UTC).isoformat()

        w = ext.authority(t, "test", {})
        first = dict(id=446, start_utc=iso(2), finish_utc=iso(202), seconds=200)
        last = dict(id=447, start_utc=iso(220), finish_utc=None, seconds=100)
        rows = [first, last]
        n = ext.ACTIVE - 315
        self.assertEqual(ext.account(rows, w, t + 320, n)["left"], n)
        with self.assertRaises(TimeoutError):
            ext.account(rows, w, t + 320, n, 1)
        with self.assertRaises(TimeoutError):
            ext.account(rows, w, w["deadline"] - 300, 120, 120)
        self.assertEqual(
            ext.account([first, dict(last, finish_utc=iso(340), seconds=115)], w, t + 350)["left"],
            n,
        )
        for bad in (
            dict(id=446),
            dict(seconds=-1),
            dict(seconds=float("inf")),
            dict(start_utc=iso(-1)),
        ):
            with self.assertRaises(ValueError):
                ext.account([first, last | bad], w, t + 320)
        with self.assertRaises(ValueError):
            ext.account([*rows, dict(first, id=448)], w, t + 320)

    def test_rotation_and_physical_room(self):
        with public_home():
            growth, prod, pin, serial = disk.reserves(ext.folder())
        self.assertEqual(growth, 2 * serial)
        self.assertEqual(pin, serial)
        self.assertEqual(disk.MAXIMUM, 48285996544)
        needed = growth + prod + pin + serial + disk.OVERHEAD + RESERVE
        used = disk.MAXIMUM - needed
        usage = dict(
            project_allocated_bytes=used,
            project_cap_bytes=PROJECT_BYTES,
            additional_peak_bytes=RESERVE,
            free_space_floor_bytes=FLOOR,
            available_bytes=FLOOR + needed,
        )

        def check_space(data, cap=disk.MAXIMUM):
            return disk.projection(data, growth, prod, pin, serial, cap)

        allocation = check_space(usage)
        self.assertEqual(allocation["reserved_ceiling"], disk.MAXIMUM)
        self.assertEqual(allocation["physical_floor"], 15 << 30)
        self.assertEqual(allocation["temporary"], 2 << 30)
        self.assertEqual(
            check_space(dict(usage, project_allocated_bytes=0))["reserved_ceiling"], PROJECT_BYTES
        )
        with self.assertRaises(LimitExceeded):
            check_space(usage, PROJECT_BYTES + (4 << 30))
        with self.assertRaises(LimitExceeded):
            check_space(dict(usage, project_allocated_bytes=used + 1))
        with self.assertRaises(LimitExceeded):
            check_space(dict(usage, available_bytes=FLOOR + needed - 1))
        with self.assertRaises(ValueError):
            check_space(usage, disk.MAXIMUM + 1)

    def test_reject_redirected_or_mutated_header(self):
        with public_home() as home:
            path = ext.folder()
            path.parent.mkdir(parents=True)
            path.symlink_to(home)
            with self.assertRaises(ValueError):
                ext.folder()
            path.unlink()
            header = sign(dict(ledger=446, decision=custody.WINDOW["identity"]))
            write_json(path / "tickets" / "446.json", dict(header, ledger=447))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                ext.ticket(446)

    @skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "MLX CPU event path")
    def test_first_new_event_uses_inherited_index(self):
        from cahokia.iii.checks import cpu_check

        with public_home(), cpu_check():
            from scripts.retention.extended_worker import prepared_event

            h = ext.handoff()
            cfg = recipe.config()
            cursor = Cursor(**h["cursor"])
            for _ in range(3):
                self.assertEqual(cursor.next(cfg)[0], "text")
                cursor = cursor.applied(cfg)
            self.assertEqual(cursor.next(cfg), ("event", 1253, 2))
            tok, engine = tokenizer(), DecimalEngine()
            batch = curriculum.examples(cfg, tok, engine, 1253, set(), set())
            counts = dict(batch.exposure())
            prepared = dict(summary=dict(start=h["cursor"]), events=[fingerprint(counts)])

            def work(idx, d):
                return prepared_event(cfg, tok, engine, idx, d, set(), set(), prepared)

            w = work(1253, 2)
            self.assertEqual(
                (w.stream, w.depth, w.identity, w.counts), ("event", 2, batch.identity, counts)
            )
            self.assertEqual(w.counts["rows"], 16)
            for args in ((0, 2), (1252, 2), (1254, 2), (1253, 1)):
                with self.assertRaises(ValueError):
                    work(*args)
            prepared["events"][0] = fingerprint(dict(counts, rows=15))
            with self.assertRaises(ValueError):
                work(1253, 2)
