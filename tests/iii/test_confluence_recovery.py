"""Public accounting and corruption tests. No private state or trained tensors."""

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from cahokia.iii.artifacts import sign
from cahokia.iii.config import Config, fingerprint as digest
from cahokia.iii.manager import Journal
from cahokia.iii.schedule import Cursor
from cahokia.iii.state import Progress, boundary
from scripts.confluence import spec
from scripts.confluence_next import recovery


class Recovery(unittest.TestCase):
    def setUp(self):
        self.cfg = spec.config()
        self.total = 944656384
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name).resolve()
        base = Config.load()
        prod = sign(dict(config=base.identity, targets=self.total))
        self.run = sign(dict(config=self.cfg.identity, targets=self.total))
        # Authored counter geometry at the fork. The I/O test uses the genuine publisher.
        counts = {"natural": 94466048}
        for prefix, n in (("", 2096), ("opening/", 16)):
            for key in ("rows", "routing", "depth/1/binding", "assistant"):
                counts[prefix + key] = 16 * n
        p = Progress(
            cursor=Cursor(text_steps=23063, event_steps=2096),
            qualified=True,
            opening=16,
            initial_loss=1.0,
            exposure=counts,
        )
        self.work = [digest(i) for i in range(spec.END - spec.BASE)]
        state = boundary(
            base,
            prod,
            p,
            parent=digest("previous"),
            decision=digest("auth"),
            ledger=1,
            digests=dict(model=digest("model"), optimizer=digest("optimizer")),
            rates=[0.015, 0.001, 0.001],
            probe=dict(
                work=self.work[0],
                schedule=list(p.scheduled(base, self.total)),
                fraction=1.0,
                loss=3.0,
            ),
            reason="foundation-band",
            chain=digest("origin"),
        )
        self.source = SimpleNamespace(run=prod, state=state)
        self.attempts = {}

    def replay(self, *open_rows):
        return recovery.replay(
            self.path,
            self.cfg,
            self.run,
            self.source,
            self.work,
            self.attempts,
            allow_partial=set(open_rows),
        )

    def admit(self, i, trail):
        plan = sign(
            dict(
                start=trail.progress.update,
                end=spec.BASE + 64,
                run=self.run["identity"],
                boundary=trail.describe(),
                ledger=i,
            )
        )
        self.attempts[i] = plan
        return Journal(self.path, i, trail.describe()["continuity"], plan["identity"])

    def record(self, p):
        stream, _, d = p.scheduled(self.cfg, self.total)
        self.assertEqual(stream, "text")
        return dict(
            update=p.update + 1,
            work=self.work[p.update - spec.BASE],
            lr_fraction=p.fraction(self.cfg, self.total),
            exposure={"natural": 4096},
            depth=d,
            stream=stream,
            loss=3.5,
            gradient_groups={},
            losses={},
            gradient_norm=2.0,
            clip_multiplier=0.5,
            synchronized_seconds=1.0,
            active_seconds=1.25,
            health=None,
        )

    def test_two_abandoned_journals(self):
        trail = self.replay()
        self.assertEqual(trail.describe()["durable"], spec.BASE)
        first = self.admit(2, trail)
        row = self.record(trail.progress)
        first.append(row)
        first.close()
        with self.assertRaises(ValueError):
            self.replay()
        trail = self.replay(2)
        self.assertEqual(trail.describe()["tail"], [first.digest])
        self.assertEqual(trail.progress.update, spec.BASE + 1)
        self.assertEqual(trail.progress.exposure["natural"], 94466048 + 4096)
        recovery.verify_rebuilt(trail.pending[0], row)
        for key in ("loss", "work", "gradient_norm", "depth", "update"):
            with self.assertRaises(ArithmeticError):
                recovery.verify_rebuilt(trail.pending[0], dict(row, **{key: None}))
        other = self.admit(3, trail)
        other.append(self.record(trail.progress))
        other.close()
        released = self.replay(2, 3)
        self.assertEqual(released.describe()["tail"], [first.digest, other.digest])
        self.assertEqual(released.describe()["applied"], spec.BASE + 2)
        self.assertEqual(released.describe()["durable"], spec.BASE)
        self.assertEqual(released.progress.validation_seconds, 2.5)
        self.attempts[3]["boundary"]["continuity"] = digest("foreign")
        with self.assertRaises(ValueError):
            self.replay(2, 3)

    def test_torn_witness(self):
        start = self.replay()
        journal = self.admit(2, start)
        journal.append(self.record(start.progress))
        journal.close()
        with journal.path.open("ab") as f:
            f.write(b'{"work":')
        with self.assertRaises(ValueError):
            self.replay()
        trail = self.replay(2)
        self.assertEqual(len(trail.partial), 1)
        second = self.admit(3, trail)
        second.close()
        self.replay(2, 3)
        with journal.path.open("ab") as f:
            f.write(b"1")
        with self.assertRaises(ValueError):
            self.replay(2, 3)

    def test_clock_and_gradient_rejection(self):
        start = self.replay()
        rec = self.record(start.progress)
        for bad in (
            dict(clip_multiplier=1),
            dict(work=digest("other")),
            dict(active_seconds=0.5),
            dict(depth=0),
            dict(loss=float("nan")),
        ):
            with self.assertRaises(ValueError):
                recovery.advance(
                    self.cfg, self.total, self.work, start.progress, dict(rec, **bad)
                )
        p = replace(
            start.progress, validation_seconds=self.cfg.training.validation_seconds
        )
        with self.assertRaises(ValueError):
            recovery.advance(self.cfg, self.total, self.work, p, rec)
        self.assertEqual(
            recovery.advance(
                self.cfg, self.total, self.work, p, dict(rec, health=digest("review"))
            ).validation_seconds,
            1.25,
        )
