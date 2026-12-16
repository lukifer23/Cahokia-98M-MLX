"""Confluence uses public inputs and untrained full-size CPU model paths here."""

import os
import tempfile
import unittest
from collections import Counter
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import check_period, protected
from cahokia.iii.checks import cpu_check
from cahokia.iii.config import Config
from tests.iii.support import tokenizer
from scripts.confluence import practice, spec


class Release(unittest.TestCase):
    def test_training_report(self):
        from copy import deepcopy
        import json
        from pathlib import Path
        from scripts.iii_confluence_report import verify

        path = Path(__file__).resolve().parents[2] / "docs/figures/iii-confluence.json"
        data = json.loads(path.read_text())
        verify(data)
        for key in ("clean", "joint", "required"):
            altered = deepcopy(data)
            altered["health"][0]["candidate"]["counts"][key] += 1
            with self.assertRaises(ValueError):
                verify(altered)
        for key in ("charged_rate", "updates", "seconds"):
            with self.assertRaises(ValueError):
                verify(dict(data, **{key: data[key] + 1}))
        with self.assertRaises(ValueError):
            verify(dict(data, health=[]))

    def test_schedule(self):
        cfg, tok, engine = spec.config(), tokenizer(), DecimalEngine()
        total = Counter()
        for i in range(2096, 2352, 16):
            cell = Counter()
            for j in range(i, i + 16):
                b = practice.examples(cfg, tok, engine, j, set())
                self.assertEqual(b.identity, practice.examples(cfg, tok, engine, j, set()).identity)
                total.update(practice.audit_batch(b, tok, set()))
                cell.update(b.exposure())
                self.assertFalse(any(protected(x.event) for x in b.examples))
            check_period(0, cell)
        for width in range(1, 7):
            for sign in ("pos", "neg"):
                self.assertGreater(total[f"visible/{width}/{sign}"], 0)
        for k in (
            "internal",
            "repeat_digit",
            "borrow",
            "carry",
            "boundary",
            "same_operand",
            "smaller",
            "larger",
        ):
            self.assertGreater(total[k], 0)
        with self.assertRaises(ValueError):
            practice.audit_batch(b, tok, {practice.fingerprint(b.examples[0].event.text)})

    def test_spec(self):
        a = Config.load().model.summary()
        b = spec.config().model.summary()
        self.assertEqual(b["parameters"] - a["parameters"], 21823)
        self.assertEqual(b["state_bytes"] - a["state_bytes"], 12 * 21823)
        self.assertEqual(a["groups"]["muon"], b["groups"]["muon"])

    @unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit full CPU verification")
    def test_model(self):
        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.training import new_optimizer, Stepper
            from cahokia.iii.objectives import event_work
            from scripts.iii_select.model import initialize
            from scripts.confluence.model import Confluence

            base = CahokiaIII(Config.load())
            net = Confluence(initialize(base, "pool"))
            batch = practice.examples(net.config, tokenizer(), DecimalEngine(), 2096, set())
            ev = next(x for x in batch.examples if x.event.family == "action" and x.event.required)
            ids = mx.array([ev.x])
            options = dict(
                positions=mx.array([ev.position]), returns=mx.array([ev.payload]), dtype=mx.float32
            )
            before = base.forward(ids, 2, **options)
            after = net.forward(ids, 2, **options)
            for a, b in zip(before, after):
                self.assertTrue(mx.array_equal(a, b).item())
            net.blend = mx.ones_like(net.blend) * 0.05
            out = net.forward(ids, 2, **options)
            cache = net.new_cache(2, 128)
            net.forward(ids[:, : ev.position], 2, cache=cache, dtype=mx.float32)
            cached = net.forward(
                ids[:, ev.position : ev.position + 1],
                2,
                cache=cache,
                **dict(options, positions=mx.array([0])),
            )
            self.assertTrue(mx.allclose(cached.writer, out.writer, atol=1e-4).item())
            self.assertTrue(mx.array_equal(out.writer[:, 1:], before.writer[:, 1:]).item())
            self.assertTrue(mx.array_equal(out.writer[:, 0, :8], before.writer[:, 0, :8]).item())
            changed = net.forward(mx.where(mx.arange(128) > ev.position, 0, ids), 2, **options)
            self.assertTrue(mx.array_equal(out.writer, changed.writer).item())
            step = Stepper(net, new_optimizer(net), dtype=mx.float32)
            work = event_work(batch, 4)
            receipt = step.step(work, 0.01, 1)
            for group in ("selector", "blend", "reader", "writer", "shared"):
                self.assertGreater(receipt["gradient_groups"][group], 0)

    def test_clock_and_budget(self):
        from scripts.confluence.release import measure
        from cahokia.iii.accounting import budget

        rows = [dict(id=1, seconds=30, phase="iii-train", finish_utc="closed")]
        w = dict(start=50, deadline=36050, charged=28800, tail=1, budget=budget(rows)["digest"])
        rows.append(dict(id=2, seconds=40, phase="iii-qualify", finish_utc="closed"))
        self.assertEqual(measure(w, rows, 51)["remaining"], 28760)
        for now, request in [(36000, 60), (51, 28761)]:
            with self.assertRaises(TimeoutError):
                measure(w, rows, now, request)
        rows[0]["seconds"] += 1
        with self.assertRaises(ValueError):
            measure(w, rows, 51)

    def test_live_status(self):
        from time import time
        from cahokia.campaign import compute_session
        from cahokia.iii.accounting import budget, entries, exclusive
        from cahokia.iii.admission import run_path
        from scripts.confluence.release import measure, status

        old = os.environ.get("CAHOKIA_HOME")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["CAHOKIA_HOME"] = directory
            try:
                with compute_session("iii-audit"):
                    pass
                w = dict(
                    start=time(),
                    deadline=time() + 36000,
                    charged=28800,
                    tail=1,
                    budget=budget(entries())["digest"],
                )
                with exclusive(run_path() / "run.lock"), compute_session("iii-train"):
                    live = status(w)
                    self.assertTrue(live["worker_lock_held"] and live["compute_lock_held"])
                    self.assertEqual(live["open_rows"], [2])
                    self.assertEqual(live["active"], 0)
                    self.assertNotIn("published", live)
                    # Exercise a heartbeat snapshot without waiting or editing the database.
                    rows = entries()
                    rows[-1]["seconds"] = 30.25
                    heartbeat = measure(w, rows, time())
                    self.assertEqual(heartbeat["remaining"], 28800 - 30.25)
                    self.assertEqual(heartbeat["campaign"]["broad_seconds"], 45.25)
                    with self.assertRaises(PermissionError):
                        measure(w, rows, time(), request=100)
                closed = status(w)
                self.assertFalse(closed["worker_lock_held"] or closed["compute_lock_held"])
                self.assertEqual(closed["open_rows"], [])
                self.assertEqual(closed["active"], entries()[-1]["seconds"])
            finally:
                if old is None:
                    os.environ.pop("CAHOKIA_HOME")
                else:
                    os.environ["CAHOKIA_HOME"] = old

    def test_restart_rejections(self):
        from scripts.confluence.release import resume_boundary, PAUSED

        state = dict(
            identity=PAUSED,
            update=26344,
            ledger=407,
            reason="bounded-stop",
            next=dict(schedule=["text", 24134, 3]),
        )
        record = dict(checkpoint=PAUSED, applied=26344, paused=True, ledger=407)
        resume_boundary(state, record, 407)
        for args in [
            (dict(state, update=26343), record, 407),
            (state, dict(record, paused=False), 407),
            (state, record, 408),
            (dict(state, next=dict(schedule=["event", 2194, 3])), record, 407),
        ]:
            with self.assertRaises(PermissionError):
                resume_boundary(*args)
