"""Stage transition on public counters, actual token batches, WASM groups and journal files."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import sign, PROJECT_BYTES, RESERVE, FLOOR
from cahokia.iii.batch import arithmetic, event_batch, period, check_period
from cahokia.iii.config import fingerprint as digest
from cahokia.iii.corpus import Corpus, build
from cahokia.iii.manager import Journal
from cahokia.iii.schedule import Cursor
from cahokia.iii.state import Progress, boundary
from scripts.confluence_analysis import managed, reserves
from scripts.confluence_analysis.repair_result import aggregate
from scripts.confluence_next import (
    elementary as stage,
    recipe,
    recovery,
    stage_material,
    stage_storage,
)
from scripts.iii_probe.data import edge
from tests.iii.support import source_catalog, tokenizer


def counters(text, events):
    counts = {"natural": text * 4096}
    for prefix, n in (("", events), ("opening/", 16)):
        for key in ("rows", "routing", "depth/1/binding", "assistant"):
            counts[prefix + key] = 16 * n
    return Progress(
        cursor=Cursor(text_steps=text, event_steps=events),
        qualified=True,
        opening=16,
        initial_loss=1.0,
        validation_seconds=29.5,
        exposure=counts,
    )


class Promotion(unittest.TestCase):
    def setUp(self):
        cfg = recipe.config()
        public = aggregate("repair-training")
        result = aggregate("repair-result")
        self.official = result["decision"]["official"]
        self.verdict = dict(result["decision"], counts=result["standard"]["counts"])
        self.p = counters(
            public["cursor"]["text_steps"], public["cursor"]["event_steps"]
        )
        total = 944656384
        run = sign(dict(config=cfg.identity, targets=total))
        state = boundary(
            cfg,
            run,
            self.p,
            parent=public["previous"],
            decision=digest("public"),
            ledger=1,
            digests=public["tensors"],
            rates=[0.0075, 0.0005, 0.0005],
            probe=dict(
                work=digest("before"),
                schedule=list(self.p.scheduled(cfg, total)),
                fraction=1.0,
                loss=public["next_loss"],
            ),
            reason="test",
            chain=public["chain"],
        )
        self.source = SimpleNamespace(
            config=cfg, run=run, state=state, review=result["standard"]
        )
        self.confirmed = dict(result["standard"], checkpoint=state["identity"])

    def transition(self):
        return stage.eligible(self.source, self.official, self.verdict, self.confirmed)

    def test_promote(self):
        p = self.transition()
        cfg = self.source.config
        self.assertEqual(p.update, self.p.update)
        self.assertEqual(p.update, 28247)
        self.assertEqual(p.exposure, self.p.exposure)
        self.assertEqual(p.validation_seconds, 29.5)
        self.assertEqual(p.cursor.local, 0)
        self.assertEqual(p.cursor.next(cfg), ("text", 0, 2))
        self.assertEqual(p.cursor.start_text * 4096, 106000384)
        self.assertEqual(p.cursor.start_event, 2352)
        self.assertEqual(p.advances[0]["review"], self.confirmed["identity"])
        self.assertEqual(p.fraction(cfg, 944656384), 1.0)
        self.assertFalse(p.cursor.in_band(cfg, 944656384))
        with self.assertRaises(ValueError):
            p.advance(cfg, 944656384, self.confirmed["identity"])

    def test_reject_failed_gates_or_unrelated_checkpoint(self):
        for flags in (self.official["criteria"], self.verdict["checks"]):
            for key in list(flags):
                flags[key] = False
                with self.assertRaises(PermissionError):
                    self.transition()
                flags[key] = True
        for key in ("checkpoint", "identity"):
            with self.assertRaises(PermissionError):
                stage.eligible(
                    self.source,
                    self.official,
                    self.verdict,
                    dict(self.confirmed, **{key: digest("other")}),
                )

    def test_durable_origin_and_interrupted_journal(self):
        src = self.source
        p = self.transition()
        work = [digest(i) for i in range(30)]
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

        def replay(plans, allowed=()):
            return recovery.replay_window(
                root,
                src.config,
                src.run,
                src,
                work,
                plans,
                p,
                stage.BASE,
                stage.BASE + len(work),
                allow_partial=set(allowed),
            )

        trail = replay({})
        plans = {}
        for i in (3, 4):
            q = trail.progress
            plan = sign(
                dict(
                    boundary=trail.describe(),
                    start=q.update,
                    end=stage.BASE + 30,
                    run=src.run["identity"],
                )
            )
            plans[i] = plan
            log = Journal(root, i, trail.describe()["continuity"], plan["identity"])
            log.append(
                dict(
                    update=q.update + 1,
                    work=work[q.cursor.local],
                    lr_fraction=1.0,
                    exposure=dict(natural=4096),
                    depth=q.cursor.next(src.config)[2],
                    stream="text",
                    loss=3.0,
                    gradient_groups={},
                    losses={},
                    gradient_norm=2.0,
                    clip_multiplier=0.5,
                    synchronized_seconds=1.0,
                    active_seconds=1.25,
                    health=None,
                )
            )
            log.close()
            with self.assertRaises(ValueError):
                replay(plans)
            trail = replay(plans, plans)
            self.assertEqual(trail.describe()["durable"], stage.BASE)
            self.assertEqual(trail.describe()["continuity"], log.digest)
        self.assertEqual(len(trail.pending), 2)
        self.assertEqual(trail.progress.cursor.text_steps, 25881)
        self.assertEqual(trail.progress.validation_seconds, 32.0)
        work[0] = digest("different")
        with self.assertRaises(ValueError):
            replay(plans, plans)


class ElementaryMaterial(unittest.TestCase):
    def test_real_text_and_accepted_work(self):
        cfg = recipe.config()
        total = 409600
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        origin = root / "input"
        build(
            origin, root / "public", expected=source_catalog(origin, total, groups=24)
        )
        corpus = Corpus(root / "public")
        engine = DecimalEngine()
        p = counters(12, 1).advance(cfg, total, digest("review"))
        material = dict(blocked=[[30, 40]], forbidden=[digest("excluded")])

        def reported(**extra):
            return stage_material.describe(
                cfg, corpus, engine, p, total, material, 20, lambda: None, **extra
            )

        data = reported()
        self.assertEqual(
            data["work"][0], digest([2, *corpus.batch(12 * 4096, 4096, 1024)])
        )
        self.assertNotEqual(data["work"][0], digest([2, *corpus.batch(0, 4096, 1024)]))
        self.assertEqual(data["cursor"]["text_steps"], 30)
        self.assertEqual(data["exposure"]["natural"], 18 * 4096)
        self.assertEqual(data["exposure"]["rows"], 32)
        self.assertEqual(len(data["events"]), 2)
        rows = []
        cursor = p.cursor
        for j, w in enumerate(data["work"]):
            stream, index, d = cursor.next(cfg)
            exposure = dict(natural=4096)
            if stream == "event":
                b, _ = stage_material.accepted(
                    cfg,
                    corpus.tokenizer,
                    engine,
                    index,
                    {(30, 40)},
                    set(material["forbidden"]),
                )
                exposure = dict(b.exposure())
                self.assertEqual(w, b.identity)
            rows.append(
                dict(
                    update=p.update + j + 1,
                    work=w,
                    exposure=exposure,
                    depth=d,
                    stream=stream,
                )
            )
            cursor = cursor.applied(cfg)
        self.assertEqual(data, reported(applied=rows))
        rows[9]["exposure"]["assistant"] += 1
        with self.assertRaises(ValueError):
            reported(applied=rows)

    def test_native_replenishment(self):
        from collections import Counter

        cfg, tok, engine = recipe.config(), tokenizer(), DecimalEngine()
        cell = Counter()
        checked = False
        for i in range(period(cfg)):
            batch = event_batch(cfg, tok, engine, 1, i)
            same, n = stage_material.accepted(cfg, tok, engine, i, set(), set())
            self.assertEqual((same.identity, n), (batch.identity, 0))
            cell.update(same.exposure())
            if not checked:
                for ex in batch.examples:
                    if ex.event.family != "action" or not ex.event.required:
                        continue
                    _, a, b = arithmetic(ex.event)[0]
                    forbidden = edge(a, b)
                    new, n = stage_material.accepted(
                        cfg, tok, engine, i, {forbidden}, set()
                    )
                    self.assertGreater(n, 0)
                    self.assertEqual(len(new.examples), 16)
                    self.assertNotIn(
                        forbidden,
                        {
                            edge(x, y)
                            for row in new.examples
                            for _, x, y in arithmetic(row.event)
                        },
                    )
                    self.assertEqual(
                        [x.event.family for x in new.examples],
                        [x.event.family for x in batch.examples],
                    )
                    checked = True
                    break
        self.assertTrue(checked)
        check_period(1, cell)


class Limits(unittest.TestCase):
    def test_storage(self):
        planned = (
            RESERVE
            + reserves.OVERHEAD
            + 2 * (recipe.config().model.summary()["state_bytes"] + (1 << 20))
        )
        prod, future = 1 << 30, 700000000
        usage = dict(
            project_allocated_bytes=PROJECT_BYTES - planned + 1,
            project_cap_bytes=PROJECT_BYTES,
            available_bytes=FLOOR + planned + prod + future,
            additional_peak_bytes=planned,
            free_space_floor_bytes=FLOOR,
        )
        actual = stage_storage.ceiling(usage, prod, future)
        self.assertEqual(actual["project_cap"], PROJECT_BYTES + (1 << 20))
        self.assertGreaterEqual(
            actual["reserved_ceiling"], PROJECT_BYTES + 1 + prod + future
        )
        with self.assertRaises(RuntimeError):
            stage_storage.ceiling(
                dict(usage, available_bytes=usage["available_bytes"] - 1), prod, future
            )
        with self.assertRaises(RuntimeError):
            stage_storage.ceiling(
                dict(usage, project_allocated_bytes=PROJECT_BYTES + reserves.ALLOWANCE),
                prod,
                future,
            )
        usage["project_allocated_bytes"] -= 1
        self.assertEqual(
            stage_storage.ceiling(usage, prod, future)["project_cap"], PROJECT_BYTES
        )

    def test_single_use_and_bounded_duration(self):
        self.assertEqual(managed.duration("train-elementary", 7801), 7801)
        for n in (0, 179, 18001, 5.0, True):
            with self.assertRaises(ValueError):
                managed.duration("train-elementary", n)
        with self.assertRaises(ValueError):
            managed.duration("train-repair", 7801)
        with self.assertRaises(PermissionError):
            managed.require_job("promote-elementary", {"review-repair": 1})
        with self.assertRaises(PermissionError):
            managed.require_job(
                "train-elementary", {"promote-elementary": 2, "review-elementary": 4}
            )

    def test_budget(self):
        report = dict(
            open_rows=[],
            worker_lock_held=False,
            compute_lock_held=False,
            remaining=12000.90,
            elapsed_left=15500,
            campaign=dict(broad_remaining_seconds=350000, remaining_seconds=540000),
        )
        self.assertEqual(stage.available(report), 10860)
        self.assertEqual(stage.available(dict(report, elapsed_left=10000.70)), 8770)
        self.assertEqual(stage.available(dict(report, remaining=1319.99)), 0)
        self.assertEqual(stage.available(dict(report, remaining=1320)), 180)
        for flag in ("compute_lock_held", "worker_lock_held", "open_rows"):
            self.assertEqual(stage.available(dict(report, **{flag: True})), 0)
        report["campaign"]["broad_remaining_seconds"] = 790.9
        self.assertEqual(stage.available(report), 790)
        report["campaign"]["remaining_seconds"] = 300
        self.assertEqual(stage.available(report), 300)

    def test_timing_policy(self):
        cfg = recipe.config()
        c = Cursor(1, 25879, 2352, 25879, 2352)
        work = []
        for i in range(stage.BLOCK):
            stream, _, d = c.next(cfg)
            work.append(
                dict(
                    stream=stream,
                    depth=d,
                    update=stage.BASE + i + 1,
                    cold=False,
                    synchronized_seconds=1.0,
                    exposure=dict(natural=4096 if stream == "text" else 0),
                    gradient_groups=dict(shared=1.0),
                    clip_multiplier=1.0,
                )
            )
            c = c.applied(cfg)
        normal = stage.block(work, 360 * 4096 / 400)
        self.assertFalse(normal["diagnostic"])
        warn = stage.block(work, 3900)
        self.assertTrue(warn["diagnostic"])
        self.assertFalse(warn["slow"])
        slow = stage.block(work, 4100)
        self.assertFalse(stage.too_slow([normal, slow]))
        self.assertTrue(stage.too_slow([normal, slow, slow]))
        work[9]["stream"] = "text"
        with self.assertRaises(ValueError):
            stage.block(work, 3900)
