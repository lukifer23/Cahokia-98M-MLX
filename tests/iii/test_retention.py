"""Public inputs, real tokenization and bounded WebAssembly. No private campaign required."""

from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, UTC
import os
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import sign, check
from cahokia.iii.batch import arithmetic, operands, protected, verify_event
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import Cursor, depth
from scripts.confluence_next import recipe
from scripts.confluence_analysis.repair_result import aggregate
from scripts.iii_probe.data import edge
from scripts.retention import (
    admission,
    book,
    curriculum as mix,
    custody as c,
    diagnostics,
    judgment,
    material,
)
from tests.iii.support import public_home, tokenizer


class Contract(unittest.TestCase):
    def test_prior_signed_boundaries(self):
        refs = []
        for name in ("repair", "elementary"):
            result = aggregate(name + "-result")
            train = aggregate("repair-training") if name == "repair" else result["training"]
            review = result["standard"]
            refs.append(
                dict(
                    lineage=train["lineage"],
                    checkpoint=train["checkpoint"],
                    tensors=train["tensors"],
                    update=review["update"],
                    review=review["identity"],
                )
            )
        c.anchors(*refs)
        self.assertEqual(refs[0]["tensors"], c.TENSORS)
        self.assertEqual(aggregate("elementary-result")["training"]["previous"], c.PREVIOUS)
        with self.assertRaises(ValueError):
            c.anchors(*refs[::-1])
        for key in refs[0]:
            with self.assertRaises(ValueError):
                c.anchors({**refs[0], key: None}, refs[1])
        with self.assertRaises(ValueError):
            c.anchors(refs[0], dict(refs[1], checkpoint=c.CORRECTION))
        self.assertEqual(len(c.protocol()), 64)
        self.assertEqual(c.WINDOW["after"], 429)
        check(c.WINDOW)
        for f in (
            "retention/curriculum.py",
            "retention/material.py",
            "retention/worker.py",
            "confluence/model.py",
        ):
            self.assertIn(f, c.sources())

    def test_fresh_authority(self):
        done = {}
        for i, job in enumerate(book.JOBS):
            spec = book.require(job, done)
            for missing in spec.needs:
                with self.assertRaises(PermissionError):
                    book.require(job, {k: v for k, v in done.items() if k != missing})
            self.assertEqual(book.duration(job, None), spec.cap)
            with self.assertRaises(ValueError):
                book.duration(job, spec.cap + 1)
            done[job] = 430 + i
            with self.assertRaises(PermissionError):
                book.require(job, done)
        with self.assertRaises(PermissionError):
            book.measure([], c.START)
        self.assertEqual(c.DEADLINE - c.START, 28800)
        self.assertEqual(c.LIMIT, 21600)
        self.assertEqual(admission.QUALIFIED - material.BASE, 64)
        self.assertNotIn("promote", book.JOBS)

    def test_interruption_charge_and_deadline(self):
        def iso(s):
            return datetime.fromtimestamp(c.START + s, UTC).isoformat()

        first = dict(id=430, start_utc=iso(10), finish_utc=iso(17), seconds=7.0)
        second = dict(id=431, start_utc=iso(100), finish_utc=None, seconds=180.0)
        current = [first, second]
        result = book.charge(current, c.START + 280)
        self.assertEqual(
            (result["active"], result["open_rows"], result["recovery_charge"]), (187, [431], 15)
        )
        book.charge(current, c.START + 280, c.LIMIT - 202)
        with self.assertRaises(TimeoutError):
            book.charge(current, c.START + 280, c.LIMIT - 202, 1)
        with self.assertRaises(TimeoutError):
            book.charge([first], c.DEADLINE - 230, 120, 50)
        third = dict(id=432, start_utc=iso(450), finish_utc=iso(590), seconds=140.0)
        with self.assertRaises(ValueError):
            book.charge([*current, third], c.START + 600)
        for bad in (
            dict(seconds=-1),
            dict(seconds=float("nan")),
            dict(id=432),
            dict(start_utc=iso(-1)),
        ):
            with self.assertRaises(ValueError):
                book.charge([first, dict(second, **bad)], c.START + 600)
        settled = book.charge(
            [first, dict(second, seconds=195, finish_utc=iso(450)), third], c.START + 600
        )
        self.assertEqual(settled["active"], 342)
        self.assertEqual(settled["recovery_charge"], 0)

    def test_storage_and_immutable_receipts(self):
        with public_home():
            value = book.allocation(True)
            self.assertEqual(value["base"], 41843545600)
            self.assertGreater(value["future_pin"], 0)
            self.assertEqual(value["active_growth"], 2 * value["future_pin"])
            self.assertEqual((value["temporary"], value["physical_floor"]), (2 << 30, 15 << 30))
            self.assertLessEqual(value["reserved_ceiling"], c.WINDOW["project_max"])
            path = c.home() / "window.json"
            self.assertEqual(book.ensure(path, c.WINDOW), c.WINDOW)
            with self.assertRaises(ValueError):
                book.ensure(path, sign(dict(after=428)))
            path.write_text('{"after":428}')
            with self.assertRaises(ValueError):
                book.ensure(path, c.WINDOW)

    def test_matched_natural_clock(self):
        cfg = recipe.config()
        p = Cursor(text_steps=25879, event_steps=2352).transition(cfg, 944656384)
        self.assertEqual(p.next(cfg), ("text", 0, 2))
        depths = []
        for offset in range(12536):
            stream, k, d = p.next(cfg)
            self.assertEqual(stream, "event" if offset % 10 == 9 else "text")
            self.assertEqual(d, depth(cfg, 1, stream, k))
            self.assertEqual(p.text_steps * 4096, 106000384 + (offset - offset // 10) * 4096)
            depths.append(d)
            p = p.applied(cfg)
        self.assertEqual((p.text_steps, p.event_steps, p.local), (37162, 3605, 12536))
        self.assertEqual(p.text_steps * 4096, 152215552)
        self.assertEqual(p.next(cfg), ("text", 11283, 3))
        self.assertFalse(p.in_band(cfg, 944656384))
        with self.assertRaises(ValueError):
            p.transition(cfg, 944656384)
        self.assertEqual(material.CHECKS, tuple(12536 * j // 4 for j in range(1, 4)))


class Curriculum(unittest.TestCase):
    def setUp(self):
        self.cfg = recipe.config()
        self.tok = tokenizer()
        self.engine = DecimalEngine()

    def build(self, i, blocked=None, forbidden=None):
        return mix.examples(
            self.cfg, self.tok, self.engine, i, blocked or set(), forbidden or set()
        )

    def test_superperiod_and_tail(self):
        total = Counter()
        seen = set()
        for j in range(13):
            by_depth = defaultdict(Counter)
            for i in range(100 * j, min(100 * (j + 1), 1253)):
                self.assertEqual(len(mix.placements(i)), 4)
                for f, k in mix.placements(i):
                    self.assertNotIn((f, k), seen)
                    seen.add((f, k))
                    self.assertEqual(k, total[f])
                    total[f] += 1
                    by_depth[f][depth(self.cfg, 1, "event", i)] += 1
            self.assertEqual(set(by_depth), set(mix.MIX))
            if j < 12:
                for f, n in mix.MIX.items():
                    self.assertEqual(by_depth[f], {1: n, 2: 2 * n, 3: n})
        self.assertEqual(sum(total.values()), 5012)
        self.assertEqual((total["register"], total["records"], total["time"]), (252, 500, 300))
        self.assertEqual(total["visible"] + total["action"], 752)
        with self.assertRaises(ValueError):
            mix.placements(-1)

    def test_delivered_geometry(self):
        a = material.Audit()
        for i in range(1253):
            batch = self.build(i)
            a.add(self.cfg, self.tok, self.engine, batch, i, set(), set())
            if i in (0, 98, 99, 100, 1252):
                self.assertEqual(batch.identity, self.build(i).identity)
        s = a.finish()
        c.wire(s)
        self.assertEqual(s["exposure"]["routing"], 17632)
        self.assertEqual(s["exposure"]["calls"], 6965)
        self.assertEqual(s["exposure"]["returns"], 9381)
        self.assertEqual(s["remaining"]["rows"], 80)
        self.assertEqual(s["slots"]["records/current/changed"], 500)
        self.assertEqual(s["slots"]["records/current/other"], 500)
        self.assertEqual(s["slots"]["binding/original/changed"], 180)
        self.assertEqual(s["slots"]["binding/original/other"], 180)
        self.assertEqual(s["slots"]["records/writer/irrelevant"], 50)
        self.assertEqual(s["temporal"], dict(yes=462, no=462, unknown=276))
        self.assertEqual(s["timing"]["utc"]["n"], 12)
        for mode, count in (("executed", 150), ("supplied", 500)):
            for w in ("5", "6"):
                self.assertGreaterEqual(s["widths"][mode][w], count)
                self.assertTrue(all(q[mode + "/" + w] > 0 for q in s["sections"].values()))
        self.assertEqual(
            s["distribution"]["tables"]["operation_sign/visible"]["2"],
            s["distribution"]["tables"]["operation_sign/visible"]["3"],
        )
        self.assertLess(s["shortcuts"]["newest"], s["shortcuts"]["revised"] // 2)
        a.widths["supplied"]["6"] = 0
        with self.assertRaises(ValueError):
            a.finish()

    def test_replenish_group_for_edge_and_prompt(self):
        for kind in ("records", "visible", "action", "register"):
            i = next(i for i in range(100) if kind in dict(mix.placements(i)))
            base = self.build(i)
            original = [ex.event for ex in base.examples if ex.event.family == kind]
            self.assertEqual(len(original), 4)
            required = next(e for e in original if e.required)
            _, a, b = arithmetic(required)[0]
            for blocked, forbidden in [
                ({edge(a, b)}, set()),
                (set(), {fingerprint(required.text)}),
            ]:
                new = self.build(i, blocked, forbidden)
                same = [ex.event for ex in new.examples if ex.event.family == kind]
                self.assertEqual(len(same), 4)
                self.assertEqual(len(set(r.root for r in same)), 1)
                self.assertNotEqual(same[0].root, required.root)
                self.assertTrue(new.retries)
                for r in same:
                    self.assertNotIn(fingerprint(r.text), forbidden)
                    self.assertFalse(protected(r))
                    self.assertTrue(all(edge(a, b) not in blocked for _, a, b in arithmetic(r)))
                    verify_event(self.engine, r)

    def test_counterfactual_validity(self):
        for j in range(60):
            cases = tuple(mix.group_events(self.cfg.seed, "records", j, 0, 0))
            for row in cases:
                material.state_target(row)
                verify_event(self.engine, row)
            with self.assertRaises(ValueError):
                material.state_target(replace(cases[0], answer=str(int(cases[0].answer) + 1)))
            code, a, b = cases[2].program[0]
            with self.assertRaises(ValueError):
                material.state_target(replace(cases[2], program=((code, a, a),)))
            self.assertEqual(set(e.program[0][0] for e in cases[2:]), {2, 3})
        panels = []
        for split in ("development", "transfer"):
            groups = list(material.state_panel(self.cfg.seed, split))
            self.assertEqual(len(groups), 64)
            self.assertTrue(all(len({e.answer for e in group}) == 3 for group in groups))
            panels.append({e.root for g in groups for e in g})
        self.assertFalse(panels[0] & panels[1])
        with self.assertRaises(ValueError):
            list(material.state_panel(self.cfg.seed, "protected"))

    def test_threshold_and_unchanged_clocks(self):
        group = list(mix.group_events(self.cfg.seed, "time", 0, 0, 0))
        self.assertEqual(material.timing(group)["distinct"], 4)
        self.assertEqual(group[1].answer, group[2].answer)
        self.assertNotEqual(group[0].answer, group[1].answer)
        self.assertEqual(group[3].answer, "unknown")
        group[1] = replace(group[1], clock=group[0].clock)
        with self.assertRaises(ValueError):
            material.timing(group)
        group = list(mix.group_events(self.cfg.seed, "invariance", 3, 0, 0))
        self.assertEqual(len({(e.text, e.answer, e.program) for e in group}), 1)
        self.assertEqual(set(e.clock.availability for e in group), set(range(4)))

    def test_paired_denominators(self):
        delta = judgment.paired_count([1, 0, 0, 0], [1, 0, 1, 0], "state")
        self.assertEqual(delta["paired"]["n"], 4)
        self.assertEqual(delta["paired"]["ties"], 3)
        self.assertEqual(delta["paired"]["delta"], 0.25)
        with self.assertRaises(ValueError):
            judgment.paired_count([1, 1], [1], "state")
        self.assertEqual(diagnostics.repetitions([13, 14] * 8)["triple_2"], 1)
        self.assertEqual(diagnostics.repetitions(list(range(16)))["triple_2"], 0)

    @unittest.skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "full-size MLX CPU")
    def test_revised_batch_optimization(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.training import Stepper, new_optimizer, validate_optimizer
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.config import Config
            from cahokia.iii.objectives import event_work
            from scripts.confluence.model import Confluence
            from scripts.iii_select.model import initialize

            net = Confluence(initialize(CahokiaIII(Config.load()), "pool"))
            net._config = self.cfg
            opt = new_optimizer(net)
            stepper = Stepper(net, opt, dtype=mx.float32)
            batch = self.build(0)
            work = event_work(batch, self.cfg.training.event_microbatch)
            self.assertEqual(work.identity, batch.identity)
            before = [a.tolist() for a in mx.random.state]
            loss = stepper.evaluate(work)
            self.assertEqual([a.tolist() for a in mx.random.state], before)
            self.assertGreater(loss, 0)
            for update in (1, 2):
                result = stepper.step(work, 1.0, update)
                self.assertEqual(result["exposure"], dict(batch.exposure()))
                self.assertEqual(
                    [round(x, 6) for x in validate_optimizer(self.cfg, opt, update)],
                    [0.0075, 0.0005, 0.0005],
                )
                for k in ("writer", "blend", "reader", "clock", "shared"):
                    self.assertGreater(result["gradient_groups"][k], 0.0)
                self.assertEqual(result["gradient_groups"]["selector"] > 0, update == 2)
