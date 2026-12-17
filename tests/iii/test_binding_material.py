"""Exercise full semantic structures and the production packing path in an isolated home."""

from collections import Counter, defaultdict
from dataclasses import replace
import os
from unittest import TestCase, skipUnless

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import RejectGroup, operands, verify_event
from cahokia.iii.config import fingerprint
from scripts.binding import curriculum as policy, material
from scripts.confluence_next.recipe import config
from scripts.retention import curriculum as prior
from tests.iii.support import public_home, tokenizer


class BindingMaterial(TestCase):
    def test_schedule(self):
        shifts = policy.assignments()
        slots = Counter(v.family for v in shifts.values())
        self.assertEqual(
            slots,
            dict(
                binding=1281,
                records=1428,
                conditional=1424,
                contrast=474,
                time=788,
                action=578,
                invariance=760,
            ),
        )
        for i in range(policy.FIRST, policy.STOP):
            for f, j in prior.placements(i):
                if f in policy.UNCHANGED or (f == "action" and (j % 13 == 1 or j % 19 == 8)):
                    self.assertNotIn((f, j), shifts)
        self.assertEqual(
            sum(
                any(v in shifts for v in prior.placements(i))
                for i in range(policy.FIRST, policy.STOP)
            ),
            3268,
        )

    def test_all_worlds(self):
        counter = defaultdict(Counter)
        cfg = config()
        for a in policy.assignments().values():
            if a.variant:
                continue
            groups = policy.render(cfg.seed, a.family, a.world, a.count, 0)
            self.assertEqual(len(groups), a.count)
            material.check_world(a.family, dict(enumerate(groups)), counter[a.family])
        self.assertEqual(counter["records"]["matched_displays"], 2856)
        for code in (2, 3):
            self.assertEqual(
                [counter["records"][f"role/{code}/{k}"] for k in ("left", "right", "irrelevant")],
                [668, 668, 92],
            )
        self.assertEqual(
            [
                counter["conditional"][k]
                for k in ("branch/0", "branch/1", "display/0", "display/1", "flag/eq")
            ],
            [2848, 2848, 2848, 2848, 712],
        )
        self.assertEqual(counter["time"]["worlds"], 394)

    def test_invalid_teachers(self):
        worlds = policy.render(config().seed, "records", 0, 8, 0)
        s = worlds[0][2]
        op, _, r = s.program[0]
        with self.assertRaises(ValueError):
            material.record(replace(s, program=((op, 0, r),)))
        with self.assertRaises(ValueError):
            material.record(replace(s, answer=str(int(s.answer) + 1)))
        with self.assertRaises(ValueError):
            material.check_world("records", dict(enumerate(worlds[:-1])), Counter())
        conditional = policy.render(config().seed, "conditional", 3, 2, 0)
        e = conditional[0][0]
        with self.assertRaises(ValueError):
            material.branch(replace(e, answer=conditional[0][1].answer))

    def test_reject_entire_world(self):
        with public_home():
            tok, engine, cfg = tokenizer(), DecimalEngine(), config()
            stream = policy.Stream(cfg, tok, engine, dict(blocked=[], forbidden=[]))
            parts, _ = stream.bundle("records", 0, 4, None)
            groups = tuple(tuple(e.event for e in g) for g in parts)
            for g in groups:
                for e in g:
                    verify_event(engine, e)
            block = {fingerprint(groups[-1][-1].text)}
            with self.assertRaises(RejectGroup):
                policy.admit(groups, 4, tok, engine, 128, set(), block)
            fresh = policy.Stream(cfg, tok, engine, dict(blocked=[], forbidden=list(block)))
            changed, failures = fresh.bundle("records", 0, 4, None)
            self.assertGreater(failures["records/prompt"], 0)
            self.assertTrue(
                all(a[0].event.root != b[0].event.root for a, b in zip(parts, changed, strict=True))
            )
            self.assertEqual(len({tuple(sorted(operands(g[0].event))) for g in changed}), 1)
            self.assertEqual(changed, fresh._bundle("records", 0, 4, None)[0])

    @skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "real MLX CPU batch construction")
    def test_actual_label_and_order_path(self):
        from cahokia.iii.checks import cpu_check

        with public_home(), cpu_check():
            cfg, tok, engine = config(), tokenizer(), DecimalEngine()
            stream = policy.Stream(cfg, tok, engine, dict(blocked=[], forbidden=[]))
            indexes = [1253, 1256, 1264, 1272, 4811]
            same = next(
                i
                for i in range(1253, 4812)
                if all(v not in policy.assignments() for v in prior.placements(i))
            )
            for index in [*indexes, same]:
                batch = stream.batch(index)
                self.assertEqual(material.check_labels(cfg, batch), batch.identity)
                old = prior.examples(cfg, tok, engine, index, set(), set())
                self.assertEqual(
                    batch.identity == old.identity,
                    all(v not in policy.assignments() for v in prior.placements(index)),
                )
            for outside in (1252, 4812):
                with self.assertRaises(ValueError):
                    stream.batch(outside)
