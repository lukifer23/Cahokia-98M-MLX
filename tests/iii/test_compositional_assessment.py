"""Frozen held-out request design, prompt isolation and scenario-level resampling."""

from collections import Counter
import json
import os
from unittest import TestCase, skipUnless

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import arithmetic, operands
from cahokia.iii.artifacts import storage
from cahokia.iii.config import fingerprint
from cahokia.iii.events import withheld
from cahokia.iii.execution import expression
from scripts.compositional import effects, fresh, release, policy
from scripts.deliberation import panel
from scripts.iii_probe.data import edge
from scripts.iii_program_audit import literals
from tests.iii.support import tokenizer, public_home


class HeldOut(TestCase):
    @classmethod
    def setUpClass(cls):
        with public_home():
            cls.engine = DecimalEngine()
            cls.tok = tokenizer()
            initial = dict(blocked=[], forbidden=[])
            _, _, cls.base = panel.generate(cls.tok, cls.engine, initial, storage)
            cls.data, cls.reserved = fresh.generate(cls.tok, cls.engine, cls.base, storage)
            cls.groups, cls.practical, cls.prompts = fresh.unpack(cls.data)

    def test_volume_and_separation(self):
        self.assertEqual(
            fresh.unpack(json.loads(json.dumps(self.data))),
            (self.groups, self.practical, self.prompts),
        )
        self.assertEqual(len(self.groups), 160)
        self.assertEqual(sum(map(len, self.groups)), 2048)
        self.assertEqual(sum(e.required for g in self.groups for e in g), 1280)
        self.assertEqual((len(self.practical), len(self.prompts)), (10, 4))
        prompts = set(self.reserved["forbidden"]) - set(self.base["forbidden"])
        blocked = set(self.reserved["blocked"]) - set(self.base["blocked"])
        for g in (*self.groups, self.practical):
            for e in g:
                self.assertIn(fingerprint(e.text), prompts)
                for _, a, b in arithmetic(e):
                    self.assertTrue(withheld(a) or withheld(b))
                    self.assertIn(edge(a, b), blocked)
        for prompt in self.prompts.values():
            self.assertIn(fingerprint(prompt), prompts)
        with self.assertRaises(ValueError):
            fresh.unpack(dict(self.data, groups=self.data["groups"][::-1]))

    def test_replenish_group_and_preserve_stratum(self):
        text = self.groups[0][2].text
        with public_home():
            data, _ = fresh.generate(
                self.tok, self.engine, self.base, storage, past_prompts={fingerprint(text)}
            )
        groups, _, _ = fresh.unpack(data)
        self.assertNotEqual(groups[0][0].root, self.groups[0][0].root)
        self.assertGreater(data["seal"]["rejections"]["revised/collision"], 0)
        self.assertNotIn(text, {e.text for g in groups for e in g})

    def test_ordered_temporal_and_final_dependence(self):
        strata = Counter()
        for i, g in enumerate(self.groups[:64]):
            diff = [e for e in g if ".difference." in e.member]
            self.assertEqual(len(diff), 4)
            for e in diff:
                names = [
                    fresh.NAMES[j]
                    for j in range(len(fresh.NAMES))
                    if " " + fresh.NAMES[j] + "=" in e.text
                ]
                expected = fresh.STRATA[i // 16]
                self.assertTrue(
                    any(
                        e.text.endswith(expected.format(a=x, b=y))
                        for x in names
                        for y in names
                        if x != y
                    )
                )
                strata[i // 16] += 1
                _, a, b = e.program[0]
                xs = operands(e)
                self.assertEqual(int(e.answer), xs[a] - xs[b])
                self.assertNotEqual(a, b)
        self.assertEqual(list(strata.values()), [64] * 4)
        for g in self.groups[96:128]:
            for flip in (0, 1):
                for op in (0, 2, 3, 4):
                    questions = [
                        e
                        for e in g
                        if e.member.startswith(str(flip) + ".") and e.member.endswith("." + str(op))
                    ]
                    self.assertEqual(len({e.text for e in questions}), 1)
                    self.assertEqual(questions[-1].answer, "unknown")
                    self.assertFalse(questions[-1].required)
                    self.assertNotEqual(questions[0].answer, questions[2].answer)
                    self.assertIn(questions[1].answer, {questions[0].answer, questions[2].answer})
                    self.assertEqual(sum(e.required for e in questions), 3 if op else 0)
        for g in self.groups[128:]:
            self.assertEqual(len(g[-1].program), 8)
            for e in g:
                n = len(operands(e))
                tree, _ = expression(e.program, n)
                self.assertEqual(set(literals(tree)), set(range(n)))

    @skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "MLX decoder imports")
    def test_planned_decodes_and_real_return_alternatives(self):
        from cahokia.iii.checks import cpu_check

        with public_home(), cpu_check():
            from scripts.compositional import observe

            requests = list(observe.requests(self.groups, self.practical))
            self.assertEqual(len(requests), 5906)
            for _, e, mode, depth in requests:
                if mode == "opposite":
                    second = observe.opposite(e)
                    self.assertEqual(second.text, e.text)
                    self.assertEqual(second.clock, e.clock)
                    result = self.engine.run(second.program, operands(second))
                    self.assertEqual(result.value, -int(e.answer))

    def test_stratified_resampling_on_real_paired_design(self):
        # Use measured held-out layout properties. These are not model outcomes.
        cells = []
        for i, g in enumerate(self.groups[:64]):
            items = [
                (3 in e.program[0][1:], e.program[0][1] == 3)
                for e in g
                if ".difference." in e.member
            ]
            cells.append((str(i // 16), items))
        result = effects.paired(cells, "newest-position")
        self.assertEqual((result["roots"], result["n"], result["draws"]), (64, 256, 2000))
        self.assertEqual(result["gains"], 0)
        self.assertLess(result["interval"][1], 0)
        self.assertEqual(result, effects.paired(cells[::-1], "newest-position"))
        with self.assertRaises(ValueError):
            effects.interval({}, 256, "newest-position")

    def test_authentication_surface(self):
        self.assertEqual(release.RECEIPT, policy.receipt()["identity"])
        paths = release.source()["files"]
        self.assertIn("docs/iii/COMPOSITIONAL_PROTOCOL.md", paths)
        for module in (
            "teacher",
            "material",
            "audit",
            "worlds",
            "observe",
            "policy",
            "release",
            "history",
            "assessment",
        ):
            self.assertIn(f"scripts/compositional/{module}.py", paths)
