"""Fresh arithmetic, independent syntax validation and exact data-only contrast."""

from collections import Counter
from dataclasses import replace
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import Config
from scripts.iii_analysis.curriculum import identities
from scripts.iii_foundation.binding import panel, _available
from scripts.iii_probe import data
from scripts.iii_select import material
from scripts.iii_route.display import panel as display
from scripts import iii_roles as role
from tests.iii.support import tokenizer


class Roles(unittest.TestCase):
    def test_same_facts_new_syntax(self):
        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        panels = [
            *[p.events for _, p in panel(cfg, tok, engine)],
            *display(cfg, tok, engine, lambda: None)[0],
        ]
        prior = {pair for g in panels for pair in identities(g)}
        specs = data.assign(cfg.seed, _available(cfg, tok, engine), prior)
        newer = [s for s in specs if s["split"] != "test"] + material.new_groups(
            cfg, tok, engine, specs
        )
        supplemental = role.fresh(cfg, tok, engine, specs + newer)
        self.assertEqual(len(supplemental), 64)
        original = dict(material.batches(newer))
        for n in (2, 3):
            changed = list(role.training(newer, n))
            counts = Counter()
            for old, new in zip(original["train" + str(n)], changed, strict=True):
                self.assertEqual(old, replace(new, event=replace(new.event, text=old.event.text)))
                if old.event.program[0][0] == 3 and old.roles[0] != old.roles[1]:
                    phrase = new.event.text
                    counts[
                        next(
                            word
                            for word in (
                                " minus ",
                                " reduced by ",
                                " subtract ",
                                " subtracted from ",
                            )
                            if word in phrase
                        )
                    ] += 1
            self.assertEqual(len(counts), 4)
            self.assertEqual(len(set(counts.values())), 1)
        held = dict(role.tests(supplemental))
        for j in ("", "_names"):
            left, right = held["decreased" + j], held["deducted" + j]
            self.assertEqual(len(left), 2304)
            for old, new in zip(left, right, strict=True):
                self.assertEqual(old.event.program, new.event.program)
                self.assertEqual(old.event.answer, new.event.answer)
            for r in (*left[:36], *right[:36]):
                role.verify(r, cfg, tok, engine)
            with self.assertRaises((ValueError, ArithmeticError)):
                role.verify(replace(left[0], roles=left[0].roles[::-1]), cfg, tok, engine)

    def test_release_recomputes_actual_paired_decision(self):
        from copy import deepcopy
        from importlib import import_module
        import json
        from xml.etree import ElementTree
        from cahokia.iii.artifacts import sign

        release = import_module("scripts.iii-operand-figure")
        base = release.BASE.with_name("iii-roles")
        data = release.verify_wording(json.loads(base.with_suffix(".json").read_text()))
        self.assertFalse(data["decision"]["passed"])
        self.assertTrue(data["decision"]["checks"]["directions"])
        self.assertFalse(data["decision"]["checks"]["complete"])
        self.assertEqual(release.wording_chart(data), base.with_suffix(".svg").read_text())
        ElementTree.fromstring(release.wording_chart(data))
        for case in ("order", "hits", "gate", "retention", "interval"):
            changed = deepcopy(data)
            del changed["identity"]
            item = changed["results"]["deducted"]["pool"]
            if case == "order":
                item["order"] = changed["results"]["short"]["pool"]["order"]
            elif case == "hits":
                item["hits"].pop()
            elif case == "gate":
                changed["decision"]["passed"] = True
            elif case == "retention":
                changed["retention"]["pool"]["total"]["joint"] += 1
            else:
                changed["decision"]["comparisons"]["decreased"]["native"]["interval"].reverse()
            with self.subTest(case=case), self.assertRaises(ValueError):
                release.verify_wording(sign(changed))
