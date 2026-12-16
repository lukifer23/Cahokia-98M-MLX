"""Resolve the entire correction on public data and independently check the named roles."""

from collections import Counter
from itertools import permutations
import re
import unittest

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import arithmetic, operands, verify_event
from cahokia.iii.config import fingerprint
from scripts.confluence import spec
from scripts.confluence_next import rehearsal, material
from scripts.iii_probe.data import edge
from tests.iii.support import tokenizer


class Rehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = spec.config()
        cls.engine = DecimalEngine()
        cls.tok = tokenizer()

    def batch(self, i, blocked=frozenset(), forbidden=frozenset()):
        return rehearsal.examples(
            self.cfg, self.tok, self.engine, i, blocked, forbidden
        )

    def test_periods(self):
        audit = material.EventAudit()
        p = Counter()
        for i in range(2096, 2352):
            b = self.batch(i)
            if i in (2096, 2187, 2351):
                self.assertEqual(b.identity, self.batch(i).identity)
            audit.add(b, self.tok, self.engine, set(), set())
            for ex in b.examples:
                e = ex.event
                if e.family == "echo" and len(e.answer.lstrip("-")) >= 5:
                    self.assertFalse(e.required)
                    self.assertEqual(ex.decision, -1)
                    self.assertEqual(ex.counts["fields"], 0)
                    self.assertEqual(verify_event(self.engine, e).value, int(e.answer))
                    p[len(e.answer.lstrip("-")), int(e.answer) < 0] += 1
                if e.family == "records" and e.required:
                    other = next(
                        t.event
                        for t in b.examples
                        if t.event.family == "records" and not t.event.required
                    )
                    self.assertEqual(other.clock, e.clock)
                    self.assertEqual(operands(e), operands(other))
                    self.assertEqual(e.root, other.root)
                if e.family == "action":
                    self.assertNotRegex(e.text, r"\b(?:deducted|away)\b")
        rep = audit.finish()
        self.assertEqual(len(rep["events"]), 256)
        self.assertEqual(rep["training"]["fields"], 5440)
        self.assertGreaterEqual(
            min(p[w, sign] for w in (5, 6) for sign in (False, True)), 32
        )
        self.assertLess(
            rep["distribution"]["associations"]["clock_route"]["bits"], 0.01
        )
        audit.totals["rows"] -= 1
        with self.assertRaises(ValueError):
            audit.finish()

    def test_roles(self):
        for group in range(64):
            directed = set()
            names = set()
            displays = set()
            for k in range(3):
                requests = tuple(rehearsal.named(self.cfg.seed, 4 * group + k, 0))
                self.assertEqual([e.required for e in requests], [False, True] * 2)
                for direct, program in zip(requests[::2], requests[1::2], strict=True):
                    layout = tuple(re.findall(r"\b([a-z]+)=", direct.text))
                    self.assertEqual(len(layout), 3)
                    self.assertEqual(
                        layout, tuple(re.findall(r"\b([a-z]+)=", program.text))
                    )
                    names.update(layout)
                    displays.add(layout)
                    _, i, j = program.program[0]
                    self.assertTrue(direct.text.endswith(layout[i] + "."))
                    self.assertEqual(direct.answer, str(operands(program)[i]))
                    directed.add((layout[i], layout[j]))
                    arithmetic(program)
            self.assertEqual(directed, set(permutations(names, 2)))
            self.assertEqual(len(displays), 3)

    def test_replenish_full_group(self):
        original = self.batch(2096)
        e = next(
            x.event
            for x in original.examples
            if x.event.family == "action" and x.event.required
        )
        _, a, b = arithmetic(e)[0]
        blocked = {edge(a, b)}
        forbidden = {fingerprint(e.text)}
        roots = set()
        for i in range(2096, 2099):
            new = self.batch(i, blocked, forbidden)
            for x in new.examples:
                if x.event.family == "action":
                    roots.add(x.event.root)
                    self.assertNotEqual(x.event.root, e.root)
        self.assertEqual(len(roots), 1)
        with self.assertRaises(ValueError):
            material.EventAudit().add(
                original, self.tok, self.engine, blocked, forbidden
            )
        with self.assertRaises(ValueError):
            self.batch(2095)
