import json
import unittest
from collections import Counter
from pathlib import Path

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import ProgramEngine, literals
from cahokia.data.events import BATCH, SCHEMA, stream_at
from cahokia.data.ii_mix import FAMILIES, START, VERSION, focused, mixed_batch
from cahokia.eval.depth_review import compare_documents
from cahokia.runtime.ii_transition import (APPROVED, DIGEST, LEGACY, MANIFEST, TRAINER,
                                          UPDATE, continuation, sha, successor)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/cahokia"


class Curriculum(unittest.TestCase):
    def test_operation_crossing(self):
        engine = ProgramEngine()
        counts = Counter()
        for i in range(384):
            a, b, c, d = focused(i)
            counts[a.family] += 1
            self.assertEqual([a, b, c, d], list(focused(i)))
            self.assertEqual(a.answer, c.answer)
            self.assertFalse(a.program or c.program)
            self.assertNotEqual(b.program[0][0], d.program[0][0])
            self.assertNotEqual(b.answer, d.answer)
            for case in (a, b, c, d):
                self.assertEqual(case.clock, a.clock)
                self.assertEqual(literals(case.text), strict_literals(a.text))
                if case.program:
                    result = engine.run(case.program, literals(case.text))
                    self.assertEqual((result.status, str(result.value)), ("ok", case.answer))
        self.assertEqual(counts, Counter({family: 128 for family in FAMILIES}))

    def test_event_cursor(self):
        index = UPDATE - 17
        self.assertEqual(stream_at(index), (False, 61375, 3))
        calls = [cursor for i in range(index, index+48) for choose, cursor, _ in [stream_at(i)] if choose]
        self.assertEqual(calls[:2], [START // BATCH, START // BATCH + 1])
        for value in (START-16, START+1, float(START)):
            with self.assertRaises(ValueError):
                mixed_batch(value, None, None)

    def test_bound_transition(self):
        tip = json.loads((ROOT/"docs/figures/ii-weights-64622.json").read_text())["rolling"][-1]
        self.assertEqual((tip["manifest"], tip["state_digest"], tip["next_event_cursor"]),
                         (MANIFEST, DIGEST, START))
        original = dict(events=SCHEMA, sources={**LEGACY, "data/events.py": sha(SOURCE/"data/events.py")})
        new = successor(original, SOURCE)
        self.assertEqual((new["events"], new["curriculum_parent"]), (VERSION, MANIFEST))
        self.assertEqual(new["sources"]["data/events.py"], original["sources"]["data/events.py"])
        with self.assertRaises(ValueError):
            successor(new, SOURCE)
        with self.assertRaises(ValueError):
            successor(dict(original, sources={TRAINER: APPROVED[TRAINER]}), SOURCE)
        current = dict(original, sources={**original["sources"], **{k: sha(SOURCE/k) for k in LEGACY}})
        self.assertEqual(continuation(current, Path("u000000064623-newer"), SOURCE), (new, new))
        with self.assertRaises(ValueError):
            continuation(original, Path("u000000064622-legacy"), SOURCE)

    def test_paired_language(self):
        data = json.loads((ROOT/"docs/figures/ii-periodic.json").read_text())
        reviews = {r["ledger_row"]: r for r in data["reviews"]}
        observed = set()
        for review in reviews.values():
            for row in review["measurements"]:
                if "paired_checkpoint" not in row:
                    continue
                paired = row["paired_checkpoint"]
                before = reviews[paired["from_ledger"]]
                self.assertEqual(before["evaluation_source"], review["evaluation_source"])
                ref = next(r for r in before["measurements"] if "language" in r and r["depth"] == row["depth"])
                self.assertEqual(ref["panel"], row["panel"])
                self.assertAlmostEqual(row["language"]["bits_per_original_byte"] - ref["language"]["bits_per_original_byte"],
                                       paired["corpus"]["bits_per_byte_delta"])
                self.assertEqual(paired["corpus"]["documents"], 72)
                observed.add(row["depth"])
        self.assertEqual(observed, {1, 2, 3})
        with self.assertRaises(ValueError):
            compare_documents([dict(document_id=1)], [dict(document_id=2)])
