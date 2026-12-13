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
        from cahokia.runtime.ii22 import historical_sources
        source = self.enterContext(historical_sources())
        tip = json.loads((ROOT/"docs/figures/ii-weights-64622.json").read_text())["rolling"][-1]
        self.assertEqual((tip["manifest"], tip["state_digest"], tip["next_event_cursor"]),
                         (MANIFEST, DIGEST, START))
        original = dict(events=SCHEMA, sources={**LEGACY, "data/events.py": sha(source/"data/events.py")})
        new = successor(original, source)
        self.assertEqual((new["events"], new["curriculum_parent"]), (VERSION, MANIFEST))
        self.assertEqual(new["sources"]["data/events.py"], original["sources"]["data/events.py"])
        with self.assertRaises(ValueError):
            successor(new, source)
        with self.assertRaises(ValueError):
            successor(dict(original, sources={TRAINER: APPROVED[TRAINER]}), source)
        current = dict(original, sources={**original["sources"], **{k: sha(source/k) for k in LEGACY}})
        self.assertEqual(continuation(current, Path("u000000064623-newer"), source), (new, new))
        with self.assertRaises(ValueError):
            continuation(original, Path("u000000064622-legacy"), source)

    def test_promoted_boundary_and_qualification(self):
        figures = ROOT / "docs/figures"
        data = json.loads((figures / "ii-periodic.json").read_text())
        reviews = {r["ledger_row"]: r for r in data["reviews"]}
        segment = next(s for s in data["segments"] if s.get("curriculum") == VERSION)
        self.assertEqual((segment["from_update"], segment["event_cursor"], segment["verified"], segment["parent"]),
                         (UPDATE, START, DIGEST, MANIFEST))
        self.assertFalse(reviews[207]["unchanged_verified"])
        for key in (209, 210):
            review = reviews[key]
            self.assertTrue(review["unchanged_verified"])
            self.assertEqual((review["state"], review["evaluation_source"]), (DIGEST, segment["commit"]))
        parity = next(r["outgoing_parity"] for r in reviews[209]["measurements"] if "outgoing_parity" in r)
        self.assertEqual((parity["event_cases"], parity["max_nats_per_target"]), (32, 0))
        measured = reviews[210]["measurements"]
        batches = [r["curriculum"] for r in measured if "curriculum" in r]
        self.assertEqual([(b["cursor"], b["depth"], b["predicted"]) for b in batches],
                         [(offset, depth, offset != START) for offset in (START, START+BATCH) for depth in (1, 2, 3)])
        for b in batches:
            self.assertLessEqual(max(b["forward_error"], b["differentiated_error"]), .0001)
        numerical = [r["numerics"] for r in measured if "numerics" in r]
        self.assertEqual([n["depth"] for n in numerical], [1, 2, 3])
        for n in numerical:
            self.assertEqual((n["length"], n["leaves"]), (2053, 114))
            self.assertLess(n["gradient_relative"], .05)
            self.assertGreater(n["gradient_cosine"], .998)
            self.assertLess(max(n["tail_relative"], n["marker_relative"], n["writer_relative"]), .05)
        first, mixed = json.loads((figures / "ii-weights-64634.json").read_text())["rolling"]
        saved = {r["update"]: r["digest"] for r in data["saves"]}
        for row in (first, mixed):
            self.assertEqual(saved[row["update"]], row["state_digest"])
        self.assertEqual((first["update"], first["next_event_cursor"]), (UPDATE+1, START))
        self.assertEqual(mixed["next_event_cursor"], START+BATCH)
        self.assertEqual(mixed["event_fields_seen"] - first["event_fields_seen"],
                         sum(batches[1][k+"_targets"] for k in ("opcode", "lhs", "rhs")))
        for stream in data["dynamics"]["streams"].values():
            self.assertFalse(any(w["first"] <= UPDATE < w["last"] for w in stream["windows"]))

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
