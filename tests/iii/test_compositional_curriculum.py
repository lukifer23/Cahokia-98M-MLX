"""Exercise the bounded writer and public instances of the actual III.3 training path."""

from collections import Counter
from dataclasses import replace
import os
from unittest import TestCase, skipUnless

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii import batch as old
from cahokia.iii.config import SLOTS, fingerprint
from cahokia.iii.events import Event
from cahokia.iii.execution import Clock
from scripts.compositional import audit, curriculum, teacher, worlds
from scripts.deliberation import spec
from tests.iii.support import public_home, tokenizer


def example(n):
    values = list(range(1, n + 2))
    return Event(
        fingerprint(values),
        "reduction",
        str(n),
        "Find the total of " + "; ".join(map(str, values)) + ".",
        Clock(),
        str(sum(values)),
        worlds.fold(2, n + 1),
    )


def public_stream():
    return curriculum.Stream(
        spec.config(), tokenizer(), DecimalEngine(), dict(blocked=[], forbidden=[])
    )


class Curriculum(TestCase):
    def test_all_lengths_and_historical_encoder(self):
        engine, tok = DecimalEngine(), tokenizer()
        for n in range(1, SLOTS + 1):
            e = example(n)
            ex = teacher.encode(e, tok, engine, 128)
            teacher.audit_example(ex, tok, engine, 128)
            self.assertEqual(ex.counts["fields"], 3 * n + int(n < SLOTS))
            self.assertEqual(ex.fields[:n], list(e.program))
            if n < SLOTS:
                self.assertEqual(ex.fields[n], (0, -1, -1))
                self.assertEqual(ex, old.encode(e, tok, engine, 128))
            else:
                self.assertEqual(ex.fields[-1], (2, 38, 8))
                with self.assertRaisesRegex(ValueError, "explicit halt"):
                    old.encode(e, tok, engine, 128)
        with self.assertRaises(ValueError):
            teacher.encode(replace(e, program=e.program + ((2, 39, 1),)), tok, engine, 128)
        with self.assertRaises(ValueError):
            teacher.fields_for(e.program + ((2, 39, 1),))
        with self.assertRaises(ValueError):
            teacher.fields_for(e.program[:-1] + ((0, 0, 0),))
        self.assertEqual(teacher.fields_for(()), old.fields_for(()))
        with self.assertRaises(ValueError):
            teacher.audit_example(
                replace(ex, fields=ex.fields[:-1] + [(0, -1, -1)]), tok, engine, 128
            )
        with self.assertRaises(ValueError):
            teacher.audit_example(replace(ex, decision=ex.decision + 1), tok, engine, 128)
        with self.assertRaises(ValueError):
            teacher.audit_example(replace(ex, mask=[True] * 128), tok, engine, 128)

    def test_full_and_short_control(self):
        engine, tok = DecimalEngine(), tokenizer()
        for depth in (1, 2, 3):
            examples = tuple(teacher.encode(example(n), tok, engine, 128) for n in range(1, 9))
            counts = teacher.Batch(depth, examples, {}).exposure()
            self.assertEqual(counts["fields"], 115)
            self.assertEqual(counts[f"writer/{depth}/0"], 7)
            self.assertEqual(counts[f"bounded/{depth}"], 1)
            self.assertEqual(counts["op/7/2"], 1)
            self.assertEqual(counts["op/7/0"], 1)
            self.assertEqual(counts["address/7/a/intermediate"], 1)
            self.assertEqual(counts["address/7/b/literal"], 1)
            with self.assertRaises(ValueError):
                teacher.validate_counts(dict(counts, fields=116))
            with self.assertRaises(ValueError):
                teacher.validate_counts({**counts, f"bounded/{depth}": 0})

    def test_deterministic_replacement_entire_situation(self):
        stream = public_stream()
        rows, _ = stream.bundle("records", 0, 6)
        block = fingerprint(rows[-1][-1][0].event.text)
        replacement = curriculum.Stream(
            stream.cfg, stream.tok, stream.engine, dict(blocked=[], forbidden=[block])
        )
        changed, retries = replacement.bundle("records", 0, 6)
        self.assertGreaterEqual(retries["records/prompt"], 1)
        self.assertEqual((changed, retries), replacement._bundle("records", 0, 6))
        self.assertFalse(
            {a.event.root for g in rows for a, _ in g}
            & {a.event.root for g in changed for a, _ in g}
        )
        self.assertNotIn(block, {fingerprint(a.event.text) for g in changed for a, _ in g})
        for outside in (2090, 4812):
            with self.assertRaises(ValueError):
                stream.batch(outside)

    def test_exhausted_equal_pairs_replenish_the_whole_world(self):
        # Same scheduled situation as the failed preflight, with the entire
        # narrow diagonal excluded. Do not consume any private panel values.
        blocked = [(i, i) for i in range(-83, 84)]
        stream = curriculum.Stream(
            spec.config(), tokenizer(), DecimalEngine(), dict(blocked=blocked, forbidden=[])
        )
        parts, counts = stream.bundle("records", 10, 6)
        self.assertGreaterEqual(counts["records/reserved"], worlds.WIDEN_AFTER)
        self.assertEqual((parts, counts), stream._bundle("records", 10, 6))
        self.assertEqual(len(parts), 6)
        repeated = 0
        for group in parts:
            self.assertEqual(len(group), 4)
            for ex, tags in group:
                self.assertEqual(tags["identity"], "repeat")
                audit.record(ex.event, tags)
                for _, a, b in old.arithmetic(ex.event):
                    self.assertNotIn((a, b), blocked)
                    if a == b:
                        self.assertGreater(abs(a), 83)
                        repeated += 1
        self.assertEqual(repeated, 6)

    def test_semantic_check_catches_an_internally_executable_swap(self):
        rows, _ = public_stream().bundle("records", 0, 6)
        e, t = next(
            (a.event, t)
            for g in rows
            for a, t in g
            if a.event.required and a.event.program[0][0] == 3
        )
        audit.record(e, t)
        _, x, y = e.program[0]
        bad = replace(e, program=((3, y, x),), answer=str(-int(e.answer)))
        old.verify_event(DecimalEngine(), bad)
        with self.assertRaisesRegex(ValueError, "interchanged"):
            audit.record(bad, t)
        rows, _ = public_stream().bundle("integrated", 0, 4)
        direct, meta = next(
            (a.event, t)
            for g in rows
            for a, t in g
            if not a.event.required and a.event.answer != "unknown"
        )
        audit.temporal(direct, meta)
        with self.assertRaises(ValueError):
            audit.temporal(direct, {**meta, "chosen": 1 - meta["chosen"]})

    def test_complete_exposure_and_shortcuts(self):
        stream = public_stream()
        audit_rows = audit.Audit()
        counts, cell = Counter(), Counter()
        full_cells = 0
        for index in sorted(curriculum.plan()):
            batch = stream.batch(index)
            audit_rows.add(batch, stream, index)
            exposure = batch.exposure()
            counts.update(exposure)
            if index >= 2096:
                cell.update(exposure)
                if (index + 1) % old.period(stream.cfg) == 0:
                    original = cell.copy()
                    teacher.check_period(1, cell)
                    self.assertEqual(cell, original)
                    full_cells += 1
                    cell.clear()
        self.assertEqual(full_cells, 169)
        self.assertEqual(cell["rows"], 192)
        report = audit_rows.finish()
        self.assertEqual(report["distinct"]["roots"], 10884)
        self.assertEqual(
            (counts["rows"], counts["routing"], counts["calls"]), (43536, 38108, 20066)
        )
        self.assertEqual((counts["returns"], counts["fields"]), (25494, 119206))
        self.assertEqual(report["coverage"]["writes"]["8"], 430)
        self.assertEqual(report["coverage"]["writes"]["7"], 378)
        self.assertEqual(report["tables"]["focused/give_only"]["accuracy"], 0.5)
        self.assertEqual(report["tables"]["focused/keyword"]["accuracy"], 0.5)
        self.assertGreater(report["tables"]["focused/give_only"]["counts"]["1"]["direct"], 0)
        self.assertEqual(report["tables"]["integrated/downstream"]["accuracy"], 0.25)
        for d in (1, 2, 3):
            self.assertGreater(counts[f"bounded/{d}"], 0)
        audit_rows.tables["focused/directive"]["Give only"]["call"] += 1
        with self.assertRaisesRegex(ValueError, "focused routing"):
            audit_rows.finish()

    @skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "explicit MLX CPU engineering check")
    def test_packed_full_width_and_mixed_microbatches(self):
        from cahokia.iii.checks import cpu_check

        with public_home(), cpu_check():
            stream = public_stream()
            lengths, depths = set(), set()
            for i in sorted(curriculum.plan()):
                if len(lengths) == 8 and len(depths) == 3 and i != 4811:
                    continue
                batch = stream.batch(i)
                sizes = {len(e.event.program) for e in batch.examples if e.event.required}
                if (
                    i == 2091
                    or sizes - lengths
                    or 8 in sizes
                    and batch.depth not in depths
                    or i == 4811
                ):
                    self.assertEqual(
                        teacher.packed(stream.cfg, batch, stream.tok, stream.engine), batch.identity
                    )
                    lengths.update(sizes)
                    if 8 in sizes:
                        depths.add(batch.depth)
            self.assertEqual(lengths, set(range(1, 9)))
            self.assertEqual(depths, {1, 2, 3})
