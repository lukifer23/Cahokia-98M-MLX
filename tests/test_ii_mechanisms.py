"""CPU checks against actual labels, Wasmtime and released II checkpoint evidence."""

import json
import math
import runpy
import unittest
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import ProgramEngine
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval import ii_candidate, ii_crossed, ii_supervision, ii_transfer
from cahokia.eval.ii_signal import classify
from cahokia.eval.ii_writer import writer_report

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT/"docs/figures"
EVIDENCE = json.loads((FIGURES/"ii-mechanisms-69205.json").read_text())


class Mechanisms(unittest.TestCase):
    def setUp(self):
        self.engine = ProgramEngine()

    def test_exposure_identity(self):
        s = EVIDENCE["supervision"]
        day = s["streams"]["fresh"]
        self.assertEqual(sum(day["families"].values()), 51680)
        self.assertEqual(day["clocks"]["neither"]["rows"], day["clocks"]["neither"]["unknown"])
        self.assertEqual(day["clocks"]["neither"]["unknown"], 1110)
        self.assertEqual(day["clocks"]["both"]["numeric"], 45220)
        self.assertEqual([day["boundaries"][k]["0"] for k in ("clock", "expired")], [9, 12])
        self.assertEqual(s["indexed_cmp"], 1133)
        self.assertEqual(day["slots"]["1/cmp"]["equal_operands"], 0)
        mixed = s["streams"]["mixed"]
        self.assertEqual(s["mixed_batches"]*16, sum(mixed["families"].values()))
        self.assertEqual(mixed["clocks"]["utc"]["unknown"]+mixed["clocks"]["neither"]["unknown"], 57)
        self.assertEqual(sum(row.get("equal_operands", 0) for row in mixed["slots"].values()), 5)
        for row in (day, mixed):
            canonical = row["canonical"]
            self.assertEqual(canonical["n"], row["targets"]["canonical_calls"])
            self.assertEqual(canonical["ones"][40:44], [canonical["n"], 0, 0, 0])
            self.assertEqual(sum(canonical["ones"][32:40]), canonical["n"])
            self.assertEqual(len(set(canonical["ones"][15:32])), 1)
        self.assertEqual(s["probes"]["numbers"], dict(neither=80, calls=80, out_of_operand_range=80,
                                                       outside_both=77, vectors_seen=80, min_count=7, median_count=19))

    def test_equivalence_and_accidental_match(self):
        refs = [g["edit"] for g in ii_transfer.scenarios() if g["edit"].family == "chain"]
        for c in refs:
            inputs = strict_literals(c.text)
            n = len(inputs)
            other = ii_supervision.shorter(n)
            for p in (c.program, other):
                self.assertTrue(ii_supervision.minimum_proof(p, n))
                result = self.engine.run(p, inputs)
                self.assertEqual(classify(result, c.answer), "correct")
                self.assertEqual(tuple(result.features()), ii_supervision.vector(result))
            self.assertFalse(ii_supervision.minimum_proof(other[:-1], n))
            self.assertFalse(ii_supervision.minimum_proof(((6, 0, 32),), n))
        report = writer_report(((c, ii_supervision.shorter(len(c.program))) for c in refs), self.engine)
        self.assertEqual(report["counts"]["proven_alternative"], 28)
        self.assertEqual(report["counts"]["counterexample_found"], 0)
        for bad in (((6, 0, 1),)*9, ((1, 0, 600), (6, 32, 1)), ((6, 0, 32),), ((6, 0),)):
            self.assertFalse(ii_supervision.minimum_proof(bad, 2))
        # LOAD the observed minimum directly. This fails when the selected input ceases to be minimal.
        accidental = []
        for c in refs:
            x = strict_literals(c.text)
            accidental.append((c, ((1, x.index(min(x)), 32),)))
        counts = writer_report(accidental, self.engine)["counts"]
        self.assertEqual(counts["correct_value"], 28)
        self.assertGreater(counts["counterexample_found"], 0)
        self.assertEqual(counts["proven_alternative"], 0)
        for batches, n in (("47", 24), ("69", 28)):
            record = EVIDENCE["supervision"]["original_focused"][batches]
            self.assertEqual(record["cursor"], 51680+16*int(batches))
            self.assertEqual((record["exact"], record["shorter"]), (0, n))

    def test_crossed_conditions(self):
        for (i, family, extended, paraphrase), cases in ii_crossed.crossed():
            self.assertEqual(len({c.text for c in cases}), 1)
            self.assertEqual(len({c.answer for c in cases}), 1)
            self.assertEqual(len({c.clock.event for c in cases}), 1)
            self.assertEqual(len({c.clock.features()[0] for c in cases}), 2)
            self.assertEqual(len({c.clock.features()[5] for c in cases}), 2)
            self.assertEqual(len({c.program for c in cases}), 1)
            for c in cases:
                self.assertEqual(max(map(abs, strict_literals(c.text))) > 99, bool(extended))
                if family == "add":
                    self.assertEqual(ii_crossed.checked(c, self.engine).value, ii_crossed.ROOTS[i])
                else:
                    self.assertEqual(str(strict_literals(c.text)[int(i%4 in (1, 2))]), c.answer)
        for (name, _), group in ii_crossed.contrasts():
            a, b, foil = [ii_crossed.checked(c, self.engine) for c in group]
            self.assertNotEqual(a.value, foil.value)
            diffs = [i for i, (x, y) in enumerate(zip(a.features(), b.features(), strict=True)) if x != y]
            if name == "equivalent":
                self.assertFalse(diffs)
            elif name == "length":
                self.assertEqual(diffs, [44, 45])
            elif name == "opcode":
                self.assertEqual(diffs, [34, 35])
            else:
                self.assertLess(max(diffs), 32)
                if name == "low_bit":
                    self.assertEqual(len(diffs), 1)
                if name in ("low_bit", "same_sign", "adjacent"):
                    self.assertGreater(a.value*b.value, 0)
                if name == "opposite":
                    self.assertEqual(a.value, -b.value)
        observed = list(ii_supervision.swapped(self.engine))
        self.assertEqual(len(observed), 10)
        self.assertEqual(sum(changed and 27 <= bits <= 31 for _, changed, bits in observed), 9)

    def test_geometry(self):
        data = EVIDENCE["geometry"]
        self.assertEqual(data["input_rank"], 26)
        for key, snapshot in data["snapshots"].items():
            w = snapshot["reader"]
            for field in ("singular_values", "column_l2"):
                self.assertEqual(len(w[field]), 48)
                self.assertAlmostEqual(math.hypot(*w[field])/w["l2"], 1, places=6)
            self.assertAlmostEqual(w["l2"], EVIDENCE["checkpoints"][key]["l2"]["reader.weight"])
            self.assertEqual(sum(w["duplicate_projections"].values()), 0)
            for stage in snapshot["clock"].values():
                self.assertEqual(stage["bf16"]["pairs"], 96)
                self.assertEqual(stage["bf16"]["identical"], 0)
            if key in ("532", "64622"):
                self.assertEqual(snapshot["archive"]["n"], 8)
                self.assertLess(snapshot["archive"]["max_relative_rms_error"], .002)
        self.assertGreater(data["snapshots"]["64622"]["reader"]["first_energy"], .97)

    def test_real_tokenizer_and_candidate(self):
        path = artifact_home()/"data/broad-v1/tokenizer.json"
        if not path.is_file():
            self.skipTest("requires campaign tokenizer")
        tok = load_tokenizer(path)
        panel = ii_crossed.identity(tok, self.engine)
        self.assertEqual(json.loads(json.dumps(panel)), EVIDENCE["panel"])
        self.assertEqual((panel["original"]["best_call"], panel["original"]["best_opcode"]), (256, 128))
        self.assertEqual((panel["rotated"]["best_call"], panel["rotated"]["best_opcode"]), (128, 64))
        saved = json.loads((FIGURES/"ii-availability.json").read_bytes())
        observed = ii_candidate.audit(tok, self.engine, set())
        self.assertEqual(observed["sha256"], saved["sha256"])
        self.assertEqual(observed["joint_cells"], 48)
        self.assertEqual(observed["duplicate_inputs"], 0)
        self.assertEqual(saved["overlap"], 0)
        for counts in observed["cmp_by_parity"].values():
            self.assertEqual(counts, {-1: 128, 0: 128, 1: 128})

    def test_bfloat_rounding(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires the offline reader analysis environment")
        reader = runpy.run_path(str(ROOT/"scripts/ii-reader.py"))
        bf16 = reader["bf16"]
        values = np.array([1+2**-8, 1+3*2**-8, -1-2**-8], dtype=np.float32)
        self.assertEqual(bf16(values).tolist(), [1, 1+2**-6, -1])
        self.assertTrue(np.array_equal(bf16(bf16(values)), bf16(values)))
        with self.assertRaises(ArithmeticError):
            bf16(np.array([np.nan], dtype=np.float32))


class PairedPlaces(unittest.TestCase):
    def test_registered_margin(self):
        from cahokia.eval.ii_place_pair import magnitude
        path = Path(__file__).resolve().parents[1]/"docs/figures/ii-controls-71502.json"
        rows = json.loads(path.read_bytes())
        panel, = [r["crossed"] for entry in rows for r in entry["measurements"]
                  if r.get("crossed", {}).get("depth") == 2]
        measured = magnitude(panel)
        self.assertEqual((measured["n"], measured["digits"], measured["matched_digits"]), (80, 224, 23))
        self.assertAlmostEqual(measured["mean_margin"], .0180825799703598)
        self.assertEqual(measured["supplied_add_exact"], 0)
        panel["contrasts"]["adjacent/natural"]["n"] -= 1
        with self.assertRaises(ValueError):
            magnitude(panel)

    def test_private_root_order(self):
        from cahokia.eval.ii_place_pair import roots
        for path in (artifact_home()/"runs/ii-reviews").glob("*.jsonl"):
            with path.open() as f:
                for line in f:
                    if line.startswith('{"places":'):
                        panel = json.loads(line)["places"]
                        if panel["depth"] != 2:
                            continue
                        self.assertEqual(len(roots(panel)), 64)
                        observations = panel["observations"]
                        observations.reverse()
                        with self.assertRaises(ValueError):
                            roots(panel)
                        observations.reverse()
                        observations.pop()
                        with self.assertRaises(ValueError):
                            roots(panel)
                        return
        self.skipTest("requires a local completed Standard places observation")
