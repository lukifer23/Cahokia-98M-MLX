import csv
import json
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import ProgramEngine, literals
from cahokia.data.events import event
from cahokia.data.procedural import candidate
from cahokia.eval import ii_transfer
from cahokia.eval.ii_diagnostics import alternatives, compare_program, result_probes, verify_event_counts
from cahokia.eval.temporal import OFFSETS, grade, scenarios
from cahokia.runtime.ii_health import exposure


class Procedures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ProgramEngine()

    def test_operand_grammar(self):
        for spec in (".5", "-.5", "+.5", "−7", "―4", "﹣3", "²", "٧", "４", "3.2", "2,000",
                     "2, 000", "1 000", "25%", "25 percent", "2/3", "09:45", "09.12.2026", "2026-12-11",
                     "12 - 16", "12 to 16", "12-16", "a12", "12a", "part_10", "3e8", "4.0E-3",
                     "10..4", "--3", "1'000", "5+4", "0x10", "0009", "0"*20000, "2147483648",
                     "-2147483649", "2" * 65537, "x 7. " * 33):
            with self.subTest(spec=spec[:32]), self.assertRaises(ValueError):
                strict_literals("value " + spec)
        self.assertEqual(strict_literals("x -2147483648. y +2147483647, z 0."), (-2**31, 2**31-1, 0))
        inputs = strict_literals("Start at -3. Subtract +7.")
        self.assertEqual(self.engine.run(((3, 0, 1),), inputs).value, -10)
        self.assertEqual(self.engine.run(((2, 0, 1),), strict_literals("x 2147483647. y 1.")).status, "overflow")

    def test_historical_shortcuts(self):
        clocks = [event("development", i) for i in range(5, 8192, 8)]
        self.assertEqual(Counter(r.answer for r in clocks[:4]), {"yes": 3, "unknown": 1})
        self.assertEqual(sum(c.answer == ("unknown" if c.clock.elapsed is None else
                                         "yes" if strict_literals(c.text)[0] >= 300 else "no")
                             for c in clocks), 818)
        expiry = [event("development", i) for i in range(2, 8192, 8)]
        self.assertEqual(sum(c.program[0][1] == (1 if strict_literals(c.text)[0] >= 300 else 2)
                             for c in expiry), 776)

    def test_transfer_edits(self):
        prompts, ages, lengths = set(), Counter(), Counter()
        for variants in ii_transfer.scenarios():
            base, edit = variants["base"], variants["edit"]
            self.assertNotEqual(base.answer, edit.answer)
            self.assertEqual(literals(base.text), literals(edit.text))
            self.assertEqual([ins[1:] for ins in base.program], [ins[1:] for ins in edit.program])
            if base.family == "registers":
                for key, other in (("base", "implicit"), ("edit", "both")):
                    self.assertEqual(variants[key].answer, variants[other].answer)
                    self.assertEqual(literals(variants[key].text), (*literals(variants[other].text), 2))
                    self.assertEqual(variants[other].program[1], (4, 32, 35))
            elif base.family == "expired":
                ages[base.clock.elapsed - literals(base.text)[0]] += 1
            else:
                lengths[len(base.program)] += 1
            for case in variants.values():
                self.assertEqual(base.clock, case.clock)
                self.assertNotIn(case.text, prompts)
                prompts.add(case.text)
                inputs = strict_literals(case.text)
                self.assertEqual(inputs, literals(case.text))
                executed = self.engine.run(case.program, inputs)
                self.assertEqual(executed.status, "ok")
                self.assertEqual(str(executed.value), case.answer)
                if case is edit:
                    # A fixed base tape on identical inputs cannot succeed on the pair.
                    self.assertNotEqual(self.engine.run(base.program, inputs).value, executed.value)
        self.assertEqual(len(prompts), 224)
        self.assertEqual(ages, {-9: 7, -1: 7, 0: 7, 9: 7})
        self.assertEqual(lengths, {n: 4 for n in range(2, 9)})

    def test_writer_labels_include_halt_and_mask_load(self):
        chains = [event("train", i).program for i in range(7, 512, 8)]
        for n in (2, 8):
            tape = next(p for p in chains if len(p) == n)
            fields = list(ii_transfer.labels(tape))
            self.assertEqual(len(fields), 3*n - 1 + int(n < 8))
            self.assertNotIn((0, 2, 32), fields)
            self.assertEqual((n, 0, 0) in fields, n < 8)
        self.assertEqual(list(ii_transfer.labels(())), [])

    def test_program_diversity_in_opening_receipts(self):
        path = Path(__file__).resolve().parents[1] / "docs/figures/ii-opening.csv"
        programs = {}
        with path.open(newline="") as stream:
            start = 0
            for row in csv.DictReader(stream):
                if row["stream"] == "text":
                    continue
                start = 0 if row["stream"] == "mastery" else start + 16
                fields = 0
                for i in range(start, start + 16):
                    tape = event("train", i).program
                    if tape:
                        programs.setdefault(tape, int(row["update"]))
                        fields += len(list(ii_transfer.labels(tape)))
                self.assertEqual(fields, int(row["program_fields"]))
        self.assertEqual(len(programs), 16)
        self.assertEqual(max(programs.values()), 248)
        for variants in ii_transfer.scenarios():
            for label, case in variants.items():
                self.assertEqual(case.program in programs, label == "base")

    def test_fixed_program_baseline_cannot_pass_transfer_pairs(self):
        # Execute the unedited instruction sequence on both sides of every operation edit.
        for variants in ii_transfer.scenarios():
            outcomes = {}
            for label, case in variants.items():
                fixed = variants["implicit" if label in ("implicit", "both") else "base"].program
                result = self.engine.run(fixed, literals(case.text))
                self.assertEqual(result.status, "ok")
                response = dict(answer=str(result.value), stop="turn", program=fixed, execution=asdict(result))
                outcomes[label] = ii_transfer.score(case, response, fixed, result)
            row = ii_transfer.contrast(outcomes)
            self.assertEqual(set(row), set(ii_transfer.metrics(variants["base"].family)))
            self.assertEqual(row["delta_value"], -1)
            self.assertTrue(row["base_joint"])
            self.assertFalse(row["edit_joint"])
            self.assertFalse(row["paired_value"])
            self.assertFalse(row["paired_exact"])
            if "implicit" in variants:
                self.assertEqual(row["implicit_delta_supplied_value"], 0)

    def test_behavioral_parity_checks_each_family(self):
        path = Path(__file__).resolve().parents[1] / "docs/figures/ii-periodic.json"
        row = json.loads(path.read_text())["evaluations"][-1]
        original = dict(row["families"], all=row["development"])
        other = {k: dict(v, seconds=0.) for k, v in original.items()}
        self.assertEqual(verify_event_counts(original, other), 32)
        other["chain"]["exact"] += 1
        with self.assertRaisesRegex(ArithmeticError, "chain"):
            verify_event_counts(original, other)
        del other["chain"]
        with self.assertRaises(ValueError):
            verify_event_counts(original, other)

    def test_counterfactuals(self):
        addresses = Counter()
        named_positions = Counter()
        for s in scenarios():
            cases = s.variants
            self.assertEqual(len({r.text for r in cases.values()}), 1)
            if cases["equal"].family == "records":
                prompt = cases["equal"].text
                target = prompt.split("Take ")[1].split()[0]
                named_positions[target, prompt.split(". ")[1].startswith(target)] += 1
            for k, offset in OFFSETS.items():
                case = cases[k]
                self.assertEqual(case.clock.elapsed, s.threshold + offset)
                self.assertEqual(case.clock.features()[:6], cases["equal"].clock.features()[:6])
                self.assertEqual(case.clock.features()[8:], cases["equal"].clock.features()[8:])
                if case.program:
                    addresses[case.program[0][1]] += 1
                    self.assertEqual(case.answer, str(self.engine.run(case.program, strict_literals(case.text)).value))
            self.assertNotEqual(cases["before"].answer, cases["equal"].answer)
            self.assertEqual(cases["equal"].answer, cases["after"].answer)
            correct = {k: (v.answer, v.program) for k, v in cases.items()}
            self.assertEqual(grade(s, correct)["matched"], 1)
            self.assertEqual(grade(s, dict.fromkeys(cases, correct["equal"]))["matched"], 0)
            self.assertEqual(grade(s, dict.fromkeys(cases, (None, None)))["irrelevant_invariance"], 0)
            correct["before"], correct["equal"] = correct["equal"], correct["before"]
            self.assertTrue(grade(s, correct)["incorrect_transition"])
        self.assertEqual(addresses, {1: 72, 2: 72, 3: 72, 4: 72})
        self.assertEqual(sorted(named_positions.values()), [12]*4)

    def test_proposed_pairs(self):
        lengths = set()
        for index in range(0, 2048, 2):
            left, right = (candidate(i, 0)[0] for i in (index, index+1))
            self.assertEqual(left.family, right.family)
            if left.family in ("validity", "dispatch"):
                self.assertEqual(left.text, right.text)
                self.assertNotEqual(left.clock.elapsed, right.clock.elapsed)
            else:
                self.assertNotEqual(bool(left.program), bool(right.program))
            for case in (left, right):
                operands = strict_literals(case.text)
                self.assertEqual(operands, literals(case.text))
                lengths.add(len(case.program))
                if case.program:
                    result = self.engine.run(case.program, operands)
                    self.assertTrue(result.status == "overflow" or str(result.value) == case.answer)
        self.assertEqual(lengths, set(range(9)))

    def test_interventions_are_isolated_and_addressed(self):
        seen = Counter()
        for case in [event("development", i) for i in range(32)] + list(result_probes()):
            if not case.program:
                continue
            inputs = strict_literals(case.text)
            reference = self.engine.run(case.program, inputs)
            self.assertEqual(str(reference.value), case.answer)
            if case.family == "readout":
                seen[reference.value] += 1
            trials = {k: (c, r) for k, c, r in alternatives(case, self.engine, inputs, reference)}
            self.assertEqual(trials["canonical"], (case, reference))
            self.assertEqual(trials["unavailable"][1].status, "unavailable")
            for bit in (0, 15, 31):
                target, changed = trials[f"flipped_{bit}"]
                self.assertEqual(case, target)
                self.assertEqual([i for i, (a, b) in enumerate(zip(reference.features(), changed.features()))
                                  if a != b], [bit])
            if case.family == "expired":
                changed, result = trials["relevant_time"]
                self.assertEqual(changed.text, case.text)
                self.assertNotEqual(case.program[0][1], changed.program[0][1])
                self.assertEqual(result.value, inputs[1 if changed.clock.elapsed < inputs[0] else 2]-inputs[3])
                self.assertNotEqual(reference.value, result.value)
        self.assertEqual(seen[0], 2)
        self.assertEqual(sorted(seen.values()), [2]*11)

    def test_alternative_programs_and_accidental_matches(self):
        case = next(result_probes())
        inputs = strict_literals(case.text)
        canonical = self.engine.run(case.program, inputs)
        def compare(program):
            return compare_program(case, program, self.engine.run(program, inputs), canonical, self.engine)
        self.assertTrue(compare(case.program)["exact_program"])
        self.assertTrue(compare(((2, 1, 0),))["consistent_alternative"])
        always_zero = compare(((1, 32, 32),))
        self.assertTrue(always_zero["alternative_value_match"])
        self.assertFalse(always_zero["consistent_alternative"])
        self.assertTrue(compare(())["empty"])
        self.assertTrue(compare(((1, 0, 32),))["wrong_value"])


class Accounting(unittest.TestCase):
    def test_discarded_vs_repeated(self):
        rows = [dict(stream=s, cursor=c, update=i, useful_targets=n, program_fields=0)
                for i, (s, c, n) in enumerate((("mastery", 0, 3), ("mastery", 0, 3),
                                               ("events", 0, 4), ("text", 0, 4096),
                                               ("text", 4096, 4096)), 1)]
        result = exposure(rows+rows[2:4], rows[:4], 3)
        self.assertEqual(result["events"]["replayed_examples"], 16)
        self.assertEqual(result["events"]["unique_surviving_examples"], 16)
        self.assertEqual(result["text"]["replayed_targets"], 4096)
        self.assertEqual(result["text"]["attempted_targets"], 12288)
        self.assertEqual(result["text"]["durable_targets"], 0)
        self.assertEqual(result["mastery"]["replayed_targets"], 0)
        self.assertEqual(result["mastery"]["repeated_training_targets"], 3)
