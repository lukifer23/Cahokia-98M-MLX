import unittest
from collections import Counter

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import ProgramEngine, literals
from cahokia.data.events import event
from cahokia.data.procedural import candidate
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
