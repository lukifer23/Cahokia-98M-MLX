import unittest

from cahokia.compute.integers import strict_literals
from cahokia.compute.decimal import DecimalEngine
from cahokia.iv.spans import extract


class Occurrences(unittest.TestCase):
    def test_operator_requests(self):
        engine = DecimalEngine()
        old_errors = 0
        for phrase, expected in [
            ("We had 18 parts and sold 7. What's left?", (18, 7)),
            ("We had 18 parts and sold 7. What’s left?", (18, 7)),
            ("A same-day sale reduced 18 units by 7.", (18, 7)),
            ("Change the count from 18 to 16. Deduct 7.", (18, 16, 7)),
            ("The count was 18, revised to 16. Deduct 7.", (18, 16, 7)),
            ("Stock cost $18. Return $7. What is left?", (18, 7)),
        ]:
            with self.subTest(phrase):
                try:
                    strict_literals(phrase)
                except ValueError:
                    old_errors += 1
                found = extract(phrase)
                self.assertEqual(found.status, "ok")
                self.assertEqual(found.values, expected)
                # Exercise the real ABI separately from extraction. This tape is a test vector.
                tape = ((3, len(expected) - 2, len(expected) - 1),)
                out = engine.run(tape, found.values)
                self.assertEqual((out.status, out.value), ("ok", expected[-2] - 7))
        self.assertEqual(old_errors, 4)

    def test_occurrences_are_distinct(self):
        text = "📦 A17 had “−7” in stock. R2D2 had ‘−7’. Return $+5,000 or -$14."
        got = extract(text)
        self.assertEqual(got.values, (-7, -7, 5000, -14))
        self.assertEqual([s.index for s in got.spans], [0, 1, 2, 3])
        self.assertEqual(
            [text[s.start : s.end] for s in got.spans], ["−7", "−7", "$+5,000", "-$14"]
        )
        for s in ("Call R2D2 and A17.", "“Don’t panic!”", "Un café ☕"):
            self.assertEqual(extract(s).status, "empty")
        self.assertEqual(extract("−2,147,483,648 or +2147483647").values, (-(2**31), 2**31 - 1))
        self.assertEqual(extract("🧮 18, 7, -2, 0").values, (18, 7, -2, 0))
        self.assertEqual(extract("Rose46: 193. Blue4: -26.").values, (193, -26))
        self.assertEqual(len(extract(", ".join(map(str, range(32)))).spans), 32)

    def test_reject_whole_ambiguous_request(self):
        bad = [
            "3.14",
            "$.99",
            "1,23",
            "1,0000",
            "0,120",
            "1_000",
            "$1.00",
            "$$4",
            "€18",
            "18%",
            "2026-12-23",
            "12/23/26",
            "Nov 30",
            "15 March 2023",
            "12:30",
            "2−4",
            "1 + 2",
            "4 * 12",
            "2–5",
            "1 / 4",
            "2 3",
            "7'8",
            "18kg",
            "4e2",
            "⅜",
            "18½",
            "− 7",
            "++7",
            "-+4",
            "#15",
            "18-",
            "1:10",
            "v1.3",
            "9\u200b6",
            "１２",
            "7 , 100",
            "6. 2",
            "$ 1",
            "-2147483649",
            "2147483648",
            "012",
            "1" * 1024,
            ", ".join(map(str, range(33))),
        ]
        for value in bad:
            with self.subTest(value):
                result = extract("There were 42. Now use " + value + ".")
                self.assertEqual((result.status, result.values), ("unsupported", ()))
        with self.assertRaises(ValueError):
            extract("x" * 65537)
