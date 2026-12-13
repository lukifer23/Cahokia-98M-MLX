"""Real integer transport, frozen evidence and II.1 training checks."""

import math
import random
import unittest
from dataclasses import replace

from cahokia.campaign import artifact_home
from cahokia.compute import MAX_I32, MIN_I32
from cahokia.compute.decimal import DecimalEngine, DecimalReturn, digits
from cahokia.compute.program import Execution, ProgramEngine
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval import ii_encoding, ii_places


class ValueFeatures(unittest.TestCase):
    def test_signed_bijections(self):
        rng = random.Random("ii-encoding-roundtrip")
        values = {MIN_I32, MAX_I32, 0, 1, -1}
        values.update(rng.randint(MIN_I32, MAX_I32) for _ in range(4096))
        for base in (2, 10):
            for k in range(32):
                for i in (-1, 0, 1):
                    v = base**k+i
                    if v <= MAX_I32:
                        values.update((v, -v))
        for kind in ii_encoding.CODES:
            for v in values:
                x = ii_encoding.encode(v, kind)
                self.assertTrue(all(0 <= n <= 1 for n in x))
                self.assertEqual(ii_encoding.decode(x, kind), v)
        for v in (None, True, .5, -2**31-1, 2**31):
            with self.assertRaises(ValueError):
                digits(v)
        for bad in ([0.]*32, digits(10)[:-1]+[math.nan], digits(3)[:20]+[0.]*12):
            with self.assertRaises(ValueError):
                ii_encoding.decode(bad, ii_encoding.VERSION)

    def test_actual_return_metadata(self):
        engines = ProgramEngine(), DecimalEngine()
        for program, args, status in ((((2, 0, 1),), (7, -7), "ok"), (((1, 0, 32),), (MIN_I32,), "ok"),
                                      (((2, 0, 1),), (MAX_I32, 1), "overflow"), ((), (), "invalid")):
            original, candidate = (engine.run(program, args) for engine in engines)
            self.assertEqual(candidate.status, status)
            self.assertEqual(vars(original), vars(candidate))
            self.assertEqual(candidate.features()[32:], original.features()[32:])
            if status == "ok":
                self.assertEqual(candidate.features()[:32], digits(original.value))
                self.assertEqual(replace(candidate, value=1).features()[:32], digits(1))
            else:
                self.assertFalse(any(candidate.features()[:32]))
        self.assertEqual(DecimalReturn("unavailable").features(), Execution("unavailable").features())

    def test_transfer(self):
        path = artifact_home()/"data/broad-v1/tokenizer.json"
        if not path.exists():
            self.skipTest("requires the campaign tokenizer")
        tokenizer = load_tokenizer(path)
        for engine in ProgramEngine(), DecimalEngine():
            self.assertEqual(ii_places.identity(tokenizer, engine), ii_places.FROZEN)
        for (k, i), pair in ii_places.transfer():
            a, b = (int(c.answer) for c in pair)
            self.assertEqual(abs(a-b), 1)
            self.assertGreater(a*b, 0)
            self.assertEqual(k == "reserved", 70000 <= abs(a) < 80000)
