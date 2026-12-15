"""Public boundary checks for the supplemental evidence path."""

import unittest
from itertools import combinations
import os
from cahokia.iii.events import Event
from cahokia.iii.execution import Clock, Call
from cahokia.iii.config import CALL, TURN
from cahokia.iii.scoring import grade
from cahokia.compute.decimal import DecimalEngine
from scripts.iii_refine.audit import population, pack
from scripts.iii_refine.study import limits, PHASE


class Reconciliation(unittest.TestCase):
    @unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "production Response imports MLX")
    def test_disjoint(self):
        from cahokia.iii.inference import Response
        from cahokia.iii.config import DIGITS

        # The scorer consumes public deterministic response fields. WASM verifies the successful tape.
        engine = DecimalEngine()
        tape = ((3, 0, 1),)
        required = Event("public", "action", "a", "12 minus 9", Clock(), "3", tape)
        direct = Event("public", "action", "b", "12 or 9", Clock(), "12")

        def answer(event, text, *, call=False, stop="turn"):
            tokens = tuple(DIGITS[int(ch)] for ch in text)
            response = Response(
                condition="autonomous",
                first=CALL if call else tokens[0],
                stop=stop,
                control=TURN if stop == "turn" else None,
                tokens=tokens,
                text=text,
                marker_margin=0,
                turn_probability=0,
                marker_probability=0,
                seconds=0,
                execution=Call(tape, engine.run(tape, [12, 9])) if call else None,
            )
            return grade(event, response, engine)

        def counts(*rows):
            return population(
                [
                    dict(
                        scenario="s",
                        family="action",
                        requests=[[r["member"], "autonomous", r["required"]] for r in rows],
                        rows=rows,
                    )
                ]
            )["total"]

        a = answer(required, "3")
        b = answer(direct, "12")
        self.assertTrue(a["clean"])
        self.assertEqual(counts(a, b)["clean"], 1)
        self.assertEqual(counts(a, b)["declined_exact"], 1)
        self.assertEqual(counts(a, answer(direct, "12", call=True))["false"], 1)
        self.assertEqual(counts(answer(required, "3", call=True))["joint"], 1)
        self.assertEqual(counts(answer(required, "3", call=True, stop="length"))["joint"], 0)
        with self.assertRaises(ValueError):
            counts(a, a)
        with self.assertRaises(ValueError):
            counts(dict(a, stopped=False))

    def test_exact_packing(self):
        pool = {
            p
            for t in [(3, 7, 12), (3, 7, 16), (7, 12, 19), (3, 12, 23)]
            for p in combinations(t, 2)
        }
        n, selected = pack(pool)
        self.assertEqual((n, len(selected)), (4, 3))
        self.assertEqual(selected, pack(set(reversed(sorted(pool))))[1])

    def test_pools(self):
        spent = dict.fromkeys(PHASE, 0)
        w = dict(deadline=10000, caps=dict.fromkeys(PHASE, 100))
        for args in [
            dict(request=("train", 101), now=0),
            dict(request=("diagnostic", 1), now=9999),
        ]:
            with self.assertRaises((PermissionError, TimeoutError)):
                limits(w, spent, 0, **args)
        with self.assertRaises(PermissionError):
            limits(w, spent, 513 << 20)

    @unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit CPU decoder")
    def test_decoder_to_aggregate(self):
        from cahokia.iii.checks import cpu_check
        from cahokia.iii.config import Config
        from tests.iii.support import tokenizer
        from scripts.iii_refine.replay import ask

        with cpu_check():
            from cahokia.iii.model import CahokiaIII

            e = Event("public", "action", "a", "12 minus 9", Clock(), "3", ((3, 0, 1),))
            row, _ = ask(CahokiaIII(Config.load()), tokenizer(), DecimalEngine(), e, lambda: None)
            self.assertGreater(row["seconds"], 0)
            self.assertEqual(
                population(
                    [
                        dict(
                            scenario="s",
                            family="action",
                            requests=[["a", "autonomous", True]],
                            rows=[row],
                        )
                    ]
                )["total"]["required"],
                1,
            )
