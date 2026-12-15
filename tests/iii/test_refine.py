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

    def test_grammar(self):
        from scripts.iii_refine.panels import cases, verify, FORMS
        from tests.iii.support import tokenizer
        from cahokia.iii.config import Config
        from dataclasses import replace

        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        s = dict(names=["oak", "bay", "fir"], root="public", values=[3, -5, 18], style=0, clock={})
        for style in (0, 1):
            s["style"] = style
            for form in (*FORMS, "repeat", "equal"):
                batch = list(cases([s], 3, form))
                for r in batch:
                    verify(r, tok, cfg, engine)
                if form in FORMS:
                    self.assertEqual(len(batch), 36)
                    with self.assertRaises(ValueError):
                        verify(replace(r, roles=r.roles[::-1]), tok, cfg, engine)

    @unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit CPU")
    def test_taps(self):
        from cahokia.iii.checks import cpu_check
        from cahokia.iii.config import Config
        from tests.iii.support import tokenizer
        from scripts.iii_refine.panels import cases

        with cpu_check():
            import mlx.core as mx
            import mlx.nn as nn
            from cahokia.iii.model import CahokiaIII
            from scripts.iii_select.model import capture, raw
            from scripts.iii_refine.selectors import init, pool, attention
            from scripts.iii_refine.context import grade

            model = CahokiaIII(Config.load())
            s = dict(
                names=["oak", "bay", "fir"], root="public", values=[3, -5, 18], style=1, clock={}
            )
            batch = list(cases([s], 3, "deducted"))[:6]
            y = mx.array([list(r.labels) for r in batch])
            f = capture(model, tokenizer(), batch)
            p = init(model, "reach")
            self.assertEqual(sum(v.size for v in p.values()), 29183)
            self.assertTrue(
                mx.array_equal(raw("pool", init(model, "pool"), f, {}), pool(p, f)).item()
            )
            g = mx.grad(lambda z: nn.losses.cross_entropy(pool(z, f), y, reduction="mean"))(p)
            for i in (0, 1):
                self.assertGreater(mx.linalg.norm(g["extra"][:, i]).item(), 0)
            self.assertTrue(
                mx.array_equal(
                    attention(p, f)[1], attention(dict(p, extra=g["extra"]), f)[1]
                ).item()
            )
            self.assertEqual(grade(batch, y.tolist())["right_hits"], [6])

    def test_equal_controls(self):
        from scripts.iii_refine.panels import cases

        s = dict(names=["oak", "fir"], values=[-5, 9], style=1, clock={}, root="first")
        events = list(cases([s, dict(s, root="second", values=[-5, 7])], 2, "equal"))
        self.assertEqual(len({e.event.text for e in events}), 8)
        self.assertTrue(all(e.event.answer == "0" and e.labels[0] != e.labels[1] for e in events))
