"""Public counterfactuals and optional full-size, untrained MLX CPU checks."""

from itertools import product
import os
import unittest

from scripts.confluence_analysis import behavior, crossed, gradients, managed


class Supplement(unittest.TestCase):
    def test_subsequent_approvals(self):
        for name in ("inspect-confluence", "inspect-parent", "inspect-control"):
            with self.assertRaises(PermissionError):
                managed.require_job(name, {})
            self.assertEqual(
                managed.require_job(name, {"audit": 4}).phase, "iii-confluence-analysis"
            )
            with self.assertRaises(PermissionError):
                managed.require_job(name, {"audit": 4, name: 5})

    def test_fixed_probes(self):
        order = [
            dict(stream=s, depth=d, update=i, index=i)
            for i, (s, d) in enumerate(list(product(("text", "event"), (1, 2, 3))) * 3)
        ]
        sampled = gradients.selected(order)
        self.assertEqual([r["update"] for r, _ in sampled], [3, 15, 4, 16, 5, 17])
        for x, y in sampled:
            self.assertEqual(x["depth"], y["depth"])
        with self.assertRaises(ValueError):
            gradients.selected(order[:6])

    def test_derivative_panel_pairs(self):
        from cahokia.iii.config import fingerprint

        order = []
        work = []
        for i, (stream, d) in enumerate(
            list(product(("text", "event"), (1, 2, 3))) * 3
        ):
            work.append(fingerprint([stream, i]))
            order.append(
                dict(update=25176 + i, stream=stream, index=i, depth=d, work=[work[-1]])
            )
        first = gradients.panel(order, work)
        self.assertEqual(len({r["matched"] for r in first}), 6)
        self.assertEqual(
            first[0], dict(event=3, depth=1, matched=fingerprint([work[3], work[0]]))
        )
        changed = work.copy()
        changed[3] = fingerprint(["replacement", 3])
        changed[9] = fingerprint(["replacement", 9])
        alternate = gradients.panel(order, changed)
        self.assertNotEqual(alternate[0]["matched"], first[0]["matched"])
        self.assertEqual(alternate[1:], first[1:])
        order[0]["work"] = [fingerprint(["changed-natural", 0])]
        altered = gradients.panel(order, work)
        self.assertNotEqual(altered[0]["matched"], first[0]["matched"])
        self.assertEqual(altered[1:], first[1:])

    def test_margin(self):
        scores = [0, 1, 2, 100, 3]
        self.assertEqual(behavior.margin(scores, 4, (0, 1, 2, 4)), 1)
        self.assertEqual(behavior.margin(scores, 1, (0, 1, 2, 4)), -2)
        with self.assertRaises(ValueError):
            behavior.margin(scores, 3, (0, 1, 2, 4))

    def test_signed_contrast_counts(self):
        # Exercise counts only. These binary scores are authored test conditions.
        def case(positive):
            data = dict(
                called=True,
                valid=True,
                supported=False,
                exact=positive,
                supported_exact=False,
                terminated=True,
                magnitude=True,
                width=True,
                emitted="pos",
                polarity=positive,
                aligned=positive,
                cue=True,
                operation=True,
                operands=False,
                duplicate=False,
                accidental=False,
            )
            return dict(
                op=2,
                signs="pos/neg",
                sign="pos" if positive else "neg",
                width=2,
                order="smaller",
                traits=("same", "none"),
                autonomous=data,
                marker=data,
                verified=data,
                opposite=dict(
                    data,
                    aligned=not positive,
                    polarity=not positive,
                    exact=not positive,
                ),
            )

        observed = [[case(True), case(False)]]
        result = crossed.summarize(observed)
        self.assertEqual(result["counts"]["return_pair"]["cue_both"], 2)
        self.assertEqual(result["counts"]["return_pair"]["both_polarities"], 0)
        self.assertEqual(
            result["aligned_minus_opposed"]["verified/polarity"]["delta"], 1
        )
        with self.assertRaises(ValueError):
            crossed.summarize([[case(True)]])


@unittest.skipUnless(
    os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit full CPU verification"
)
class FullSize(unittest.TestCase):
    def test_cached_scores_and_gradients(self):
        from cahokia.iii.checks import cpu_check
        from cahokia.compute.decimal import DecimalEngine
        from tests.iii.support import tokenizer

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.batch import Batch, encode
            from cahokia.iii.config import Config
            from cahokia.iii.inference import intervention
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.objectives import event_work, text_work
            from cahokia.iii.scoring import grade
            from cahokia.iii.snapshots import digests
            from cahokia.iii.training import Stepper, new_optimizer
            from scripts.confluence.model import Confluence
            from scripts.iii_select.model import initialize

            engine, tok = DecimalEngine(), tokenizer()
            base = CahokiaIII(Config.load())
            model = Confluence(initialize(base, "pool"))
            del base
            model.blend = mx.ones_like(model.blend) * 0.05
            model.eval()
            opt = new_optimizer(model)
            mx.eval(model.state, opt.state)
            initial = digests(model, opt)
            e = crossed.generate(set())[0][0]
            observed, detail = behavior.run(
                model, tok, engine, e, lambda: None, mode="marker"
            )
            reference = grade(e, intervention(model, tok, engine, e, "marker"), engine)
            for key in ("output", "tape", "writer", "margin"):
                self.assertEqual(observed[key], reference[key])
            self.assertIn("gate", detail["lhs"])
            self.assertEqual(behavior.summarize([detail])["counts"]["n"], 1)
            signed = crossed.observe(model, tok, engine, e, lambda: None)
            self.assertNotEqual(
                signed["verified"]["aligned"], signed["opposite"]["aligned"]
            )
            ex = encode(e, tok, engine, 64)
            work = event_work(Batch(2, (ex,), {}), 1)
            text = text_work([[0, 70, 71, 72]], [[70, 71, 72, 73]], 2)
            split = gradients.breakdown(
                Stepper(model, opt),
                work,
                text,
                gradients.projected(model, 2),
                lambda: None,
            )
            self.assertLess(split["component_residual"], 0.10)
            self.assertGreater(split["parts"]["route"]["norm"], 0)
            self.assertGreater(split["parts"]["fields"]["norm"], 0)
            self.assertGreater(split["parts"]["places"]["norm"], 0)
            self.assertEqual(digests(model, opt), initial)
