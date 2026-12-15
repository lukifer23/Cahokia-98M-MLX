"""Real token spans, control rows and end-to-end no-op check on public untrained III."""

from collections import Counter
from dataclasses import replace
import os
import unittest
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.checks import cpu_check
from scripts.iii_probe.data import rows
from scripts.iii_select.material import order, STEPS, BATCH
from tests.iii.support import tokenizer


class Select(unittest.TestCase):
    def test_matched_exposure(self):
        sizes = {2: 1536, 3: 8640}
        stream = list(order(sizes))
        self.assertEqual(len(stream), STEPS)
        self.assertEqual(stream, list(order(sizes)))
        self.assertEqual(Counter(i for i, _ in stream), {2: 128, 3: 384})
        for n in sizes:
            ix = [j for k, x in stream if k == n for j in x]
            self.assertEqual(len(ix), BATCH * len([1 for k, x in stream if k == n]))
            for i in range(0, len(ix) - sizes[n] + 1, sizes[n]):
                self.assertEqual(sorted(ix[i : i + sizes[n]]), list(range(sizes[n])))

    @unittest.skipUnless(os.getenv("CAHOKIA_III_MLX_CPU") == "1", "explicit MLX CPU")
    def test_gradient_and_dispatch(self):
        with cpu_check():
            import mlx.core as mx
            import mlx.nn as nn
            from cahokia.iii.inference import intervention
            from cahokia.iii.model import CahokiaIII
            from scripts.iii_select.model import initialize, capture, raw, ARMS, Scorer, apply_first
            from scripts.iii_select.learn import statistics

            tok, engine = tokenizer(), DecimalEngine()
            model = CahokiaIII(Config.load())
            sample = dict(
                names=["violet", "silver", "sienna"],
                values=[12, -5, 9],
                clock={},
                style=1,
                root=fingerprint(["public"]),
            )
            events = list(rows(sample, controls=False))[:6]
            f = capture(model, tok, events)
            stats = statistics({3: f})
            labels = mx.array([list(e.labels) for e in events])
            for arm in ARMS:
                p = initialize(model, arm)

                def loss(params):
                    return nn.losses.cross_entropy(
                        raw(arm, params, f, stats), labels, reduction="mean"
                    )

                value, g = mx.value_and_grad(loss)(p)
                self.assertTrue(mx.isfinite(value).item())
                self.assertGreater(sum(mx.linalg.norm(v).item() for v in g.values()), 0)
                writer = model.writer(f["marker"]).reshape(-1, 8, 88)
                changed = apply_first(writer, raw(arm, p, f, stats))
                self.assertTrue(mx.array_equal(changed[:, 1:], writer[:, 1:]).item())
                for i, j in ((0, 8), (11, 48), (51, 88)):
                    self.assertTrue(mx.array_equal(changed[:, 0, i:j], writer[:, 0, i:j]).item())
                if arm == "categorical":
                    self.assertTrue(mx.allclose(changed, writer, atol=1e-5).item())
            event = events[0].event
            baseline = intervention(model, tok, engine, event, "marker", limit=2)
            wrapper = Scorer(model, tok, event.text, "pool", p, stats, 0)
            answer = intervention(wrapper, tok, engine, event, "marker", limit=2)
            self.assertEqual(replace(answer, seconds=0), replace(baseline, seconds=0))
            self.assertIsNotNone(wrapper.selected)
            with self.assertRaises(ValueError):
                intervention(
                    Scorer(model, tok, events[1].event.text, "pool", p, stats),
                    tok,
                    engine,
                    event,
                    "marker",
                    limit=2,
                )

    def test_new_held_arithmetic(self):
        from scripts.iii_probe.data import _available, assign, edge
        from scripts.iii_foundation.binding import panel
        from scripts.iii_analysis.curriculum import identities
        from scripts.iii_route import display
        from scripts.iii_select.material import new_groups, variants
        from itertools import combinations

        cfg, tok, engine = Config.load(), tokenizer(), DecimalEngine()
        prior = display.panel(cfg, tok, engine, lambda: None)[0]
        blocks = [*[p.events for _, p in panel(cfg, tok, engine)], *prior]
        old = {pair for g in blocks for pair in identities(g)}
        specs = assign(cfg.seed, _available(cfg, tok, engine), old)
        for s in specs:
            for k in ("values", "wide", "extra"):
                if s[k]:
                    old.update(edge(a, b) for a, b in combinations(s[k], 2))
        fresh = new_groups(cfg, tok, engine, specs)
        self.assertEqual(len(fresh), 128)
        for s in fresh:
            for k in ("values", "wide"):
                for a, b in combinations(s[k], 2):
                    self.assertNotIn(edge(a, b), old)
                    old.add(edge(a, b))
            base = list(variants(s, "base"))
            reverse = list(variants(s, "reverse_syntax"))
            self.assertEqual(
                [(v.event.program, v.event.answer) for v in base],
                [(v.event.program, v.event.answer) for v in reverse],
            )
            self.assertTrue(
                all(x.event.text != y.event.text for x, y in zip(base, reverse, strict=True))
            )
            for r in reverse:
                self.assertEqual(
                    int(r.event.answer),
                    engine.run(r.event.program, tuple(s["values"][i] for i in r.order)).value,
                )
