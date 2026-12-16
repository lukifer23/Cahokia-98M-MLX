"""No campaign access. Check the full registered intervention, reserves and action order."""

import os
import unittest
from dataclasses import replace
from scripts.confluence import spec
from scripts.confluence_analysis import managed
from scripts.confluence_next import admit, recipe


class Rules(unittest.TestCase):
    def test_sequence(self):
        done = {"inspect-retention": 1}
        order = list(admit.RESERVE)
        for j, name in enumerate(order):
            with self.assertRaises(PermissionError):
                managed.require_job(name, {})
            job = managed.require_job(name, done)
            self.assertGreaterEqual(
                admit.RESERVE[name],
                sum(managed.JOBS[k].limit for k in order[j + 1 :]) + 90,
            )
            self.assertEqual(
                job.phase in ("iii-qualify", "iii-train"), name in admit.TRAIN
            )
            done[name] = j + 2
            with self.assertRaises(PermissionError):
                managed.require_job(name, done)
        self.assertEqual((spec.BASE, admit.QUALIFIED, spec.END), (25175, 25239, 28247))

    def test_admission(self):
        self.assertEqual(len(admit.policy()), 64)
        scripts = managed.sources()
        chosen = admit.scientific_sources(scripts)
        for file in (
            "confluence/model.py",
            "confluence/review.py",
            "confluence/worker.py",
            "confluence_next/recipe.py",
            "confluence_next/rehearsal.py",
            "confluence_next/worker.py",
            "confluence_next/visible.py",
            "confluence_next/material.py",
        ):
            self.assertIn(file, chosen)
        with self.assertRaises(ValueError):
            admit.scientific_sources({**scripts, "confluence/model.py": "0" * 64})
        orig = spec.config()
        cfg = recipe.config()
        self.assertEqual(cfg.model, orig.model)
        self.assertEqual(
            cfg,
            replace(
                orig,
                training=replace(
                    orig.training,
                    adam_lr=cfg.training.adam_lr,
                    muon_lr=cfg.training.muon_lr,
                ),
            ),
        )
        self.assertEqual(cfg.training.clip_norm, 1.0)
        self.assertEqual(cfg.training.save_seconds, 1200)
        self.assertEqual(cfg.training.validation_seconds, 1800)

    def test_identifiers(self):
        from scripts.confluence_next import identifiers as names
        from cahokia.iii.events import scenario
        from cahokia.iii.batch import operands
        from cahokia.iii.config import Config
        from collections import Counter

        cfg = Config.load()
        names.validate()
        for kind in ("records", "binding", "conditional"):
            counts = Counter()
            for j in range(40):
                cases = scenario(cfg.seed, "train", kind, j)
                altered = tuple(names.rename(cfg.seed, kind, j, cases))
                counts[names.vocabulary(cfg.seed, kind, j)] += 1
                self.assertEqual(len(set(e.root for e in altered)), 1)
                for x, y in zip(cases, altered, strict=True):
                    self.assertEqual(operands(x), operands(y))
                    self.assertEqual(replace(y, text=x.text, root=x.root), x)
                    self.assertNotEqual(x.root, y.root)
            self.assertEqual(counts, {k: 10 for k in names.SETS.values()})
        with self.assertRaises(ValueError):
            tuple(names.rename(cfg.seed, "binding", 2, cases))
        with self.assertRaises(ValueError):
            names.Coverage().report()

    @unittest.skipUnless(
        os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "full-size MLX CPU"
    )
    def test_migration_and_update(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.config import Config
            from cahokia.iii.training import Stepper, new_optimizer, validate_optimizer
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.objectives import event_work
            from cahokia.compute.decimal import DecimalEngine
            from scripts.confluence_next import rehearsal
            from scripts.confluence.model import Confluence
            from scripts.confluence.worker import migrate
            from scripts.iii_select.model import initialize
            from tests.iii.support import tokenizer

            base = CahokiaIII(Config.load())
            old = new_optimizer(base)
            net = Confluence(initialize(base, "pool"))
            net._config = recipe.config()
            opt = new_optimizer(net)
            self.assertEqual(
                migrate(base, old, net, opt, 0),
                dict(weights=119, slots=160, new_moments=14),
            )
            self.assertEqual(
                validate_optimizer(net.config, opt, 0),
                validate_optimizer(base.config, old, 0),
            )
            batch = rehearsal.examples(
                net.config, tokenizer(), DecimalEngine(), 2096, set(), set()
            )
            work = event_work(batch, 4)
            stepper = Stepper(net, opt, dtype=mx.float32)
            self.assertEqual(
                Stepper(base, old, dtype=mx.float32).evaluate(work),
                stepper.evaluate(work),
            )
            del base, old
            for i in (1, 2):
                r = stepper.step(work, 1.0, i)
                self.assertEqual(r["work"], batch.identity)
                self.assertEqual(r["exposure"], dict(batch.exposure()))
                for k in ("reader", "writer", "blend", "clock", "shared"):
                    self.assertGreater(r["gradient_groups"][k], 0.0)
                self.assertEqual(r["gradient_groups"]["selector"] > 0, i == 2)
                for actual, expected in zip(
                    validate_optimizer(net.config, opt, i),
                    (0.0075, 0.0005, 0.0005),
                    strict=True,
                ):
                    self.assertAlmostEqual(actual, expected, places=9)
            self.assertGreater(
                mx.linalg.norm(net.reader.progress.remaining).item(), 0.0
            )
