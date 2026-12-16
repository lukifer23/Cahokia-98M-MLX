import os
import unittest


@unittest.skipUnless(os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "full-size MLX CPU")
class Projection(unittest.TestCase):
    def test_frozen_prediction_and_live_native_update(self):
        from cahokia.iii.checks import cpu_check

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII
            from cahokia.iii.training import Stepper, new_optimizer, validate_optimizer
            from cahokia.iii.snapshots import digests
            from cahokia.iii.objectives import text_work
            from cahokia.iii.config import Config
            from scripts.confluence.model import Confluence
            from scripts.iii_select.model import initialize
            from scripts.confluence_next import recipe
            from scripts.retention.opening import predictor

            model = Confluence(initialize(CahokiaIII(Config.load()), "pool"))
            cfg = recipe.config()
            model._config = cfg
            opt = new_optimizer(model)
            stepper = Stepper(model, opt, dtype=mx.float32)
            work = text_work([[0, 17, 23, 37, 17, 2]], [[17, 23, 37, 17, 2, 1]], 2)
            predict = predictor(opt, cfg)
            for j in range(2):
                base = digests(model, opt)
                g, n, metrics = stepper.gradients(work)
                proposal = predict(model, g, n)
                self.assertEqual(proposal, predict(model, g, n))
                self.assertEqual(digests(model, opt), base)
                validate_optimizer(cfg, opt, j)
                self.assertTrue(stepper.apply(g, mx.array(1.0, mx.float32), n).item())
                validate_optimizer(cfg, opt, j + 1)
                self.assertNotEqual(base, proposal)
                self.assertEqual(digests(model, opt), proposal)
