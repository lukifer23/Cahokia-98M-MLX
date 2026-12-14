"""Run a single locked CPU profile on public inputs. The live weights never change."""

import json
import os
import time
import unittest


def measure(*, bf16=False):
    from cahokia.iii.checks import cpu_check

    with cpu_check():
        import mlx.core as mx
        from cahokia.iii.config import Config
        from cahokia.iii.model import CahokiaIII
        from cahokia.iii.training import Stepper, new_optimizer
        from cahokia.iii.profile import dispatch, global_attention, transformations
        from cahokia.iii.snapshots import digests
        from cahokia.iii.objectives import event_work
        from cahokia.iii.batch import group, Batch
        from cahokia.compute.decimal import DecimalEngine
        from tests.iii.support import tokenizer

        start = time.monotonic()

        def guard():
            if time.monotonic() - start > 20:
                raise TimeoutError("CPU profile exceeded its engineering bound")

        config = Config.load()
        dtype = mx.bfloat16 if bf16 else mx.float32
        model = CahokiaIII(config)
        opt = new_optimizer(model)
        engine = DecimalEngine()
        t = tokenizer()
        stepper = Stepper(model, opt, dtype=dtype, compile=False)
        mx.eval(model.state, opt.state)
        before = digests(model, opt)
        examples = group(config, t, engine, "development", "register", 0)[0]
        work = event_work(Batch(2, examples[:2], {}), 1)
        gradients, norm, gradient = stepper.gradients(work, profile=True, guard=guard)
        transforms = transformations(stepper, gradients, norm, guard)
        del gradients
        routing = dispatch(model, t, engine, examples[0].event, dtype, guard)
        cache = global_attention(model, dtype, guard)
        guard()
        if digests(model, opt) != before:
            raise ArithmeticError("profile modified model or optimizer bytes")
        return dict(
            device="cpu",
            dtype="bfloat16" if bf16 else "float32",
            mlx=mx.__version__,
            config=config.identity,
            gradient=gradient["microbatches"],
            reduction=gradient["reduction_seconds"],
            transforms=transforms,
            routing=routing,
            cache=cache,
            seconds=time.monotonic() - start,
        )


@unittest.skipUnless(
    os.environ.get("CAHOKIA_III_PROFILE_CPU") == "1", "explicit synchronized CPU profile"
)
class Profile(unittest.TestCase):
    def test_profile(self):
        out = measure()
        cols = out["transforms"]["groups"]
        self.assertEqual(set(cols), {"muon", "embedding", "auxiliary"})
        self.assertEqual(sum(v["parameters"] for v in cols.values()), 79946240)
        self.assertGreater(out["transforms"]["finite"], 0)
        self.assertEqual(len(out["gradient"]["times"]), 2)
        for k, cost in out["cache"]["timings"].items():
            self.assertEqual(cost["retained_bytes"], int(k) * (2 * 192 + 1) * 4)
        self.assertEqual(list(out["cache"]["timings"]), ["256", "1024", "2048"])
        self.assertGreater(out["routing"]["reference_median"], 0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16", action="store_true")
    print(
        json.dumps(
            measure(bf16=parser.parse_args().bf16), sort_keys=True, indent=2, allow_nan=False
        )
    )
