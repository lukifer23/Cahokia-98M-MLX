"""Use real MLX arrays, executable payloads and the actual admission contract."""

import tempfile
import unittest
from pathlib import Path

from cahokia.runtime import ii23_screen as plan


class Screen(unittest.TestCase):
    def test_zero_entry_and_control_closure(self):
        import mlx.core as mx
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.eval import ii23_late
        from cahokia.training.ii23 import initialize
        adapter,opt=initialize()
        self.assertEqual(sum(adapter.parameter_inventory().values()),102912)
        self.assertEqual(opt.step.item(),0)
        result=DecimalEngine().run(((2,0,1),),(12,-13))
        self.assertEqual(result.value,-1)
        actual=mx.array([result.features()])
        x=mx.array([[3,4,6,71,12,5,11,0]])
        step=ii23_late.positions(x,mx.array([2]),actual)
        self.assertEqual(step.tolist(),[[-1,-1,0,1,2,-1,-1,-1]])
        h=mx.ones((1,8,768),mx.bfloat16)
        self.assertTrue(mx.array_equal(h,ii23_late.condition(adapter.maps(),h,actual,step)).item())

    def test_checkpoint_roundtrip_and_corruption(self):
        from cahokia.training.checkpoint import save_checkpoint,verify_generation,restore_checkpoint
        from cahokia.training.ii import state_digest
        from cahokia.training.ii23 import initialize
        with tempfile.TemporaryDirectory() as d:
            model,opt=initialize()
            original=state_digest(model,opt)
            path=save_checkpoint(Path(d),model,opt,dict(update=0,phase="ii23-late"))
            with self.assertRaises(ValueError):
                restore_checkpoint(Path(d),model,opt,dict(update=1))
            self.assertEqual(restore_checkpoint(Path(d),model,opt,dict(update=0))[0],path)
            self.assertEqual(state_digest(model,opt),original)
            with (path/"optimizer.safetensors").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                verify_generation(path)

    def test_depth_timing(self):
        from cahokia.eval.ii23_audit import candidate_depth
        rows=[dict(depth=candidate_depth(i),seconds=1) for i in range(96)]
        self.assertEqual(plan.latency(rows),1.)
        rows[-1]["depth"]=0
        with self.assertRaises(ValueError):
            plan.latency(rows)

    def test_immutable_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/"decision.json"
            plan.immutable(target,dict(steps=512))
            with self.assertRaises(FileExistsError):
                plan.immutable(target,dict(steps=513))
            self.assertEqual(plan.read_json(target),dict(steps=512))
            self.assertEqual(target.read_bytes(), b'{"steps":512}\n')
            alias=target.with_name("alias.json")
            alias.symlink_to(target)
            with self.assertRaises(FileExistsError):
                plan.immutable(alias,dict(steps=513))
            self.assertEqual(target.read_bytes(), b'{"steps":512}\n')
