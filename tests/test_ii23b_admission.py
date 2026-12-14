"""Public checks for limits and restoration identity. No ledger or checkpoint is opened."""

import json
import runpy
import unittest
from pathlib import Path

from cahokia.runtime import ii23b as plan
from cahokia.data.ii23b import DIGITS
from cahokia.data.ii23b_stream import depth

ROOT=Path(__file__).resolve().parents[1]


class Admission(unittest.TestCase):
    def test_no_partial(self):
        f=plan.budget
        self.assertEqual(f("matched","prepare",[],1800,480),75)
        for remaining,shared in [(1799,480),(1800,479)]:
            with self.assertRaises(ValueError):
                f("matched","prepare",[],remaining,shared)
        with self.assertRaises(ValueError):
            f("matched","A-proof",[],9999,1000)
        self.assertEqual(f("candidate-only","prepare",[],960,240),75)

    def test_accounting(self):
        # Boundary arithmetic only. No test inputs are treated as scientific receipts.
        path=plan.schedule("matched")
        rows=[]
        for i,task in enumerate(path):
            phase=plan.phase(task)
            room=plan.budget("matched",task,rows,1800,480)
            if task.endswith("continue"):
                self.assertEqual(room,230)
            if task.endswith("review"):
                self.assertEqual(room,590)
            with self.assertRaises(ValueError):
                plan.budget("matched",task,rows+[(plan.ORIGIN+i+1,phase,"",10,"completed")],1800,480)
            rows.append((plan.ORIGIN+i+1,phase,"",10,"completed"))
        for bad in ("failed","interrupted",None):
            with self.assertRaises(ValueError):
                plan.budget("matched",path[1],[(322,plan.PHASE,"",1,bad)],1800,480)
        with self.assertRaises(ValueError):
            plan.budget("matched",path[1],[(322,plan.PHASE,"",121,"completed")],1800,480)

    def test_request(self):
        req=plan.request("matched","f5200c6a7f19496a71875cf7ec792a429b44116f")
        self.assertEqual(req["frozen"]["base"]["update"],76804)
        self.assertEqual(req["frozen"]["predecessor"]["update"],77604)
        self.assertEqual(req["last_adapter"]["step"],512)
        self.assertEqual(req["arms"]["B"],DIGITS)

    def test_continuation_contract(self):
        mod=runpy.run_path(str(ROOT/"scripts/ii23b.py"))
        source=json.loads((ROOT/"docs/figures/ii23-screen.json").read_bytes())
        data=dict(public=dict(semantic=source["support"]["sha256"]),batches=source["blocks"])
        metadata=dict(arm="B",rendering=DIGITS,semantic=data["public"]["semantic"],
                      next_example=mod["next_identity"](data,1),update=1,rows=16,rate=.001/32)
        fn=mod["validate_restore"]
        fn(metadata,"B",data,1,.001/32)
        for k in metadata:
            with self.assertRaises(ValueError):
                fn(dict(metadata,**{k:None}),"B",data,1,.001/32)
        self.assertIsNone(mod["next_identity"](data,512))
        self.assertIn(depth(1),(1,2,3))
