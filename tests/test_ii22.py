import json
import unittest
from itertools import islice, count

from cahokia.data.events import stream_at
from cahokia.runtime import ii22 as plan


class Screen(unittest.TestCase):
    def test_window(self):
        sequence = [plan.stream(plan.BASE+i) for i in range(800)]
        natural = (s for s in map(stream_at, count(plan.BASE-17)) if not s[0])
        self.assertEqual([s for s in sequence if not s[0]], list(islice(natural,640)))
        self.assertEqual(sequence[4::5], [(True,3839+i,(1,2,2,3)[i%4]) for i in range(160)])
        for i in (-1,800):
            with self.assertRaises(ValueError):
                plan.stream(plan.BASE+i)

    def test_latency_guard(self):
        speed = plan.SpeedGuard()
        self.assertFalse(speed.observe(dict(update=plan.BASE+1, stream="text",depth=1,update_seconds=100)))
        for i,ratio,stop in [(100,1.11,False),(200,1.,False),(300,1.12,False),(400,1.11,True)]:
            self.assertEqual(speed.observe(dict(update=plan.BASE+i,stream="text",depth=1,
                                                update_seconds=speed.cost["text1"]*ratio)),stop)

    def test_parent_integrity(self):
        pin = plan.artifact_home()/"milestones/cahokia-ii/ii-2h"
        if not pin.exists():
            self.skipTest("requires retained parent")
        old = plan.parent_state()
        plan.check_sources(pin,old,plan.SOURCE)
        self.assertEqual(old["next_event_cursor"], plan.EVENT)
        with self.assertRaises(ValueError):
            plan.check_sources(pin, dict(old,sources={**old["sources"],"optim/__init__.py":"0"*64}),plan.SOURCE)
        with self.assertRaises((ValueError,OSError)):
            plan.authorize(None,plan.artifact_home()/"checkpoints/managed-cahokia-ii")
        for changes in (dict(tokenizer_sha256="0"*64),dict(dataset_prefix_sha256=old["dataset_prefix_sha256"][::-1])):
            with self.assertRaises(ValueError):
                plan.continuation(changes,pin,{})
        root = plan.artifact_home()/"checkpoints/managed-cahokia-ii"
        current = json.loads((root/(root/"latest").read_text().strip()/"state.json").read_bytes())
        if current.get("events")==plan.VERSION:
            plan.validate(current)
            for key in ("serialization_slot","serialization_cycle","update","next_source_cursor",
                        "next_event_cursor","targets_seen"):
                with self.assertRaises(ValueError):
                    plan.validate({**current,key:current[key]+1})
