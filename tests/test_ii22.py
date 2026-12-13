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


class PairedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runpy

        cls.analysis = runpy.run_path(str(plan.ROOT/"scripts/ii22-report.py"))
        cls.data = json.loads((plan.ROOT/"docs/figures/ii-serialization.json").read_bytes())

    def test_decision_and_accounting(self):
        d = self.data
        gates = self.analysis["gates"](d["before"],d["after"],d["paired"],d["transitions"])
        self.assertEqual(gates,d["gates"])
        for k in ("reader","retention","integration"):
            self.assertFalse(all(gates[k].values()))
        t = d["training"]
        p = t["performance"]
        self.assertEqual((p["groups"]["events"]["n"],p["groups"]["text"]["n"]),(160,640))
        self.assertEqual(sum(t["prefix"][k] for k in ("neutral","program","direct")),160*16)
        self.assertTrue(t["timed_exit"])
        self.assertLessEqual(p["charged"],plan.SECONDS)
        self.assertEqual(t["state"]["next_source_cursor"],plan.TEXT+640*4096)
        self.assertEqual(t["state"]["next_event_cursor"],plan.EVENT+160*16)
        self.assertEqual(t["state"]["state_digest"],t["saves"][-1]["state"])
        self.assertTrue(all(x["passed"]==12 for x in d["controls"]))

    def test_private_pairs_and_denominators(self):
        d = self.data
        raw = []
        for r in d["outputs"][1:]:
            p = plan.directory()/f"{r['ledger']}-{r['mode']}.json"
            if not p.exists():
                self.skipTest("requires both private reviews")
            self.assertEqual(plan.sha(p),r["sha256"])
            raw.append(json.loads(p.read_bytes())["result"])
        a,b = raw
        self.assertEqual(a["inputs"],b["inputs"])
        self.assertEqual(self.analysis["aggregate"](b),d["after"])
        self.assertEqual(self.analysis["movement"](a,b),d["paired"])
        self.assertEqual(d["after"]["original"]["joint_relation"],{"counterexample":1})
        self.assertEqual(d["after"]["numerical"]["primary"]["changed"],0)
        with self.assertRaises(ValueError):
            self.analysis["movement"](a,dict(b,numbers=list(reversed(b["numbers"]))))
        with self.assertRaises(ValueError):
            self.analysis["selected"](dict(b,numbers=b["numbers"][1:]))
        with self.assertRaises(ValueError):
            self.analysis["documents"](a["documents"],b["documents"][1:])
