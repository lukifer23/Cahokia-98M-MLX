"""Small CPU invariants. No MLX, training data materialization or model files."""

import json
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.decimal import DecimalEngine
from cahokia.data import ii23b as target, ii23b_stream as stream
from cahokia.data.events import Clock
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval import ii23_pairs as source
from cahokia.runtime.ii22 import canonical, sha

PUBLIC = Path(__file__).resolve().parents[1]/"docs"/"figures"


class Targets(unittest.TestCase):
    def test_domain(self):
        from cahokia.compute import MIN_I32, MAX_I32
        reverse = {v:k for k,v in target.ALPHABET.items()}
        for value in [MIN_I32,MAX_I32,0,-10100,10000,77777,*(
                s*(10**i+j) for s in (-1,1) for i in range(10) for j in (-1,0,1))]:
            seq = target.digit_ids(str(value))
            self.assertEqual(seq[-1],5)
            self.assertEqual("".join(reverse[k] for k in seq[:-1]),str(value))
        for bad in ("-0","001","-01","+1","00","−4","１","3.5"," 1","2\n",True,1,
                    str(MAX_I32+1), str(MIN_I32-1), "0"*2000, ""):
            with self.assertRaises(ValueError):
                target.digit_ids(bad)

    def test_alignment_and_rejection(self):
        engine = DecimalEngine()
        def example(y):
            out = engine.run(((2,0,1),),(7,y))
            return target.align((3,25,5,4),target.digit_ids(str(out.value)),Clock().features(),
                                out.features(),2)
        a,b = example(-8),example(-17)
        target.check_pair(a,b)
        self.assertEqual(a.turn,a.decision)
        self.assertEqual(b.turn,b.decision+1)
        for r in (a,b):
            self.assertEqual(len(r.inputs),128)
            self.assertEqual(r.inputs[r.marker],6)
            self.assertEqual(r.labels[:r.turn],r.inputs[1:r.turn+1])
            self.assertEqual(r.labels[r.turn],5)
            self.assertEqual(r.active,tuple(r.marker<=j<=r.turn for j in range(128)))
        for bad in (replace(b,decision=b.turn),replace(b,payload=a.payload),
                    replace(b,clock=tuple(Clock(event=1).features()))):
            with self.assertRaises(ValueError):
                target.check_pair(a,bad)

    def test_schedule_and_nominal_denominators(self):
        hist=json.loads((PUBLIC/"ii23-audit.json").read_text())["pairs"]
        a,b=hist["512"],hist["1024"]
        self.assertEqual([b["rows"]-b[k] for k in ("contexts","computations")],[4,1])
        digits=sum(int(k)*(n-a["lengths"][k]) for k,n in b["lengths"].items())
        self.assertEqual(digits+b["counts"]["negative"]-a["counts"]["negative"]+8192,36123)
        self.assertEqual(b["counts"]["tokens"]-a["counts"]["tokens"],26843)
        for i in range(0,512,32):
            self.assertEqual(Counter(stream.depth(i+j) for j in range(32)),{1:8,2:16,3:8})

    def test_additional_transfer(self):
        trials=stream.reserve(DecimalEngine(),set(),set())
        self.assertEqual(len({c.answer for t in trials for c in (t.case,t.foil)}),128)
        self.assertTrue(all(t.case.clock==t.foil.clock for t in trials))
        again=stream.reserve(DecimalEngine(),{int(trials[0].case.answer)},set())
        self.assertNotEqual(again[0],trials[0])
        self.assertEqual(again[1],trials[1])


class Registered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=artifact_home()/"data/broad-v1/tokenizer.json"
        if not path.exists():
            raise unittest.SkipTest("needs the existing tokenizer only")
        if sha(path)!=json.loads((PUBLIC/"ii23-screen.json").read_text())["policy"]["base"]["tokenizer"]:
            raise ValueError("registration mismatch")
        cls.targets=target.Targets(load_tokenizer(path))
        cls.engine=DecimalEngine()

    def test_renderings(self):
        for text in ("0","-10100","1000","111","-2147483648","2147483647"):
            for policy in target.POLICIES.values():
                ids=self.targets.render(text,policy)
                self.assertEqual(self.targets.tok.decode(list(ids[:-1])),text)
        self.assertNotEqual(self.targets.render("1000",target.DIGITS),
                            self.targets.render("1000",target.BPE))
        with self.assertRaises(ValueError):
            self.targets.render("55","unknown")

    def test_paired_spelling_order(self):
        # The release analysis subtracts two length CDFs. Verify the nesting
        # it depends on, including signs, end-turn and the i32 endpoints.
        from cahokia.compute import MAX_I32, MIN_I32
        from runpy import run_path
        review=run_path(str(PUBLIC.parents[1]/"scripts"/"ii23b-report.py"))
        counts=defaultdict(Counter)
        pending=Counter()
        for value in (MIN_I32, MAX_I32, *range(-999,1000)):
            text=str(value)
            counts["places"][str(len(text.lstrip("-")))]+=1
            counts["sign"]["negative" if value<0 else "other"]+=1
            lengths=[]
            for arm,policy in target.POLICIES.items():
                ids=self.targets.render(text,policy)
                self.assertEqual(ids[-1],target.TURN)
                lengths.append(len(ids)-1)
                counts[arm+"_tokens"][str(lengths[-1])]+=1
                counts["labels"][arm]+=len(ids)
            self.assertLessEqual(*lengths)
            pending.update(range(*lengths))
        gap=review["label_mix"](counts)["unresolved_after_k"]
        self.assertGreater(sum(gap),0)
        self.assertEqual(gap,[pending[k] for k in range(1,12)])

    def test_small_public_pairs(self):
        counts=defaultdict(Counter)
        for i in (0,535,1024):
            raw,at=source.pairs(i,self.targets.tok,{7,64,-196})
            for j,kind in enumerate(source.KINDS):
                pair=raw[2*j:2*j+2]
                stream.inspect_pair(self.targets,self.engine,pair,kind,counts)
                a,b=target.render_pair(self.targets,self.engine,pair,target.BPE)
                self.assertEqual(at[j],a.decision-a.marker)
                target.check_pair(a,b)
        self.assertGreater(counts["labels"]["B"],counts["labels"]["A"])
        self.assertTrue(any(s.split("_")[0]!=s.split("_")[1] for s in counts["offsets"]))

    def test_whole_pair_replacement(self):
        tok=self.targets.tok
        pair=source.pairs(2,tok,{7})[0][:2]
        key,program=stream.identities(tok,self.engine,pair[0])
        def replenish():
            return stream.replace_pair(tok,self.engine,pair,(0,0),"sign",{key},{program},set(),set(),{})
        changed,why,_=replenish()
        self.assertEqual(changed,replenish()[0])
        self.assertEqual(why,{"context","computation"})
        self.assertEqual(stream.shape(changed),stream.shape(pair))
        self.assertTrue(all(a.case.text!=b.case.text for a,b in zip(changed,pair)))
        target.render_pair(self.targets,self.engine,changed,target.DIGITS)
        data=json.loads(canonical({"batches":[[stream.asdict(r) for r in changed]]}))
        self.assertEqual(stream.examples(data,0),changed)
        # A new reservation can exclude one member. The donor must replace both numbers.
        banned={int(pair[0].case.answer)}
        with self.assertRaises(ValueError):
            stream.replace_pair(tok,self.engine,pair,(0,0),"sign",set(),set(),set(),banned,{})
        pool={}
        for i in range(1024,1088):
            donor=source.pairs(i,tok,banned)[0][:2]
            if stream.shape(donor)==stream.shape(pair):
                pool["sign",stream.shape(pair)]=[donor]
                break
        fresh,reasons,_=stream.replace_pair(tok,self.engine,pair,(0,0),"sign",set(),set(),set(),banned,pool)
        self.assertEqual(reasons,{"protected"})
        self.assertEqual([x.case.answer for x in fresh],[x.case.answer for x in donor])
        self.assertEqual([x.neutral for x in fresh],[x.neutral for x in pair])
        target.render_pair(self.targets,self.engine,fresh,target.BPE)
