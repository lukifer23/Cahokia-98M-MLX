import unittest
from collections import Counter

from cahokia.eval.ii23_audit import candidate_depth, dependence


class DepthTest(unittest.TestCase):
    def test_crossed_depth(self):
        depths = [candidate_depth(i) for i in range(256)]
        self.assertEqual(depths[::-1],[candidate_depth(i) for i in reversed(range(256))])
        self.assertGreater(len(set(tuple(depths[i:i+32]) for i in range(0,256,32))), 1)
        for block in range(0,256,32):
            for residue in range(8):
                self.assertEqual(sorted(depths[block+residue:block+32:8]),[1,2,2,3])
        for block in range(0,256,64):
            for residue in range(16):
                self.assertEqual(sorted(depths[block+residue:block+64:16]),[1,2,2,3])
        for bad in (-1,True,1.5):
            with self.assertRaises(ValueError):
                candidate_depth(bad)

    def test_association(self):
        scheduled = {d:Counter(candidate_depth(i)%2 for i in range(160) if i%4==d) for d in range(4)}
        self.assertEqual(dependence(scheduled)["v"],0.)
        self.assertEqual(dependence({1:Counter(a=40),2:Counter(b=80),3:Counter(c=40)})["v"],1.)


class PairedTest(unittest.TestCase):
    def test_decision(self):
        from cahokia.eval.ii23_pairs import decision
        self.assertEqual(decision([30,5],[30,40,5]),1)
        self.assertEqual(decision([30,5],[40,5]),0)
        for other in ([30,5],[30],[]):
            with self.assertRaises(ValueError):
                decision([30,5],other)

    def test_verified_pairs(self):
        from cahokia.campaign import artifact_home
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.data.tokenizer import encode_text, load_tokenizer
        from cahokia.eval.ii23_pairs import KINDS, MAX_BATCHES, decision, pairs, serial
        path = artifact_home()/"data/broad-v1/tokenizer.json"
        if not path.is_file():
            self.skipTest("requires the registered tokenizer")
        tok = load_tokenizer(path)
        engine = DecimalEngine()
        for i in (0,1,535,MAX_BATCHES-1):
            rows,offsets = pairs(i,tok,{7,64,-196})
            self.assertEqual((rows,offsets),pairs(i,tok,{7,64,-196}))
            for j,(a,b) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
                self.assertEqual((a.neutral,a.case.clock),(b.neutral,b.case.clock))
                x,y = (serial.verified(engine,r.case) for r in (a,b))
                self.assertEqual(x.features()[32:],y.features()[32:])
                self.assertFalse({7,64,-196}.intersection((x.value,y.value)))
                u,v = (encode_text(tok,r.case.answer)+[5] for r in (a,b))
                k = decision(u,v)
                self.assertEqual(k,offsets[j])
                self.assertEqual(KINDS[j]=="stop",5 in (u[k],v[k]))
                if KINDS[j]=="sign":
                    self.assertEqual(x.value,-y.value)
        with self.assertRaises(ValueError):
            pairs(MAX_BATCHES,tok,set())
