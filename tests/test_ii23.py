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
