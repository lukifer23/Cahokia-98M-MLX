"""Challenge byte alignment, repeated targets and realistic block boundaries."""

from io import BytesIO
from hashlib import sha256
from random import Random
import unittest

from cahokia.iii.corpus import as_bytes
from scripts.confluence_analysis import overlap as o


class Overlap(unittest.TestCase):
    def test_scan(self):
        state = Random(97)
        ids = [state.randrange(10, 16000) for _ in range(161)]
        ids += ids[15:113] + [0] + ids[24:75] + [0] + ids[15:113]
        ids += [113] * 53
        starts = list(range(32, 70)) + [104, 187, 264, len(ids) - 16, 47]
        targets = [(ids[i - 32 : i], ids[i : i + 16]) for i in starts]
        pairs = [(as_bytes(a), as_bytes(b)) for a, b in targets]
        ends = [60, 310, len(ids) - 1]
        raw = as_bytes(ids)
        digest = sha256(raw).hexdigest()
        expected = []
        for a, b in targets:
            v = dict(target=[0] * 3, context=[0] * 3)
            for i in range(len(ids) - 15):
                if ids[i : i + 16] == b:
                    j = next(j for j, n in enumerate(ends) if n >= i + 15)
                    v["target"][j] += 1
                    if i >= 32 and ids[i - 32 : i] == a:
                        v["context"][j] += 1
            expected.append(v)
        for chunk in (4, 16, 17, 33, 76, 256, 2048):
            rows = o.occurrences(
                BytesIO(raw), pairs, ends, digest, lambda: None, chunk=chunk
            )
            self.assertEqual(rows, expected)
        for bad in (raw[:-1], raw[:-2], raw[1:] + raw[:1]):
            with self.assertRaises(ValueError):
                o.occurrences(BytesIO(bad), pairs, ends, digest, lambda: None)

    def test_buckets(self):
        from scripts.confluence_analysis.completion import grade

        meta = dict(domain="python", document="a", group="b")
        scores = grade(list(range(20, 36)), list(range(20, 36)))
        rows = [dict(meta, cuts=[dict(position=i, score=scores) for i in (45, 78)])]
        hits = [
            dict(meta, position=45, target=[1, 0, 2], context=[0, 0, 1]),
            dict(meta, position=78, target=[0, 1, 1], context=[0, 0, 0]),
        ]
        stats = o.stratified(hits, rows)
        for key in (
            "target/parent",
            "target/matched",
            "context/later",
            "context/absent",
        ):
            self.assertEqual(stats["python/" + key]["full"], 1)
        with self.assertRaises(ValueError):
            o.stratified(hits[::-1], rows)
        hits[0]["context"][1] = 1
        with self.assertRaises(ValueError):
            o.stratified(hits, rows)
