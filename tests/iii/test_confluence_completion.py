"""No private text or model is needed to test the continuation statistic."""

from copy import deepcopy
import os
import unittest
from scripts.confluence_analysis import completion as c


class Natural(unittest.TestCase):
    def test_position(self):
        self.assertEqual(c.positions(48), [])
        self.assertEqual(c.positions(49), [33])
        self.assertEqual(c.positions(97), [33, 49, 65, 81])
        for size in range(2, 1200):
            start = 33
            cuts = c.positions(size)
            self.assertEqual(len(cuts), max(0, min(4, (size - 33) // 16)))
            for t in cuts:
                self.assertGreaterEqual(t, start)
                self.assertLessEqual(t + 16, size)
                start = t + 16
        with self.assertRaises(ValueError):
            c.positions(1)

    def test_first_difference(self):
        target = list(range(10, 26))
        for first in range(17):
            x = list(target)
            if first < 16:
                x[first] = 6
            a = c.grade(x, target)
            c.check_counts(a)
            self.assertEqual(
                a,
                dict(
                    n=1,
                    first=int(first >= 1),
                    four=int(first >= 4),
                    full=int(first == 16),
                    prefix=first,
                    controls=int(first != 16),
                ),
            )
        with self.assertRaises(ValueError):
            c.grade(target[:-1], target)
        with self.assertRaises(ValueError):
            c.check_counts(dict(a, prefix=15))
        with self.assertRaises(ValueError):
            c.check_counts(dict(a, controls=1))

    def test_denominators(self):
        keys = ["python", *map(str, range(6))]
        x = dict(
            version=c.VERSION,
            counts={k: 24 for k in keys},
            groups={k: 24 for k in keys},
            total=168,
            eligible=168,
            documents=168,
        )
        target = list(range(10, 26))
        rows = [
            dict(
                domain=k,
                group=(k, i),
                document=i,
                score=c.grade(target, target),
                cuts=[dict(position=61, score=c.grade(target, target))],
            )
            for k in keys
            for i in range(24)
        ]
        summary = c.summarize(rows, x)
        self.assertEqual(summary["pooled"]["mean_prefix"], 16)
        a = deepcopy(rows)
        a[0]["score"] = c.grade([10] * 16, target)
        with self.assertRaises(ValueError):
            c.summarize(a, x)
        a[0]["cuts"][0]["score"] = a[0]["score"]
        changes = c.paired(rows, a)
        self.assertEqual(changes["python"]["prefix"]["losses"], 1)
        self.assertEqual(changes["python"]["prefix"]["n"], 24)
        self.assertAlmostEqual(changes["pooled"]["four"]["delta"], -1 / 168)
        a[0]["cuts"][0]["position"] += 1
        with self.assertRaises(ValueError):
            c.paired(rows, a)
        a[0]["cuts"][0]["position"] -= 1
        a[0]["group"] = rows[1]["group"]
        with self.assertRaises(ValueError):
            c.paired(rows, a)
        with self.assertRaises(ValueError):
            c.summarize(a, x)
        summary["pooled"]["counts"]["first"] -= 1
        with self.assertRaises(ValueError):
            c.verify(summary, x)


class Transfer(unittest.TestCase):
    def test_panel(self):
        from collections import Counter
        from scripts.confluence_analysis import transfer
        from cahokia.iii.config import Config, fingerprint
        from cahokia.iii.protocol import Review, metadata, panel
        from cahokia.compute.decimal import DecimalEngine
        from tests.iii.support import tokenizer

        cfg, t, e = Config.load(), tokenizer(), DecimalEngine()
        review = transfer.TRANSFER
        self.assertFalse(review.eligible)
        self.assertFalse(review.rehearsal)
        cases = panel(cfg, t, e, review)
        self.assertEqual(len(cases), 768)
        self.assertEqual(len({g.identity for g in cases}), 768)
        counts = Counter(
            k if k != "autonomous" else "required" if r.events[j].required else "direct"
            for r in cases
            for j, k, i in r.requests
        )
        self.assertEqual(
            counts,
            dict(
                verified=1472,
                required=1408,
                marker=1408,
                direct=1216,
                swapped=64,
                opposite=64,
                missing=64,
            ),
        )
        s = dict(
            protocol=review.identity,
            tier=review.tier,
            gate_protocol=review.eligible,
            rehearsal=None,
            familiar_prefix=None,
            roots=len(cases),
            presentations=sum(counts.values()),
            labels=209164,
            panel=fingerprint([metadata(r) for r in cases]),
            groups={str(j): 24 for j in range(7)},
        )
        transfer.check_scope(s, "a" * 64)
        for k, v in (
            ("protocol", Review().identity),
            ("gate_protocol", True),
            ("presentations", 5689),
            ("labels", 209165),
            ("roots", 767),
            ("panel", "a" * 64),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                transfer.check_scope(dict(s, **{k: v}), "a" * 64)

    def test_job_order(self):
        from scripts.confluence_analysis import managed, transfer

        done = {}
        self.assertEqual(len(managed.STUDIES), 5)
        for name in managed.STUDIES:
            with self.assertRaises(PermissionError):
                managed.require_job(name, done)
        done["verify-repair"] = 1
        for i, name in enumerate(
            (transfer.DIAG, *("transfer-" + s for s in transfer.ARMS)), 2
        ):
            job = managed.require_job(name, done)
            self.assertEqual(job.phase, "iii-confluence-analysis")
            self.assertIn(transfer.target(name), transfer.ARMS)
            self.assertLessEqual(job.limit, 1500)
            done[name] = i
            with self.assertRaises(PermissionError):
                managed.require_job(name, done)
        for name in ("transfer-protected", "review-repair", "transfer-unknown"):
            with self.assertRaises(ValueError):
                transfer.target(name)


@unittest.skipUnless(
    os.environ.get("CAHOKIA_III_MLX_CPU") == "1", "explicit cached CPU check"
)
class Native(unittest.TestCase):
    def test_greedy(self):
        from cahokia.iii.checks import cpu_check
        from cahokia.iii.config import Config, DOC

        with cpu_check():
            import mlx.core as mx
            from cahokia.iii.model import CahokiaIII

            model = CahokiaIII(Config.load())
            model.eval()
            prefix = [DOC, *range(120, 152)]
            full = model.forward(mx.array([prefix]), 2, dtype=mx.bfloat16)
            t = mx.argmax(model.logits(full.hidden[0, -1])).item()
            ticks = []
            prediction = c.generate(model, prefix, lambda: ticks.append(1))
            self.assertEqual(len(ticks), 4)
            self.assertEqual(prediction[0], t)
            self.assertEqual(len(prediction), 16)
            self.assertTrue(all(0 <= t < model.config.model.vocab for t in prediction))


class PairedDepth(unittest.TestCase):
    def test_differences_keep_presentations_together(self):
        from scripts.confluence_analysis.transfer import depth_effects

        roles = {}
        data = {}
        for f in ("ordinary", "away", "deducted"):
            roles[f] = dict(hits=[6] * 32)
            for i in (1, 2, 3):
                hits = [6] * 8
                hits[0] += i - 2
                data[f"{f}/{i}"] = dict(hits=hits, n=96, joint=sum(hits), groups=8)
        out = depth_effects(data, roles)
        self.assertEqual(len(out), 6)
        self.assertEqual(out["ordinary/1"]["losses"], 1)
        self.assertEqual(out["away/3"]["gains"], 1)
        self.assertEqual(out["deducted/3"]["n"], 8)
        self.assertAlmostEqual(out["ordinary/3"]["delta"], 1 / 96)
        data["ordinary/2"]["hits"][:2] = [5, 7]
        with self.assertRaises(ValueError):
            depth_effects(data, roles)
