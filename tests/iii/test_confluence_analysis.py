"""Denominators and group weighting for the supplementary reports."""

from unittest import TestCase

from scripts.confluence_analysis import standard


class Standard(TestCase):
    def test_repeated_measurement_is_one_cluster(self):
        groups = {"A": [(4, 4), (-1, 4)], "B": [(0, 0), (-1, 1)]}
        stats = standard.clustered(groups, "rate")
        self.assertEqual(stats["n"], 3)
        self.assertEqual(stats["presentations"], 9)
        self.assertEqual(stats["delta"], 2 / 9)
        self.assertEqual((stats["gains"], stats["losses"]), (1, 2))
        self.assertEqual(stats, standard.clustered(groups, "rate"))
        self.assertLess(stats["interval"][0], 0)
        self.assertGreater(stats["interval"][1], 0)
        for bad in ([], [(2, 1)], [(0, 0)]):
            with self.assertRaises(ValueError):
                standard.clustered({"A": bad}, "bad")

    def test_pair_intersection(self):
        rows = []
        for i in range(2):
            rows.extend(
                [
                    dict(
                        condition="autonomous",
                        member=f"get{i}",
                        required=False,
                        called=False,
                        clean=i == 0,
                    ),
                    dict(
                        condition="autonomous",
                        member=f"use{i}",
                        required=True,
                        called=True,
                        robust=i == 1,
                        joint=True,
                    ),
                ]
            )
        self.assertEqual(
            standard.action_pairs(dict(rows=rows)),
            dict(n=2, split=2, joint=1, clean=1, complete=0, both=0),
        )
        rows[1]["robust"] = True
        self.assertEqual(standard.action_pairs(dict(rows=rows))["complete"], 1)

    def test_unterminated_and_malformed_denominators(self):
        from cahokia.iii.scoring import decimal_score

        rows = [
            dict(numeric=decimal_score("-521", value), exact=False, stopped=stop)
            for value, stop in (("-521", False), ("-52", True), ("05", True))
        ]
        a = standard.numbers(rows)
        self.assertEqual(a["all"], a["3/negative"])
        self.assertEqual(a["all"]["sign"], 2)
        self.assertEqual(a["3"]["magnitude"], 1)
        self.assertEqual(a["all"]["malformed"], 1)
        self.assertEqual(a["all"]["digits"], 9)
        self.assertEqual(a["all"]["exact"], 0)


class Material(TestCase):
    def test_carry_chain_and_signed_borrow(self):
        from scripts.confluence_analysis.material import features

        for op, a, b in [(2, -999, -1), (3, 99, -1), (2, 501, 500)]:
            self.assertEqual(features(op, a, b), ("grow", "carry"))
        for op, a, b in [(2, -1000, 1), (3, 1, 1000), (2, 1, -1000)]:
            self.assertEqual(features(op, a, b), ("shrink", "borrow"))
        self.assertEqual(features(3, -2, -2), ("same", "none"))

    def test_association(self):
        from scripts.confluence_analysis.material import association

        a = association({"A": {"neg": 3}, "B": {"pos": 3}})
        self.assertEqual(a, dict(n=6, bits=1.0, majority=3, conditional=6))
        b = association({"A": {"pos": 2, "neg": 2}, "B": {"pos": 3, "neg": 3}})
        self.assertEqual(b["bits"], 0)
        self.assertEqual(b["majority"], b["conditional"])

    def test_resolution(self):
        from cahokia.compute.decimal import DecimalEngine
        from scripts.confluence import practice, spec
        from scripts.confluence_analysis.material import Distribution
        from tests.iii.support import tokenizer

        cfg, tok, engine = spec.config(), tokenizer(), DecimalEngine()
        material = Distribution()
        for index in (2096, 2097, 2100, 2112):
            batch = practice.examples(cfg, tok, engine, index, set())
            row = dict(
                work=batch.identity,
                exposure=dict(batch.exposure()),
                stream="event",
                depth=batch.depth,
            )
            material.add(tok, engine, batch, expected=row)
            with self.assertRaises(ValueError):
                material.add(tok, engine, batch, expected=dict(row, depth=9))
        report = material.report()
        self.assertEqual(report["counts"]["rows"], 64)
        self.assertEqual(
            report["tables"]["operation_sign/visible"],
            {"2": {"zero": 1, "pos": 3}, "3": {"zero": 1, "neg": 3}},
        )


class Training(TestCase):
    def test_throughput_block(self):
        from scripts.confluence_analysis.training import block

        rows = [
            dict(
                update=i + 1,
                stream="text" if i % 12 else "event",
                depth=1 + i // 12 % 3,
                synchronized_seconds=2 if i < 2 else 1,
                cold=i < 2,
                clip_multiplier=1,
                gradient_groups=dict(writer=2.0),
                exposure=dict(natural=4096 if i % 12 else 0),
            )
            for i in range(384)
        ]
        result = block(rows, 4000)
        self.assertEqual(result["rate"], 352 * 4096 / 386)
        self.assertEqual(result["estimated_excess"], 2)
        self.assertEqual(result["estimated_warm_rate"], 352 * 4096 / 384)
        self.assertTrue(result["diagnostic"])
        self.assertFalse(result["slow"])
        self.assertEqual(result["event_nonzero"]["writer"], 32)
        for field, value in (
            ("update", 2),
            ("depth", 4),
            ("synchronized_seconds", float("nan")),
            ("exposure", {"natural": 1}),
        ):
            with self.assertRaises(ValueError):
                block([dict(rows[0], **{field: value}), *rows[1:]], 4000)
        with self.assertRaises(ValueError):
            block(rows[:-1], 4000)

    def test_public_block(self):
        from pathlib import Path
        import json
        from scripts.confluence_analysis.training import verify_resume

        report = json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "docs/figures/iii-confluence-resume.json"
            ).read_text()
        )
        verify_resume(report)
        for key in ("rate", "estimated_excess", "synchronized_seconds", "relative"):
            with self.assertRaises(ValueError):
                verify_resume(
                    dict(
                        report,
                        block=dict(report["block"], **{key: report["block"][key] + 1}),
                    )
                )

    def test_norm_accounting(self):
        from scripts.confluence_analysis.training import gradients

        rows = [
            dict(
                stream=k,
                gradient_groups={"a": 3.0, "b": 4.0},
                gradient_norm=5.0,
                clip_multiplier=0.2,
                losses={"example": dict(count=3)},
            )
            for k in ("event", "text")
            for _ in range(2)
        ]
        summary = gradients(rows)
        self.assertEqual(summary["event"]["post"]["median"], 1.0)
        self.assertAlmostEqual(
            summary["text"]["components"]["a"]["mean_squared_share"], 0.36
        )
        rows[0]["gradient_norm"] += 1
        with self.assertRaises(ValueError):
            gradients(rows)
