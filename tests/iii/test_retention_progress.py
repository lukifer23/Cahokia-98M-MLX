"""Journal arithmetic and opening evidence on the checked published prefix."""

from copy import deepcopy
from unittest import TestCase

from cahokia.iii.artifacts import read_json, sign
from scripts.retention import progress, report, trajectory


class PublishedPrefix(TestCase):
    def setUp(self):
        self.record = read_json(report.FIGURES / (progress.NAME + ".json"))

    def test_published_prefix(self):
        data = progress.verify(self.record)
        self.assertGreaterEqual(data["update"], 28311)
        proof = data["proof"]
        self.assertEqual(proof["projections"], 5)
        self.assertEqual(proof["fixed_gradient_digests"], 4)
        self.assertEqual([v["changed"] for v in proof["embedding"]], [6, 7, 5])
        self.assertEqual(data["publications"][1]["update"], 28311)
        self.assertEqual(
            data["publications"][1]["state"],
            "6dbb379b303174b5a0880eeadb5579a31379616f85ada156026abfbfcb22c7a5",
        )
        self.assertEqual([a["ledger"] for a in data["attempts"] if "failure" in a][:2], [432, 433])
        self.assertEqual(data["attempts"][2]["closed"], 28311)
        if data["complete"]:
            self.assertEqual(data["update"], 40783)
            self.assertEqual(len(data["intermediate"]), 3)
            self.assertEqual(data["counts"]["natural"], 46215168)
            self.assertEqual(data["counts"]["length/6"], 806)

    def test_trajectory_uses_the_matched_block_boundaries(self):
        data = progress.verify(self.record)
        self.assertEqual(
            trajectory.markdown(data),
            (report.FIGURES.parent / "iii" / "RETENTION_TRAINING.md").read_text(),
        )
        self.assertEqual(
            trajectory.blocks(data), (report.FIGURES / "iii-retention-blocks.svg").read_text()
        )
        self.assertEqual(
            trajectory.checks(data), (report.FIGURES / "iii-retention-checks.svg").read_text()
        )
        self.assertEqual(
            data["intermediate"][2]["groups"]["candidate"]["records"]["sum"][
                "structurally_equivalent"
            ],
            4,
        )
        changed = deepcopy(data)
        changed["blocks"][0]["start"] += 1
        with self.assertRaisesRegex(ValueError, "different progress intervals"):
            trajectory.blocks(changed)

    def test_first_eligible_batch_requires_all_intervening_events(self):
        projection = trajectory.band_projection()
        self.assertEqual(
            projection,
            dict(
                natural=32027,
                events=3559,
                more=131182592,
                targets=283398144,
                steps=35586,
                update=76369,
            ),
        )
        self.assertLess(100 * (projection["targets"] - 4096), 30 * 944656384)
        self.assertGreaterEqual(100 * projection["targets"], 30 * 944656384)

    def test_signed_but_inconsistent_aggregate(self):
        for path in (
            ("proof", "failed_projection", "model"),
            ("proof", "matching_natural"),
            ("proof", "projection", "tensors", "optimizer"),
            ("proof", "first_changed"),
            ("proof", "control"),
            ("publications", 1, "parent"),
            ("checkpoint",),
            ("chain",),
            ("counts", "natural"),
            ("counts", "depth/2/action"),
            ("synchronized_rate",),
            ("streams", "text", "n"),
            ("streams", "event", "labels", "fields"),
            ("timed", 0, "groups", "candidate", "verified", "total"),
            ("intermediate", 0, "long_widths", "candidate", "5", "verified"),
            ("intermediate", 0, "long_widths", "candidate", "6", "negative"),
            ("intermediate", 1, "groups", "candidate", "records", "sum", "joint"),
            ("intermediate", 1, "groups", "candidate", "records", "difference", "called"),
            ("intermediate", 0, "groups", "candidate", "clock", "integrated_missing_calls"),
            ("intermediate", 0, "groups", "candidate", "clock", "transition"),
            ("timed", 0, "groups", "candidate", "counts", "supported"),
            ("timed", 0, "groups", "candidate", "families", "time", "clean"),
        ):
            with self.subTest(path=path):
                record = deepcopy(self.record)
                record.pop("identity")
                container = record
                for part in path[:-1]:
                    container = container[part]
                key = path[-1]
                container[key] = (
                    "0" * 64 if isinstance(container.get(key), str) else container.get(key, 0) + 1
                )
                with self.assertRaises(ValueError):
                    progress.verify(sign(record))
