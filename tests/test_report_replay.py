import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cahokia.runtime.report import summarize
from cahokia.runtime.research_export import milestone_rows


class ReplayReportTest(unittest.TestCase):
    def test_replayed_crossing_uses_surviving_segment_and_its_first_save(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            base = home / "data" / "broad-v1"
            base.mkdir(parents=True)
            manifest = b'{"splits": {"train": {"tokens": 33}}}'
            (base / "manifest.json").write_bytes(manifest)
            run = home / "run"
            run.mkdir()
            (run / "config.json").write_text('{"phase":"broad-pretraining"}')
            segments = []
            generations = []
            for i, end in enumerate((3, 2)):
                stem = f"2026010{i + 1}T000000000000Z-99-hybrid"
                segments.append(stem)
                header = {"phase": "broad-pretraining", "start_update": 0, "end_update": 8,
                          "context": 4, "accumulation": 1, "dataset_prefix_sha256": [hashlib.sha256(manifest).hexdigest()]}
                rows = [header]
                for update in range(1, end + 1):
                    rows.append({"update": update, "cursor": 4 * (update - 1), "depth": 2,
                                 "update_seconds": 1., "useful_targets": 4})
                generation = f"u{end:012d}-{'a' * 32}"
                generations.append(generation)
                rows.append({"checkpoint": str(home / generation)})
                (run / f"{stem}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with patch("cahokia.runtime.report.status", return_value={"state": "running", "worker_lock_held": True}), \
                 patch("cahokia.runtime.report.artifact_home", return_value=home), \
                 patch("cahokia.runtime.report.run_path", return_value=run):
                result = summarize("broad-first")
            self.assertEqual(result["observed_attempted_targets"], 20)
            self.assertEqual(result["observed_replayed_targets"], 8)
            self.assertEqual(result["applied_targets"], 8)
            self.assertEqual(result["replayed_or_discarded_targets"], 12)
            crossing, = result["registered_tranche_exposure"]
            self.assertEqual(crossing["first_applied_update"], 1)
            self.assertEqual(crossing["first_durable_update"], 2)
            self.assertEqual(crossing["first_covering_segment"], segments[1])
            self.assertEqual(crossing["first_covering_generation"], generations[1])

    def test_digestless_event_cannot_inherit_same_update_from_another_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            save = Path(directory)
            (save / "state.json").write_text('{"phase":"broad-pretraining","targets_seen":8}')
            retained = {2: {"digest-b": save}}
            row = {"update": 2, "evaluation_segment": "a", "applied_segment": "a",
                   "evaluation": "periodic", "evaluation_event_id": "a:7", "documents": 72}
            headers = {"a": {}, "b": {}}
            for writes in ([{"segment": "b"}], [{"segment": "a"}, {"segment": "b"}]):
                result, = milestone_rows("broad-pretraining", [row], retained, {2: writes}, headers, {})
                self.assertIsNone(result[0]["checkpoint_sha256"])
            row["restart_checkpoint_sha256"] = "digest-a"
            result, = milestone_rows("broad-pretraining", [row], retained, {}, headers, {})
            self.assertEqual(result[0]["checkpoint_sha256"], "digest-a")
            self.assertIsNone(result[0]["phase_applied_targets"])
