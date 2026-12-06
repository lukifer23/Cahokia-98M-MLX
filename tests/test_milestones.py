import json
import tempfile
import unittest
from pathlib import Path

from cahokia.data.fineweb import sha256_file
from cahokia.training.checkpoint import FILES, prune, verify_generation
from cahokia.training.milestones import pin_checkpoint


class MilestoneRetentionTest(unittest.TestCase):
    def test_pin_survives_rolling_prune(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "rolling"
            root.mkdir()
            original = []
            for update in range(1, 4):
                generation = root / f"u{update:012d}-{'0' * 32}"
                generation.mkdir()
                for name in FILES[:2]:
                    (generation / name).write_text(str(update))
                (generation / "state.json").write_text(json.dumps({"update": update, "targets_seen": update * 16}))
                (generation / "complete.json").write_text(json.dumps({
                    "format": 1, "files": {name: sha256_file(generation / name) for name in FILES},
                }))
                original.append(generation)
            destination = Path(directory) / "milestones"
            pin = pin_checkpoint(root, destination, "first", update=1)
            payload = destination / "first" / FILES[0]
            self.assertEqual(payload.stat().st_ino, (original[0] / FILES[0]).stat().st_ino)
            prune(root, 2, published=original[-1])
            self.assertFalse(original[0].exists())
            self.assertTrue(original[1].is_dir() and original[2].is_dir())
            self.assertEqual(verify_generation(Path(pin["path"]))["update"], 1)
