import tempfile
import unittest
from pathlib import Path

from cahokia.cli import GIB, storage_plan


class StoragePlanTest(unittest.TestCase):
    def test_counts_existing_files_and_rejects_over_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "artifacts"
            home.mkdir()
            (home / "data.bin").write_bytes(b"x" * 65536)
            result = storage_plan(home, root / "repo", GIB, 1, GIB)
            self.assertGreater(result["project_allocated_bytes"], 0)
            self.assertFalse(result["fits"])

    def test_rejects_storage_in_checkout(self):
        with self.assertRaises(ValueError):
            storage_plan(Path("/tmp/repo/run"), Path("/tmp/repo"), GIB, 1, 0)
