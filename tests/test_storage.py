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

    def test_prefix_staging_includes_prior_training_and_validation_documents(self):
        from cahokia.data.extend import prefix_staging_bytes
        from cahokia.data.mixture import INDEX

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "broad-v1"
            base.mkdir()
            (base / "train.index").write_bytes(bytes(INDEX.size * 11))
            (base / "validation.index").write_bytes(bytes(INDEX.size * 3))
            self.assertEqual(prefix_staging_bytes(base), 14 * 2048)
            extension = base.with_name("broad-v1-000001")
            extension.mkdir()
            index = extension / "train.index"
            index.write_bytes(bytes(INDEX.size * 5))
            self.assertEqual(prefix_staging_bytes(base), 19 * 2048)
            index.write_bytes(b"x")
            with self.assertRaises(ValueError):
                prefix_staging_bytes(base)
