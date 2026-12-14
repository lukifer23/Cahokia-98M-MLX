import re
import tempfile
from pathlib import Path
import time
import unittest

from cahokia.iii.acquire import acquire, download, locations, resolve
from cahokia.iii.artifacts import sha, sign
from cahokia.iii.limits import Limits


class Acquisitions(unittest.TestCase):
    def test_pins(self):
        names = []
        for name, repo, revision, path in locations():
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
            self.assertTrue(re.fullmatch(r"[a-z0-9]+", name))
            self.assertNotIn("..", path + repo)
            self.assertFalse(path.startswith("/"))
            names.append(name)
        self.assertEqual(len(names), len(set(names)))
        for sequence in [[], ["wiki0", "wiki0"], ["../private"]]:
            with self.assertRaises(ValueError):
                resolve(sequence)

    def test_retained_input_and_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "retained"
            path.write_bytes(b"abc")
            spec = dict(local=path.name, sha256=sha(path))
            limits = Limits(time.monotonic() + 30)
            self.assertEqual(download(folder, spec, limits), 0)
            path.write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "incompatible"):
                download(folder, spec, limits)
            plan = sign(dict(seconds=10))
            with self.assertRaises(PermissionError):
                acquire(plan, "0" * 64)
            with self.assertRaises(ValueError):
                acquire(dict(plan, seconds=11), plan["identity"])
