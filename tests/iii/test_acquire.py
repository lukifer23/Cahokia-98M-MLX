import re
import time
import unittest

from cahokia.iii.acquire import acquire, download, locations, resolve
from cahokia.iii.artifacts import sha, sign
from cahokia.iii.limits import Limits
from tests.iii.support import public_home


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

    def test_fixture_storage(self):
        from cahokia.campaign import artifact_home
        from cahokia.iii.artifacts import PROJECT_BYTES, RESERVE, space

        original = artifact_home()
        with self.assertRaisesRegex(RuntimeError, "insufficient storage"):
            with public_home() as home:
                self.assertEqual(artifact_home(), home)
                self.assertNotEqual(home, original)
                payload = home / "retained"
                payload.write_bytes(b"test" * 4096)
                usage = space()
                self.assertEqual(usage["project_allocated_bytes"], payload.stat().st_blocks * 512)
                self.assertEqual(usage["project_cap_bytes"], PROJECT_BYTES)
                self.assertEqual(usage["additional_peak_bytes"], RESERVE)
                space(PROJECT_BYTES)
        self.assertEqual(artifact_home(), original)
        self.assertFalse(home.exists())

    def test_retained_input_and_decision(self):
        with public_home() as folder:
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
