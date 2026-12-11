import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cahokia.runtime.supervisor import admit_os_stop, launch


class ShutdownAdmissionTest(unittest.TestCase):
    def test_legacy_admission_is_attempt_specific_and_preserves_operator_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = {"state": "stopped", "attempt": "a"}
            (root / "status.json").write_text(json.dumps(status))
            (root / "config.json").write_text("{}")
            (root / "run.lock").touch()
            request = root / "request.json"
            with patch("cahokia.runtime.supervisor.run_path", return_value=root):
                with self.assertRaisesRegex(RuntimeError, "terminal stop"):
                    launch("broad-first")
                with self.assertRaisesRegex(ValueError, "exact stopped attempt"):
                    admit_os_stop("broad-first", "b", "shutdown log")
                request.write_text(json.dumps({"attempt": "a", "action": "stop"}))
                with self.assertRaisesRegex(ValueError, "operator request"):
                    admit_os_stop("broad-first", "a", "shutdown log")
                request.write_text(json.dumps({"attempt": "old", "action": "pause"}))
                receipt = admit_os_stop("broad-first", "a", "shutdown log")
                self.assertEqual(receipt["status"], status)
                request.write_text(json.dumps({"attempt": "a", "action": "stop"}))
                with self.assertRaisesRegex(ValueError, "operator request"):
                    launch("broad-first")
                self.assertEqual(json.loads((root / "status.json").read_text()), status)
