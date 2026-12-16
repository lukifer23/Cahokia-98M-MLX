"""No public test can stand in for a training or diagnostic job."""

import tempfile
from pathlib import Path
import unittest

from cahokia.iii.artifacts import sign, write_json
from scripts.confluence_analysis import custody, managed


class Custody(unittest.TestCase):
    def test_reject_uncertified_charge(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            row = dict(
                id=414,
                phase="model-correctness",
                finish_utc="closed",
                seconds=1.0,
                outcome="completed",
            )
            write_json(folder / "checks/414.json", sign(dict(entry=row)))
            with self.assertRaises(ValueError):
                custody.public_test(folder, [row], row, {})
            with self.assertRaises(ValueError):
                custody.public_test(folder, [row], dict(row, id=415), {})
            with self.assertRaises(ValueError):
                managed.followups([dict(row, id=415)], {}, 413, {})

    def test_ambiguous_test(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            write_json(folder / "tickets/414.json", sign(dict(ledger=414)))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                custody.public_test(folder, [], dict(id=414), {})
