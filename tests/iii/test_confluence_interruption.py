"""Actually abandon one isolated SQLite heartbeat and recover through compute_session."""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cahokia.campaign import compute_session
from cahokia.iii.accounting import admit_time, budget, entries
from cahokia.iii.artifacts import sign, write_json
from scripts.confluence_analysis import interruption, managed
from scripts.confluence import release
from cahokia.iii.admission import item


@contextmanager
def isolated():
    old = os.environ.get("CAHOKIA_HOME")
    with tempfile.TemporaryDirectory() as home:
        try:
            os.environ["CAHOKIA_HOME"] = home
            yield Path(home)
        finally:
            if old is not None:
                os.environ["CAHOKIA_HOME"] = old
            else:
                os.environ.pop("CAHOKIA_HOME", None)


class Interrupted(unittest.TestCase):
    def test_one_heartbeat_and_predecessor(self):
        with isolated() as home:
            self.assertFalse(entries())
            window = dict(deadline=1234)

            def admit(i, prior, recovery=None):
                plan = sign(
                    dict(
                        job="audit",
                        phase="iii-audit",
                        budget=budget(entries()),
                        prior=prior,
                        recovery=recovery,
                        version=managed.VERSION,
                        window=release.WINDOW,
                        deadline=window["deadline"],
                        seconds=managed.JOBS["audit"].limit,
                    )
                )
                write_json(item(managed.home() / "plans", plan["identity"]), plan)
                write_json(
                    managed.home() / "tickets" / f"{i}.json",
                    sign(dict(ledger=i, decision=plan["identity"])),
                )
                return plan

            plan = admit(1, dict(original={}))
            program = """import os
from cahokia.campaign import compute_session,artifact_home
assert str(artifact_home())==os.environ["CAHOKIA_HOME"] or str(artifact_home())==os.path.realpath(os.environ["CAHOKIA_HOME"])
with compute_session("iii-audit"):
    os._exit(73)
"""
            result = subprocess.run([sys.executable, "-c", program], check=False)
            self.assertEqual(result.returncode, 73)
            pending = entries()
            self.assertEqual(len(pending), 1)
            raw = pending[-1]
            self.assertIsNone(raw["finish_utc"])
            with self.assertRaises(PermissionError):
                managed.followups(pending, window, 0, {})
            _, chain, done = managed.followups(pending, window, 0, {}, recover=True)
            self.assertEqual(done, {})
            proof = interruption.witness(home, raw, plan)
            self.assertEqual(chain["1"], proof["identity"])
            next_plan = admit(2, chain, proof)
            self.assertEqual(proof["charge"], 15)
            before = admit_time("audit", 60, recover=True)
            self.assertEqual(before["other_seconds"], 15)
            with self.assertRaises(RuntimeError):
                admit_time("audit", 60)
            with compute_session("iii-audit"):
                closed = entries()
                self.assertEqual(closed[0]["outcome"], "interrupted")
                self.assertEqual(closed[0]["seconds"], 15)
                self.assertEqual(
                    budget(interruption.before(closed, closed[1], proof)), before
                )
            rows = entries()
            result = sign(
                dict(ledger=2, decision=next_plan["identity"], job="audit", data={})
            )
            write_json(item(managed.home() / "evidence", result["identity"]), result)
            write_json(
                managed.home() / "receipts" / "2.json",
                sign(
                    dict(
                        ledger=2,
                        decision=next_plan["identity"],
                        result=result["identity"],
                        seconds=rows[-1]["seconds"],
                        finished=rows[-1]["finish_utc"],
                    )
                ),
            )
            _, ancestry, done = managed.followups(rows, window, 0, {})
            self.assertEqual(done, {"audit": 2})
            self.assertEqual(ancestry, dict(chain, **{"2": result["identity"]}))
            with self.assertRaises(PermissionError):
                managed.followups(rows, window, 0, {}, recover=True)
            self.assertEqual(interruption.before(rows, rows[1], proof), pending)
            self.assertEqual(budget(rows)["ledger_seconds"], 15 + rows[1]["seconds"])
            for field, value in (
                ("seconds", 30),
                ("finish_utc", None),
                ("outcome", "completed"),
                ("id", 2),
            ):
                wrong = [{**rows[0], field: value}, rows[1]]
                with self.assertRaises(ValueError):
                    interruption.before(wrong, rows[1], proof)
            with self.assertRaises(ValueError):
                interruption.before(rows, rows[1], None)
            with self.assertRaises(ValueError):
                interruption.witness(home, rows[0], plan)
            record = sign(dict(ledger=1, decision=plan["identity"]))
            write_json(home / "progress" / "1.json", record)
            later = interruption.witness(home, raw, plan)
            self.assertNotEqual(proof, later)
            self.assertEqual(later["evidence"], dict(progress=record["identity"]))
            write_json(
                home / "restored" / "1.json",
                sign(dict(ledger=2, decision=plan["identity"])),
            )
            with self.assertRaises(ValueError):
                interruption.witness(home, raw, plan)


if __name__ == "__main__":
    unittest.main()
