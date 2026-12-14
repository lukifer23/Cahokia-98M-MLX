"""Isolated operator decisions, real filesystem locks and disposable campaign accounting."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from cahokia.campaign import III_BROAD_SECONDS, III_BUDGET_SECONDS
from cahokia.iii.accounting import admit_time, budget, entries, exclusive, locked, require_completed
from cahokia.iii.admission import authorize_shape, read_plan, revalidate, run_path
from cahokia.iii.artifacts import root, read_json
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.manager import Journal, receipts, pause, show
from cahokia.iii.limits import LimitExceeded, Limits


class Bounds(unittest.TestCase):
    def test_limits(self):
        authorize_shape("qualify", 360, 64)
        authorize_shape("qualify", 360, 1, opening=63)
        authorize_shape("review", 60, 0)
        authorize_shape("confirm", 60, 0)
        for args in (
            ("export", -1, 0),
            ("qualify", 600, 1),
            ("qualify", 600, 65),
            ("qualify", 600, True),
            ("review", 600, 1),
            ("confirm", 60, 1),
            ("train", 600, 0),
            ("ii-broad", 600, 1),
            ("export", True, 0),
        ):
            with self.assertRaises(ValueError):
                authorize_shape(*args)
        with self.assertRaises(ValueError):
            authorize_shape("qualify", 15, 2, opening=63)
        with self.assertRaises(LimitExceeded):
            Limits(0).check()
        with self.assertRaises(LimitExceeded):
            Limits(float("inf")).check(11 * 2**30 + 1)

    def test_project_allowance(self):
        from cahokia.campaign import STORAGE_CAP_GIB
        from cahokia.iii.artifacts import PROJECT_BYTES, RESERVE, FLOOR, storage, space

        self.assertEqual(STORAGE_CAP_GIB, 25)
        self.assertEqual(PROJECT_BYTES, 41_843_545_600)
        self.assertEqual((RESERVE, FLOOR), (2 * 2**30, 15 * 2**30))
        result = storage(PROJECT_BYTES)
        self.assertFalse(result["fits"])
        self.assertNotIn("home", result)
        self.assertEqual(result["project_cap_bytes"], PROJECT_BYTES)
        self.assertEqual(result["additional_peak_bytes"], PROJECT_BYTES + RESERVE)
        self.assertEqual(result["free_space_floor_bytes"], FLOOR)
        with self.assertRaises(RuntimeError):
            space(PROJECT_BYTES)

    def test_opening_bounds(self):
        from cahokia.iii.state import overfit

        self.assertTrue(overfit(5.0, 1.0, 4))
        for nll in (1.0001, -1.0, float("nan"), float("inf")):
            self.assertFalse(overfit(6.0, nll, 4))
        self.assertFalse(overfit(4.0, 0.801, 4))
        self.assertFalse(overfit(6.0, 0.1, 3))

    def test_file_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "owner"
            with exclusive(lock):
                self.assertTrue(locked(lock))
                with self.assertRaises(RuntimeError):
                    with exclusive(lock):
                        self.fail("second owner admitted")
            self.assertFalse(locked(lock))

    def test_torn_or_changed_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = Journal(Path(tmp), 2, fingerprint([]), fingerprint("decision"))
            for i in (1, 2):
                journal.append(dict(update=i))
            last = journal.sync()
            journal.close()
            rows = list(receipts(journal.path))
            self.assertEqual(rows[-1]["identity"], last)
            self.assertEqual(rows[-1]["previous"], rows[0]["identity"])
            with journal.path.open("ab") as f:
                f.write(b'{"missing"')
            self.assertEqual(list(receipts(journal.path, incomplete=True)), rows)
            with self.assertRaises(ValueError):
                list(receipts(journal.path))
            journal.path.write_bytes(
                journal.path.read_bytes().replace(b'"update":1', b'"update":0')
            )
            with self.assertRaises(ValueError):
                list(receipts(journal.path, incomplete=True))

    def test_independent_history(self):
        self.private("mixed")

    def test_accounting(self):
        self.private("accounting")

    @unittest.skipUnless(
        os.environ.get("CAHOKIA_III_ADMISSION_CPU") == "1", "requires clean tracked release"
    )
    def test_clean_proposal(self):
        self.private("decision")

    @staticmethod
    def private(mode):
        with tempfile.TemporaryDirectory(prefix="public-admission-") as tmp:
            subprocess.run(
                [sys.executable, "-m", "tests.iii.test_admission", mode],
                env=dict(os.environ, CAHOKIA_HOME=tmp),
                check=True,
                timeout=28,
            )


class Safety(unittest.TestCase):
    """All effects stay within an isolated CPU subprocess and its private temporary directory."""

    def exercise(self, mode):
        from cahokia.campaign import compute_session, artifact_home

        home = artifact_home()
        if not home.name.startswith("public-admission-") or entries():
            raise RuntimeError("empty disposable home required")
        self.assertEqual(show()["state"], "uninitialized")
        with self.assertRaises(RuntimeError):
            pause()
        if mode == "mixed":
            import sqlite3
            from cahokia.campaign import (
                ledger_report,
                III_DATA_SECONDS,
                III_OTHER_SECONDS,
                BUDGET_SECONDS,
            )
            from cahokia.iii.report import projection

            def fill(phase, duration, *, interrupt=False):
                # Only adjust durations inside the empty disposable test home.
                with compute_session(phase):
                    pass
                with sqlite3.connect(home / "campaign.sqlite3") as db:
                    db.execute(
                        "UPDATE compute SET seconds=? WHERE id=(SELECT max(id) FROM compute)",
                        (duration,),
                    )
                    if interrupt:
                        db.execute(
                            "UPDATE compute SET finish_utc=NULL, outcome=NULL WHERE id=(SELECT max(id) FROM compute)"
                        )

            fill("managed-ii-broad", BUDGET_SECONDS - 15, interrupt=True)
            with self.assertRaisesRegex(RuntimeError, "unsettled"):
                admit_time("data", 10, recover=True)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                with compute_session("managed-broad-pretraining"):
                    self.fail("archival allocation reopened")
            self.assertEqual(admit_time("train", III_BROAD_SECONDS)["ledger_seconds"], 0)
            fill("iii-acquire", III_DATA_SECONDS - 50)
            fill("iii-data", 35, interrupt=True)
            with self.assertRaisesRegex(RuntimeError, "stage"):
                admit_time("audit", 1, recover=True)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                with compute_session("iii-data"):
                    self.fail("data cap exceeded")
            self.assertEqual(entries()[-1]["outcome"], "interrupted")
            fill("iii-qualify", 600)
            fill("iii-train", III_BROAD_SECONDS - 610)
            room = admit_time("train", 10)
            self.assertEqual(room["broad_remaining_seconds"], 10)
            self.assertEqual(room["data_remaining_seconds"], 0)
            self.assertEqual(room["other_remaining_seconds"], III_OTHER_SECONDS - III_DATA_SECONDS)
            with self.assertRaises(RuntimeError):
                admit_time("train", 11)
            plan = projection(8192, 4096, 1, entries(), {})
            self.assertEqual(plan["train_seconds"], III_BROAD_SECONDS - 610)
            self.assertEqual(plan["remaining_broad_after_projection"], 10 - plan["train_seconds"])
            fill("iii-train", 10)
            with self.assertRaises(RuntimeError):
                admit_time("qualify", 1)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                with compute_session("iii-train"):
                    self.fail("broad cap exceeded")
            fill("iii-review", III_OTHER_SECONDS - III_DATA_SECONDS)
            report = ledger_report()
            self.assertEqual(report["ledger_seconds"], BUDGET_SECONDS)
            self.assertEqual(report["iii"]["ledger_seconds"], III_BUDGET_SECONDS)
            self.assertEqual(report["iii"]["remaining_seconds"], 0)
            with self.assertRaises(RuntimeError):
                admit_time("review", 1)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                with compute_session("iii-demo"):
                    self.fail("III allocation exceeded")
            return
        if mode == "accounting":
            with compute_session("iii-qualify"):
                self.assertTrue(show()["compute_lock_held"])
                self.assertEqual(
                    budget(entries())["broad_remaining_seconds"], III_BROAD_SECONDS - 15
                )
                with self.assertRaises(RuntimeError):
                    admit_time("qualify", 5)
            row = require_completed(1, "iii-qualify")
            self.assertEqual(
                admit_time("train", 10)["broad_remaining_seconds"],
                III_BROAD_SECONDS - row["seconds"],
            )
            with self.assertRaises(ArithmeticError):
                with compute_session("iii-train"):
                    raise ArithmeticError("public failure accounting test")
            with self.assertRaises(ValueError):
                require_completed(2, "iii-train")
            self.assertEqual(entries()[-1]["outcome"], "failed")
            for kind, s in (("train", III_BROAD_SECONDS + 1), ("review", III_BUDGET_SECONDS + 1)):
                with self.assertRaises(RuntimeError):
                    admit_time(kind, s)
            # Actual abrupt CPU exit, no ledger edits and no worker process.
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import os\nfrom cahokia.campaign import compute_session\nwith compute_session('iii-review'):\n os._exit(0)",
                ],
                check=True,
            )
            with self.assertRaises(RuntimeError):
                admit_time("review", 2)
            before = admit_time("review", 2, recover=True)
            with compute_session("iii-review"):
                self.assertEqual(entries()[-2]["outcome"], "interrupted")
                self.assertEqual(entries()[-2]["seconds"], 15)
            self.assertEqual(before["tail"] + 1, entries()[-1]["id"])
            from cahokia.iii.report import evaluation_costs, projection

            from cahokia.iii.protocol import Review

            rows = entries()
            costs = evaluation_costs(run_path(), set(), None, rows)
            self.assertEqual(costs["charged_seconds"], sum(r["seconds"] for r in rows[2:]))
            self.assertEqual(costs["unsuccessful_or_open"], 2)
            self.assertEqual(costs["closed_by_protocol"], {})
            # Pure arithmetic on a measured disposable ledger duration. An absent full
            # review cannot be priced by scaling another mode, depth or tier.
            elapsed = costs["charged_seconds"]
            modes = (
                Review(roots=1),
                Review(roots=16),
                Review(message="zero"),
                Review(depth=1),
                Review(split="transfer"),
            )
            tariffs = {r.identity: dict(median_seconds=elapsed) for r in modes}
            result = projection(40960, 4096, 0, rows, tariffs)
            self.assertIsNone(result["science_seconds"])
            self.assertIsNone(result["total_seconds"])
            tariffs[Review().identity] = dict(median_seconds=elapsed)
            result = projection(40960, 4096, 1, rows, tariffs)
            self.assertEqual(result["science_seconds"], 3 * elapsed)
            self.assertAlmostEqual(result["train_seconds"], 9 * rows[1]["seconds"])
            self.assertAlmostEqual(result["total_seconds"], 9 * rows[1]["seconds"] + 3 * elapsed)
            self.assertAlmostEqual(
                result["remaining_campaign_after_projection"],
                budget(rows)["remaining_seconds"] - result["total_seconds"],
            )
            self.assertAlmostEqual(
                result["remaining_broad_after_projection"],
                budget(rows)["broad_remaining_seconds"] - result["train_seconds"],
            )
            self.assertIsNone(projection(40960, 0, 0, rows, tariffs)["total_seconds"])
            return
        if mode != "decision":
            raise ValueError("unknown public check")
        from tests.iii.support import source_catalog
        from cahokia.iii.corpus import prepare
        from cahokia.iii.report import capacity, inventory, report
        from cahokia.iii.provenance import validate_run
        from cahokia.iii.artifacts import sign

        c = Config.load()
        sizing = capacity(c)
        self.assertTrue(sizing["fits"])
        self.assertEqual(
            sizing["two_rolls_and_retained_opening"], 3 * (c.model.summary()["state_bytes"] + 2**20)
        )
        spare = sizing["unallocated_after_projection"]
        self.assertEqual(capacity(c, spare)["unallocated_after_projection"], 0)
        self.assertFalse(capacity(c, spare, 1)["fits"])
        with self.assertRaises(ValueError):
            capacity(c, -1)

        folder = root("input", "public")
        digest = source_catalog(folder, 409600, groups=24)
        cli = [sys.executable, "-m", "cahokia.iii"]
        options = ["public", "--seconds", "20"]
        decision = json.loads(subprocess.check_output(cli + ["data-plan"] + options))
        self.assertEqual(decision["catalog"], digest)
        with self.assertRaises(PermissionError):
            prepare("public", 20, digest)
        self.assertFalse(entries())
        build = json.loads(
            subprocess.check_output(
                cli + ["build-data"] + options + ["--approve", decision["identity"]]
            )
        )
        self.assertEqual(
            build["identity"], read_json(root("decisions", "public") / "data.json")["artifact"]
        )
        command = cli + [
            "propose-qualify",
            "--seconds",
            "600",
            "--updates",
            "64",
            "--data",
            "public",
            "--targets",
            "409600",
        ]
        reply = json.loads(subprocess.check_output(command))
        self.assertEqual(reply, json.loads(subprocess.check_output(command)))
        plan = read_plan(reply["approval_required"])
        self.assertEqual(revalidate(plan), c)
        audit = root("decisions", "public") / "data.json"
        original = audit.read_bytes()
        audit.unlink()
        with self.assertRaises(FileNotFoundError):
            revalidate(plan)
        audit.write_bytes(original)
        self.assertEqual(reply["budget"]["tail"], 1)
        self.assertEqual(reply["durable_update"], 0)
        self.assertFalse((run_path() / "lineage.json").exists())
        self.assertEqual(report(c)["status"]["state"], "uninitialized")
        self.assertEqual(inventory(c)["verified"], {})
        with self.assertRaises(ValueError):
            read_plan("../cahokia-ii")
        bad = dict(plan["run"])
        bad.pop("identity")
        bad["source"] = {}
        with self.assertRaises(ValueError):
            validate_run(c, sign(bad))
        with compute_session("public-activity"):
            pass
        with self.assertRaisesRegex(ValueError, "stale"):
            revalidate(plan)
        path = root("decisions", "cahokia-iii") / (reply["approval_required"] + ".json")
        changed = read_json(path)
        changed["request"]["seconds"] += 1
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "identity"):
            read_plan(reply["approval_required"])
        self.assertFalse((run_path() / "authorizations").exists())

        # Exercise the real controller on a disposable admission without going
        # through device dispatch. The manager drops its copy of the descriptor.
        from cahokia.iii.manager import admitted

        fresh = json.loads(subprocess.check_output(command))["approval_required"]
        with admitted(fresh) as lock:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tests.iii.test_admission",
                    "signal",
                    fresh,
                    str(lock.fileno()),
                ],
                pass_fds=(lock.fileno(),),
                stdin=subprocess.PIPE,
            )
        with child:
            try:
                self.assertTrue(show()["worker_lock_held"])
                self.assertEqual(pause()["decision"], fresh)
                with self.assertRaises(RuntimeError):
                    with admitted(fresh):
                        self.fail("duplicate admission")
            finally:
                child.communicate(b"check", timeout=8)
        self.assertEqual(child.returncode, 0)
        self.assertFalse(show()["worker_lock_held"])
        self.assertEqual(show()["state"], "interrupted")
        self.assertEqual(len(entries()), 2)
        with self.assertRaises(ValueError):
            with admitted(fresh):
                self.fail("spent ticket accepted")
        # A measured start without a roll must never be confused with a fresh run.
        self.assertIsNone(inventory(c)["latest"])
        journal = Journal(run_path(), 3, fingerprint([plan["run"]["identity"], 0]), fresh)
        journal.append(dict(update=1))
        journal.close()
        from cahokia.iii.admission import proposal

        with self.assertRaisesRegex(ValueError, "missing recovery rolls"):
            proposal(c, "qualify", 600, 64, recover=True)
        (run_path() / "lineage.json").unlink()
        for check in (inventory, report, capacity):
            with self.assertRaisesRegex(ValueError, "orphaned"):
                check(c)

    def signal(self, digest, fd):
        import signal
        from cahokia.campaign import artifact_home
        from cahokia.iii.manager import Supervisor

        self.assertTrue(artifact_home().name.startswith("public-admission-"))
        self.assertEqual(sys.stdin.buffer.read(), b"check")
        managed = Supervisor(digest, fd, 0)
        self.assertTrue(managed.paused)
        self.assertFalse(managed.stop)
        signal.raise_signal(signal.SIGTERM)
        self.assertTrue(managed.stop)
        with self.assertRaises(FileExistsError):
            Supervisor(digest, fd, 0)


if __name__ == "__main__":
    if sys.argv[1] == "signal":
        Safety().signal(sys.argv[2], int(sys.argv[3]))
    else:
        Safety().exercise(sys.argv[1])
