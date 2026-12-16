"""Public checks for bound followup work and the exposure audit."""

import os
from pathlib import Path
import tempfile
import unittest

from cahokia.campaign import compute_session
from cahokia.iii.accounting import budget, entries
from cahokia.iii.admission import item
from cahokia.iii.artifacts import sign, write_json
from scripts.confluence import release
from scripts.confluence_analysis import managed
from scripts.confluence_analysis.audit import natural


class Followup(unittest.TestCase):
    def test_one_use_and_binding(self):
        with self.assertRaises(PermissionError):
            managed.require_job("audit", {"audit": 1})
        with tempfile.TemporaryDirectory() as home:
            old = os.environ.get("CAHOKIA_HOME")
            try:
                os.environ["CAHOKIA_HOME"] = home
                job = managed.require_job("audit", {})
                p = sign(
                    dict(
                        version=managed.VERSION,
                        window=release.WINDOW,
                        job="audit",
                        phase=job.phase,
                        seconds=job.limit,
                        budget=budget(entries()),
                    )
                )
                f = managed.home()
                write_json(item(f / "plans", p["identity"]), p)
                handle = {}
                with compute_session(job.phase, receipt=handle):
                    i = handle["ledger_row_id"]
                    write_json(
                        f / "tickets" / f"{i}.json",
                        sign(dict(ledger=i, decision=p["identity"])),
                    )
                    self.assertEqual(managed.ticket(i), p)
                    result = sign(
                        dict(decision=p["identity"], ledger=i, job="audit", data={})
                    )
                    write_json(item(f / "evidence", result["identity"]), result)
                row = entries()[-1]
                receipt = dict(
                    ledger=i,
                    decision=p["identity"],
                    result=result["identity"],
                    seconds=row["seconds"],
                    finished=row["finish_utc"],
                )
                target = f / "receipts" / f"{i}.json"
                write_json(target, sign(receipt))
                self.assertEqual(managed.evidence(i), result)
                with self.assertRaises(FileExistsError):
                    write_json(target, sign(receipt))
                for fix in (
                    {"seconds": job.limit + 1},
                    {"ledger": i + 1},
                    {"finished": None},
                ):
                    write_json(target, sign({**receipt, **fix}), replace=True)
                    with self.assertRaises(ValueError):
                        managed.evidence(i)
            finally:
                if old is None:
                    os.environ.pop("CAHOKIA_HOME")
                else:
                    os.environ["CAHOKIA_HOME"] = old

    def test_actual_packed_windows(self):
        from cahokia.iii.corpus import Corpus, build
        from tests.iii.support import source_catalog

        with tempfile.TemporaryDirectory() as home:
            folder = Path(home)
            origin = folder / "input"
            manifest = source_catalog(origin)
            path = folder / "corpus"
            receipt = build(origin, path, expected=manifest)
            corpus = Corpus(path, receipt["identity"])
            report = natural(corpus, 8192, 14336, lambda: None)
            for key, (left, right) in {
                "before": (2048, 8192),
                "matched": (8192, 14336),
                "next": (14336, 20480),
                "remaining": (14336, corpus.targets),
            }.items():
                before, after = corpus.exposure(left), corpus.exposure(right)
                for domain, values in report["windows"][key].items():
                    self.assertEqual(
                        values["targets"], after.get(domain, 0) - before.get(domain, 0)
                    )
                    self.assertLessEqual(values["max_group"], values["targets"])
                    self.assertLessEqual(values["longest_gap"], right - left)
            with self.assertRaises(ValueError):
                natural(corpus, 8192, 8192, lambda: None)
