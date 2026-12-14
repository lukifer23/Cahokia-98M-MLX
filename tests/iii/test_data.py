from pathlib import Path
import tempfile
import unittest

from cahokia.iii.artifacts import write_json
from cahokia.iii.corpus import Corpus, build, index_entries
from cahokia.iii.sources import catalog, group_digest, rejected, split
from tests.iii.support import source_catalog


class CorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.source, cls.path = d / "input", d / "data"
        cls.digest = source_catalog(cls.source)
        cls.receipt = build(cls.source, cls.path, expected=cls.digest)
        cls.corpus = Corpus(cls.path, cls.receipt["identity"])

    def test_replay(self):
        corpus = self.corpus
        self.assertEqual(corpus.exposure(corpus.targets), corpus.meta["target_counts"])
        self.assertEqual(sum(corpus.exposure(0).values()), 0)
        x, y = corpus.batch(0, 4096, 1024)
        u, v = corpus.batch(4096, 4096, 1024)
        self.assertEqual((x + u, y + v), corpus.batch(0, 8192, 1024))
        self.assertEqual(y[-1][-1], u[0][0])
        self.assertEqual(x[0][0], 0)
        with self.assertRaises(EOFError):
            corpus.batch(corpus.targets - 4095, 4096, 1024)
        with self.assertRaises(ValueError):
            corpus.batch(-1, 4096, 1024)
        held = list(corpus.documents())
        self.assertEqual([d[0] for d in held], ["educational", "python"])
        dev = {d[1] for d in held}
        train = {r[-2].hex() for r in index_entries(self.path / "train.idx")}
        self.assertFalse(train & dev)
        self.assertEqual({split(101, g) for g in train}, {"train"})
        self.assertEqual({split(101, g) for g in dev}, {"dev"})
        for metrics in corpus.meta["sources"].values():
            self.assertGreaterEqual(metrics["duplicate"], 1)
            self.assertEqual(metrics["size"], 1)
            self.assertEqual(metrics["sealed"], 1)
        self.assertEqual(corpus.meta["sources"]["python"]["code_license_or_generated"], 1)

    def test_immutable(self):
        path = self.path.parent / "replay"
        self.assertEqual(build(self.source, path, expected=self.digest), self.receipt)
        with self.assertRaises(FileExistsError):
            build(self.source, path, expected=self.digest)
        with (path / "train.bin").open("r+b") as handle:
            handle.write(b"XX")
        with self.assertRaises(ValueError):
            Corpus(path)

    def test_eligibility(self):
        a = dict(
            group="repo",
            id=100,
            text="for x in range(5):\n    print(x)\n" * 6,
            generated=False,
            license="unlicensed",
        )
        self.assertEqual(
            rejected(
                dict(a, text="print(" + " abc def ghi jkl mno pqr stu vwx " * 7, license="mit"),
                "python",
            ),
            "syntax",
        )
        self.assertEqual(group_digest("  A   B "), group_digest("a b"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "source"
            digest = source_catalog(folder)
            plan = catalog(folder)
            with (folder / "edu.jsonl").open("ab") as f:
                f.write(b"{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                build(folder, Path(tmp) / "malformed", expected=digest)
            self.assertFalse((Path(tmp) / "malformed").exists())
            plan["shards"][0]["allow_training"] = False
            write_json(folder / "catalog.json", plan, replace=True)
            with self.assertRaisesRegex(ValueError, "rights"):
                catalog(folder)

    def test_bounded_ingestion_and_ambiguous_records(self):
        from cahokia.iii.sources import raw_records, BOUND
        from cahokia.iii.artifacts import read_json

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.jsonl"
            p.write_bytes(b"!" * (17 * BOUND) + b'\n{"id":1}\n' + b"!" * (9 * BOUND))
            self.assertEqual(list(raw_records(p, {})), [None, dict(id=1), None])
            p.write_bytes(b'{"id":1,"id":2}\n')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(raw_records(p, {}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_json(p)
            p.write_bytes(b"[]\n")
            with self.assertRaisesRegex(ValueError, "JSONL"):
                list(raw_records(p, {}))
        with self.assertRaisesRegex(ValueError, "Parquet"):
            list(raw_records(self.source / "code.parquet", {"text": "missing"}))

    def test_no_partial_publication_or_credentialed_attribution(self):
        from cahokia.iii.limits import Limits, LimitExceeded

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "catalog"
            out = Path(tmp) / "packed"
            approval = source_catalog(folder)
            with self.assertRaises(LimitExceeded):
                build(folder, out, expected=approval, tick=Limits(0).check)
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(tmp).glob(".building-*")), [])
            plan = catalog(folder)
            for uri in (
                "https://login@invalid.example/data",
                "https://invalid.example/?query=value",
            ):
                plan["shards"][0]["uri"] = uri
                write_json(folder / "catalog.json", plan, replace=True)
                with self.assertRaisesRegex(ValueError, "credential"):
                    catalog(folder)
            plan["shards"][0]["uri"] = "local:public"
            plan["shards"][0]["path"] = "absent.jsonl"
            write_json(folder / "catalog.json", plan, replace=True)
            with self.assertRaisesRegex(ValueError, "regular"):
                catalog(folder)
