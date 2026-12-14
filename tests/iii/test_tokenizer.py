import tempfile
import unittest
from pathlib import Path

from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.artifacts import seal, verify, publication, write_json, root
from cahokia.iii.config import CALL, DIGITS, MINUS, TURN
from cahokia.iii.tokenizer import (
    fit_comparison,
    validate,
    load,
    exact,
    answer_ids,
    prompt_ids,
    PRODUCTION,
    REFERENCE,
)
from tests.iii.support import vocabulary_documents


class DigitTokenizer(unittest.TestCase):
    def test_wire_and_manifest(self):
        sample = [("lexicon", text) for text in vocabulary_documents()]
        sample.append(("numbers", ("-1005 123456 111 12345 ") * 60))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model"
            with publication(dest) as stage:
                t, ref, stats = fit_comparison(sample, stage)
                first = seal(stage, "byte-bpe", stats)
            self.assertGreater(stats["by_source"]["numbers"]["inflation"], 0.1)
            self.assertEqual(load(dest / PRODUCTION).get_vocab_size(), 16384)
            self.assertEqual(load(dest / REFERENCE, individual=False).get_vocab(), ref.get_vocab())
            with self.assertRaises(ValueError):
                validate(ref)
            self.assertEqual(verify(dest, "byte-bpe"), first)
            with publication(Path(tmp) / "again") as second:
                _, _, other = fit_comparison(sample, second)
                self.assertEqual(first, seal(second, "byte-bpe", other))
            for v in ("-909090", "0", "10101", "-2147483648", "2147483647"):
                want = ([MINUS] if v[0] == "-" else []) + [DIGITS[int(c)] for c in v.lstrip("-")]
                self.assertEqual(answer_ids(t, v), want + [TURN])
            for msg in (
                " ".join(CONTROLS),
                "\r\n-4.3e1 😀 測試\0",
                "def f(n):\n    return n+100\n",
            ):
                self.assertEqual(t.decode(exact(t, msg)), msg)
                self.assertNotIn(CALL, prompt_ids(t, msg))
            (dest / PRODUCTION).write_text("{}")
            with self.assertRaises(ValueError):
                verify(dest, "byte-bpe")

    def test_atomic_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt"
            write_json(path, {"step": 1})
            with self.assertRaises(FileExistsError):
                write_json(path, {"step": 2})
            self.assertEqual(path.read_bytes(), b'{"step":1}\n')
            dest = Path(tmp) / "stage"
            with self.assertRaises(ZeroDivisionError):
                with publication(dest):
                    _ = 1 / 0
            self.assertFalse(dest.exists())
            for area, name in (("runs", "../cahokia-ii"), ("input", "/"), ("historical", "run")):
                with self.assertRaises(ValueError):
                    root(area, name)
