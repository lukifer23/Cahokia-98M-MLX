import struct
import unittest
from pathlib import Path

from cahokia.data.stream import Part, TokenStream, ii_registration, validate_checkpoint_prefix, verify_ii_append


class DataStreamTest(unittest.TestCase):
    def test_dual_stream_prefix_uses_only_committed_text(self):
        parts = [Part(Path(k), {"splits": {"train": {"tokens": 4097}},
                                "sha256": {"tokenizer.json": "fixed"}}, k) for k in "abc"]
        identity = dict(run="cahokia-ii", phase="ii-broad", dataset_sha256="a",
                        dataset_prefix_sha256=list("abc"), tokenizer_sha256="fixed", sources={"events": "old"})
        state = dict(identity, dataset_prefix_sha256=list("ab"), next_source_cursor=8192)
        self.assertEqual(ii_registration(state, parts[:2])["previous_ids"], 8194)
        self.assertEqual(verify_ii_append(state, identity, parts)["previous_tip"], "b")
        for prior in ([], ["b", "a"], ["a", "c"], list("abcd"), list("abc")):
            with self.assertRaises(ValueError):
                verify_ii_append(dict(state, dataset_prefix_sha256=prior), identity, parts)
        for cursor in (-4096, 8193, 12288):
            with self.assertRaises(ValueError):
                verify_ii_append(dict(state, next_source_cursor=cursor), identity, parts)
        for change in (dict(sources={}), dict(phase="ii-context"), dict(tokenizer_sha256="other"),
                       dict(dataset_prefix_sha256=list("abd"))):
            with self.assertRaises(ValueError):
                verify_ii_append(state, dict(identity, **change), parts)

    def test_microbatch_crosses_multiple_shard_boundaries_without_dropping_tokens(self):
        stream = TokenStream([struct.pack("<2H", 1, 2), struct.pack("<H", 3), struct.pack("<3H", 4, 5, 6)])
        self.assertEqual(struct.unpack("<4H", stream.take(1, 4)), (2, 3, 4, 5))
        self.assertEqual(struct.unpack("<3H", stream.take(3, 3)), (4, 5, 6))
        with self.assertRaises(ValueError):
            stream.take(5, 2)

    def test_resume_allows_append_but_rejects_replacement_and_wrong_cursor(self):
        old = Part(Path("base"), {"splits": {"train": {"tokens": 21}}}, "a")
        extension = Part(Path("next"), {"splits": {"train": {"tokens": 23}}}, "b")
        state = {"update": 2, "next_source_cursor": 16}
        validate_checkpoint_prefix(state, [old, extension], 8)
        state["dataset_prefix_sha256"] = ["a", "b"]
        validate_checkpoint_prefix(state, [old, extension], 8)
        with self.assertRaises(ValueError):
            validate_checkpoint_prefix(state, [old], 8)
        with self.assertRaises(ValueError):
            validate_checkpoint_prefix(state, [old, Part(extension.path, extension.manifest, "c")], 8)
        with self.assertRaises(ValueError):
            validate_checkpoint_prefix({**state, "next_source_cursor": 24}, [old, extension], 8)
