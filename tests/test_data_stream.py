import struct
import unittest
from pathlib import Path

from cahokia.data.stream import Part, TokenStream, validate_checkpoint_prefix


class DataStreamTest(unittest.TestCase):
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
