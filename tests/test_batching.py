import struct
import unittest

import mlx.core as mx

from cahokia.data.stream import TokenStream
from cahokia.training import read_batch


class BatchingTest(unittest.TestCase):
    def test_grouped_sequences_have_the_same_inputs_and_targets_as_serial_microbatches(self):
        tokens = TokenStream([struct.pack("<7H", *range(7)), struct.pack("<7H", *range(7, 14))])
        together = read_batch(tokens, start=1, length=3, batch_size=4)
        separate = [read_batch(tokens, start=1 + 3 * i, length=3) for i in range(4)]
        for i, group in enumerate(together):
            self.assertEqual(group.tolist(), mx.concatenate([pair[i] for pair in separate]).tolist())
