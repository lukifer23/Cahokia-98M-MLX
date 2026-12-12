import unittest

import mlx.core as mx

from cahokia.campaign import compute_session
from cahokia.config import DEPTHS, PARAMETERS, ModelConfig
from cahokia.model import Cahokia, reference_attention


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(compute_session("model-correctness"))
        mx.set_default_device(mx.gpu)
        cls.model = Cahokia()
        mx.eval(cls.model.parameters())

    def assert_close(self, actual, expected, atol, rtol):
        actual, expected = actual.astype(mx.float32), expected.astype(mx.float32)
        self.assertTrue(mx.allclose(actual, expected, atol=atol, rtol=rtol).item(),
                        f"maximum absolute error {mx.max(mx.abs(actual - expected)).item():.6g}")

    def test_inventory_and_neutral_gates(self):
        inventory = self.model.parameter_inventory()
        self.assertEqual(len(inventory), 110)
        self.assertEqual(inventory["embedding"], (16_384, 768))
        self.assertEqual(sum(v.size for _, v in self.flat_weights(self.model)), PARAMETERS)
        alternative = Cahokia(ModelConfig(kv_heads=6))
        self.assertEqual(sum(v.size for _, v in self.flat_weights(alternative)), PARAMETERS)
        for block in self.model.blocks:
            multiplier = block.attention_gate(mx.ones((1, 1, 768)))
            self.assertTrue(mx.all(multiplier == 1).item())

    @staticmethod
    def flat_weights(model):
        from mlx.utils import tree_flatten
        return tree_flatten(model.trainable_parameters())

    def test_reference_and_cache_at_every_supported_depth(self):
        tokens = mx.array([[1, 19, 19, 50, 1099, 2, 4, 10, 70, 650, 11, 5]])
        for depth in (*DEPTHS, 4):
            with self.subTest(depth=depth):
                full = self.model(tokens, depth, offset=9_731, dtype=mx.float32)
                ref = self.model(tokens, depth, offset=9_731, dtype=mx.float32, reference=True)
                self.assert_close(full, ref, 3e-5, 3e-5)
                for chunk in (1, 2):
                    cache = self.model.new_cache(depth, capacity=27, position_offset=9_731)
                    parts = []
                    for start in range(0, tokens.shape[1], chunk):
                        result = self.model(tokens[:, start:start + chunk], depth, cache=cache, dtype=mx.float32)
                        mx.eval(result, cache.slots)
                        parts.append(result)
                    self.assert_close(mx.concatenate(parts, axis=1), full, 5e-5, 5e-5)
                    self.assertEqual(len(cache.slots), 10 + depth * 2)
                    if depth > 1:
                        self.assertGreater(mx.max(mx.abs(cache.slots[5][0] - cache.slots[7][0])).item(), 0.01)
                    with self.assertRaises(ValueError):
                        self.model(tokens, depth % 3 + 1, cache=cache)

    def test_cache_growth_preserves_prefix_across_all_invocations(self):
        tokens = mx.arange(262, dtype=mx.int32)[None, :]
        for depth in (*DEPTHS, 4):
            with self.subTest(depth=depth):
                cache = self.model.new_cache(depth, capacity=262, position_offset=13)
                self.model(tokens[:, :255], depth, cache=cache, dtype=mx.float32, last_only=True)
                mx.eval(cache.slots)
                prefix = cache.slots
                self.model(tokens[:, 255:261], depth, cache=cache, dtype=mx.float32, last_only=True)
                result = self.model(tokens[:, -1:], depth, cache=cache, dtype=mx.float32)
                direct = self.model(tokens, depth, offset=13, dtype=mx.float32, last_only=True)
                self.assert_close(result, direct, 5e-5, 5e-5)
                for old, new in zip(prefix, cache.slots, strict=True):
                    for a, b in zip(old, new, strict=True):
                        self.assertEqual(a.shape[2], 256)
                        self.assertEqual(b.shape[2], 262)
                        self.assertTrue(mx.array_equal(a[:, :, :255], b[:, :, :255]).item())

    def test_teacher_forcing_excludes_prompt_and_includes_last_target(self):
        from cahokia.model.inference import score_document_reference

        prefix, answer = list(range(10, 21)), [36, 732, 5]
        for depth in DEPTHS:
            receipt = score_document_reference(self.model, prefix, answer, depth=depth)
            logits = self.model(mx.array([[*prefix, *answer[:-1]]]), depth).astype(mx.float32)
            expected = -sum(nn_logit[token].item() for nn_logit, token in zip(
                logits[0, len(prefix)-1:] - mx.logsumexp(logits[0, len(prefix)-1:], axis=-1, keepdims=True),
                answer, strict=True))
            self.assertEqual(receipt["targets"], len(answer))
            self.assertAlmostEqual(receipt["loss_nats"], expected, places=4)

    def test_shared_gate_gradient_sums_unrolled_occurrences(self):
        block = self.model.blocks[5]
        next_block = self.model.blocks[6]
        gate = block.gate
        x = mx.random.normal((1, 12, 768), key=mx.random.key(19))

        def unrolled(gate_first, gate_second):
            block.gate = gate_first
            try:
                first, _ = block(x, 0)
                first, _ = next_block(first, 0)
                block.gate = gate_second
                second, _ = block(first, 0)
                second, _ = next_block(second, 0)
                return mx.mean(second**2)
            finally:
                block.gate = gate

        separate = mx.grad(unrolled, argnums=(0, 1))(gate, gate)
        shared = mx.grad(lambda tied: unrolled(tied, tied))(gate)
        self.assert_close(shared, separate[0] + separate[1], 1e-8, 2e-6)
        for occurrence in separate:
            self.assertGreater(mx.linalg.norm(occurrence).item(), 1e-5)

    def test_bfloat16_gqa_backward_against_explicit_reference(self):
        keys = mx.random.split(mx.random.key(41), 4)
        q = mx.random.normal((1, 12, 257, 64), key=keys[0])
        k = mx.random.normal((1, 3, 257, 64), key=keys[1])
        v = mx.random.normal(k.shape, key=keys[2]).astype(mx.bfloat16)
        q, k = (mx.fast.rms_norm(x, None, 1e-5).astype(mx.bfloat16) for x in (q, k))
        tangent = mx.random.normal(q.shape, key=keys[3]).astype(mx.bfloat16)

        def native(q, k, v):
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask="causal")

        output, gradients = mx.vjp(native, [q, k, v], [tangent])
        expected, expected_gradients = mx.vjp(reference_attention, [q, k, v], [tangent])
        self.assert_close(output[0], expected[0], 0.012, 0.013)
        for gradient, ref in zip(gradients, expected_gradients, strict=True):
            diff = mx.linalg.norm((gradient - ref).astype(mx.float32))
            baseline = mx.linalg.norm(ref.astype(mx.float32))
            self.assertLess((diff / baseline).item(), 0.015)
