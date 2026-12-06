"""Inference-only affine packing that keeps one shared embedding and recurrent pair."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from cahokia.model import Cahokia

GROUP_SIZE = 64
MODE = "affine"
PROJECTIONS = ("q", "k", "v", "out", "up", "positive", "down")
FIELDS = ("weight", "scales", "biases")


class PackedMatrix(nn.Module):
    def __init__(self, weight, scales, biases, bits):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self._bits = bits
        self.freeze()

    def __call__(self, state):
        return mx.quantized_matmul(
            state, self.weight, self.scales, self.biases, transpose=True,
            group_size=GROUP_SIZE, bits=self._bits, mode=MODE,
        )

    def gather(self, tokens):
        return mx.dequantize(
            self.weight[tokens], self.scales[tokens], self.biases[tokens],
            group_size=GROUP_SIZE, bits=self._bits, mode=MODE,
        )


def pack_weights(model, bits):
    if bits not in (4, 8):
        raise ValueError("affine bundle bit width must be four or eight")
    stored = {}
    for name, tensor in tree_flatten(model.parameters()):
        if name == "embedding" or name.endswith(".weight"):
            prefix = name.removesuffix(".weight")
            values = mx.quantize(tensor, group_size=GROUP_SIZE, bits=bits, mode=MODE)
            stored.update({f"{prefix}.{key}": value for key, value in zip(FIELDS, values, strict=True)})
        else:
            stored[name] = tensor
    mx.eval(stored)
    return stored


class PackedCahokia(Cahokia):
    def __init__(self, config, payload, bits):
        if bits not in (4, 8):
            raise ValueError("unsupported affine bundle bit width")
        super().__init__(config)
        schema = self.parameter_inventory()
        pending = dict(payload)

        def packed(name, rows, width):
            values = [pending.pop(f"{name}.{key}") for key in FIELDS]
            weight, scales, biases = values
            groups = (rows, width // GROUP_SIZE)
            if (weight.dtype != mx.uint32 or weight.shape != (rows, width * bits // 32)
                    or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16
                    or scales.shape != groups or biases.shape != groups):
                raise ValueError(f"invalid affine tensor schema for {name}")
            return PackedMatrix(*values, bits)

        self.embedding = packed("embedding", *schema["embedding"])
        for index, block in enumerate(self.blocks):
            for projection in PROJECTIONS:
                path = f"blocks.{index}.{projection}"
                setattr(block, projection, packed(path, *schema[f"{path}.weight"]))
        for key, size in pending.items():
            if key not in schema or size.shape != schema[key] or size.dtype != mx.bfloat16:
                raise ValueError("invalid unpacked parameter")
        remaining = {"final_norm", *(f"blocks.{index}.{name}" for index in range(12)
                                     for name in ("gate", "ffn_norm"))}
        if set(pending) != remaining:
            raise ValueError("unpacked gate and norm tensors differ from inventory")
        # Quantized matrices replace the dense allocations. Only gate and norm
        # arrays still use the original checkpoint names.
        self.load_weights(list(pending.items()), strict=False)
        self.freeze()

    def input_embeddings(self, tokens):
        return self.embedding.gather(tokens)

    def logits(self, states):
        return self.embedding(states)
