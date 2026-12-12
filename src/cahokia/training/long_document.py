"""Activation-recomputed, single-document execution of the same Cahokia II weights."""

import math
from dataclasses import dataclass

import mlx.core as mx
from mlx.nn.utils import checkpoint

from cahokia.config import execution_order
from cahokia.model import ATTENTION_SCALE, EPSILON
from cahokia.model.ii import IIConfig, rms


@dataclass(frozen=True)
class ContinuationConfig(IIConfig):
    def __post_init__(self):
        if self.context_limit not in (8192, 12288, 16384):
            raise ValueError("unsupported continuation length")
        IIConfig(**{**vars(self), "context_limit": 8192})


def _single_document(block, x):
    """The verified index guarantees no interior reset. Avoid a quadratic global mask."""
    batch, length, width = x.shape
    if block._kind == "D" and length > 1024:
        # Bound the backward graph for the indexed 32-token chunk scan. The FP32
        # matrix remains a differentiable input to the following tile.
        state = None
        outputs = []
        for start in range(0, length, 1024):
            tile = x[:, start:start + 1024]
            segments = mx.zeros(tile.shape[:2], mx.int32)
            y, state = block(tile, segments, segments.astype(mx.bool_), state, start, False)
            outputs.append(y)
        return mx.concatenate(outputs, axis=1)
    if block._kind != "G":
        segments = mx.zeros((batch, length), mx.int32)
        return block(x, segments, segments.astype(mx.bool_), None, 0, False)[0]
    z = rms(x)

    def heads(projection):
        return projection(z).reshape(batch, length, -1, 64).transpose(0, 2, 1, 3)

    def rotate(x):
        return mx.fast.rope(rms(x), 32, traditional=False,
                            base=math.sqrt(block._config.rope_base), scale=1., offset=0)

    attended = mx.fast.scaled_dot_product_attention(
        rotate(heads(block.q)), rotate(heads(block.k)), heads(block.v),
        scale=ATTENTION_SCALE, mask="causal")
    attended = attended * block.attention_gate(z).swapaxes(1, 2)[..., None]
    x = x + block.out(attended.transpose(0, 2, 1, 3).reshape(batch, length, width))
    return x + block.feed_forward(mx.fast.rms_norm(x, block.ffn_norm.astype(x.dtype), EPSILON))


def document_hidden(model, tokens, depth):
    """Recompute the sublayers for backward. Time is absent on ordinary document rows."""
    if tokens.shape[0] != 1 or tokens.shape[1] > model.config.context_limit:
        raise ValueError("expected a single within-document window")
    order = execution_order(depth)
    blocks = [checkpoint(block, lambda x, layer=block: _single_document(layer, x))
              for block in model.blocks]

    def apply(x, start, end):
        for slot in range(start, end):
            x = blocks[order[slot]](x)
        return x

    anchor = apply(model.input_embeddings(tokens).astype(mx.bfloat16), 0, 5)
    for j in range(depth):
        clock = mx.array([[math.log1p(j), math.sin(j), math.cos(j)] + [0.] * 12])
        x = anchor + model.clock(clock).astype(anchor.dtype)[:, None]
        if j:
            x = x + mx.tanh(model.message).astype(x.dtype) * rms(h - anchor)
        h = apply(x, 5 + 2*j, 7 + 2*j)
    h = apply(h, len(order) - 5, len(order))
    return mx.fast.rms_norm(h, model.final_norm.astype(h.dtype), EPSILON)


def document_objective(model, depth):
    @mx.checkpoint
    def tile(hidden, embedding, targets):
        logits = hidden @ embedding.astype(hidden.dtype).T
        # Rematerialization asks for a VJP of every argument, including integer labels.
        return mx.sum(mx.fast.cross_entropy(logits, mx.stop_gradient(targets)))

    def loss(tokens, targets):
        hidden = document_hidden(model, tokens, depth)
        return sum(tile(hidden[:, i:i+512], model.embedding, targets[:, i:i+512])
                   for i in range(0, tokens.shape[1], 512)) / targets.size
    return loss


def validate_document_path(model, tokens, depth):
    """Use a prefix from the actual admitted window before the first update at each depth."""
    x = tokens[:, :1024]
    plain = model.hidden(x, depth)
    rematerialized = document_hidden(model, x, depth)
    diff = mx.linalg.norm((plain - rematerialized).astype(mx.float32))
    relative = (diff / mx.linalg.norm(plain.astype(mx.float32))).item()
    if not relative < .02:
        raise ArithmeticError(f"single-document forward discrepancy: {relative}")
    return relative
