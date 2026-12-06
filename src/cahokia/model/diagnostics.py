"""Forward diagnostics on one reserved prefix."""

import mlx.core as mx

from cahokia.config import execution_order
from cahokia.model import EPSILON


def inspect_prefix(model, tokens, depth):
    state = model.input_embeddings(tokens).astype(mx.bfloat16)
    rows = []
    core_start = None
    for slot, index in enumerate(execution_order(depth)):
        block = model.blocks[index]
        if index == 5:
            core_start = state
        normalized = mx.fast.rms_norm(state, None, EPSILON)
        gate = block.attention_gate(normalized).astype(mx.float32)
        state, _ = block(state, 0)
        row = {
            "execution": slot + 1, "block": index + 1,
            "residual_rms": mx.sqrt(mx.mean(state.astype(mx.float32) ** 2)),
            "gate_mean": mx.mean(gate), "gate_sd": mx.std(gate),
            "gate_saturation_fraction": mx.mean((gate < 0.1) | (gate > 1.9)),
        }
        if index == 6:
            change = state.astype(mx.float32) - core_start.astype(mx.float32)
            row["recurrent_pass_change_rms"] = mx.sqrt(mx.mean(change ** 2))
        mx.eval(state, row)
        rows.append({name: value.item() if isinstance(value, mx.array) else value for name, value in row.items()})
    return rows
