"""Inspect actual FP32 checkpoint changes without loading two models."""

import hashlib
import json
import math
import mmap
import struct
from contextlib import ExitStack

from cahokia.training.checkpoint import verify_generation


def read_tensors(payload):
    header_size = struct.unpack_from("<Q", payload)[0]
    if header_size > 1024**2 or 8 + header_size > len(payload):
        raise ValueError("invalid SafeTensors header size")
    header = json.loads(payload[8:8 + header_size])
    header.pop("__metadata__", None)
    base = 8 + header_size
    for tensor in header.values():
        start, end = tensor["data_offsets"]
        expected = math.prod(tensor["shape"]) * 4
        if tensor["dtype"] != "F32" or not 0 <= start < end <= len(payload) - base or end - start != expected:
            raise ValueError("invalid FP32 checkpoint tensor layout")
    return base, header


def compare(before, after):
    left_state, right_state = verify_generation(before), verify_generation(after)
    if left_state["model"] != right_state["model"] or left_state["tokenizer_sha256"] != right_state["tokenizer_sha256"]:
        raise ValueError("checkpoint model or tokenizer differs")
    with ExitStack() as stack:
        tensors = []
        for path in (before, after):
            file = stack.enter_context((path / "model.safetensors").open("rb"))
            tensors.append(stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)))
        (left_start, left), (right_start, right) = map(read_tensors, tensors)
        if left.keys() != right.keys():
            raise ValueError("checkpoint tensor names differ")
        roles = {key: {"tensors": 0, "changed": 0} for key in ("recurrent", "outer", "embedding", "final_norm")}
        gate_squared = max_gate = 0.0
        gate_elements = 0
        for name in sorted(left):
            a, b = left[name], right[name]
            if (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]):
                raise ValueError(f"checkpoint tensor shape differs: {name}")
            lo, hi = a["data_offsets"]
            new_lo, new_hi = b["data_offsets"]
            with memoryview(tensors[0])[left_start + lo:left_start + hi] as old, (
                memoryview(tensors[1])[right_start + new_lo:right_start + new_hi]
            ) as new:
                changed = hashlib.sha256(old).digest() != hashlib.sha256(new).digest()
                if name.endswith(".gate"):
                    count = len(new) // 4
                    first = struct.unpack(f"<{count}f", old)
                    last = struct.unpack(f"<{count}f", new)
                    gate_squared += sum((x - y) ** 2 for x, y in zip(first, last, strict=True))
                    max_gate = max(max_gate, max(abs(x) for x in last))
                    gate_elements += count
            if name.startswith(("blocks.5.", "blocks.6.")):
                role = "recurrent"
            elif name.startswith("blocks."):
                role = "outer"
            elif name == "embedding":
                role = "embedding"
            elif name == "final_norm":
                role = "final_norm"
            else:
                raise ValueError(f"unrecognized checkpoint tensor: {name}")
            roles[role]["tensors"] += 1
            roles[role]["changed"] += int(changed)
    return {"before_update": left_state["update"], "after_update": right_state["update"],
            "roles": roles, "gate_delta_rms": math.sqrt(gate_squared / gate_elements),
            "gate_weight_max_abs": max_gate}
