"""Offline integer codec comparisons. No training dependencies."""

import math
from cahokia.compute import MIN_I32, MAX_I32
from cahokia.compute.decimal import VERSION, digits

CODES = ("twos", "zigzag", "signed_magnitude", VERSION)


def encode(value, kind):
    if type(value) is not int or not MIN_I32 <= value <= MAX_I32:
        raise ValueError("expected signed i32")
    if kind == VERSION:
        return digits(value)
    if kind == "twos":
        code = value & 0xffffffff
    elif kind == "zigzag":
        code = (value << 1) ^ (value >> 31)
    elif kind == "signed_magnitude":
        # Reserve negative zero to represent the one extra negative value.
        code = abs(value) | ((value < 0) << 31)
    else:
        raise ValueError("unknown integer codec")
    return [float((code >> j) & 1) for j in range(32)]


def decode(features, kind):
    if len(features) != 32 or not all(math.isfinite(v) for v in features):
        raise ValueError("malformed value features")
    if kind == VERSION:
        value = sum(round(9*v)*10**i for i, v in enumerate(features[:10]))
        value *= -1 if features[31] else 1
    else:
        n = sum(int(v) << j for j, v in enumerate(features))
        if kind == "twos":
            value = n - ((n >> 31) << 32)
        elif kind == "zigzag":
            value = (n >> 1) ^ -(n & 1)
        elif kind == "signed_magnitude":
            value = -(n & MAX_I32 or 2**31) if n >> 31 else n
        else:
            raise ValueError("unknown integer codec")
    if any(abs(a-b) > 1e-7 for a, b in zip(features, encode(value, kind), strict=True)):
        raise ValueError("inconsistent value encoding")
    return value
