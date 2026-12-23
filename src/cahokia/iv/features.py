"""Host transforms for explicit request data. No dispatch or semantic label enters this path."""

from dataclasses import dataclass
import math

import numpy as np

from cahokia.compute.program import INITIAL
from cahokia.iii.config import ASSISTANT, TURN, USER
from cahokia.iii.execution import Clock

from .spans import Extraction, align

PERIODS = np.array([4 << i for i in range(12)], dtype=np.float64)
SCALES = np.array([1, 60, 3600, 86400], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Request:
    tokens: tuple[int, ...]
    extraction: Extraction
    clock: Clock

    @property
    def decision(self):
        return len(self.tokens) - 1


def request(tokenizer, text, clock=Clock()):
    """Wire positions use the entire user turn, including the leading control token."""
    clock.features()
    encoded = tokenizer.encode(text, add_special_tokens=False)
    extracted = align(text, encoded, offset=1)
    return Request((USER, *encoded.ids, TURN, ASSISTANT), extracted, clock)


def numeric(values, visible):
    """Four little-endian magnitude bytes, sign, zero, log, fraction, and twelve periods."""
    values = np.asarray(values, dtype=np.float64)
    visible = np.asarray(visible, dtype=np.bool_)
    if (
        values.shape != visible.shape
        or not np.isfinite(values).all()
        or (np.abs(values[visible]) >= 2**32).any()
    ):
        raise ValueError("invalid four-byte numeric feature")
    x = np.where(visible, values, 0)[..., None]
    mag = np.abs(x)
    digits = (np.floor(mag / np.array([1, 256, 65536, 16777216])) % 256) / 255
    phase = (x % PERIODS) * (math.tau / PERIODS)
    features = np.concatenate(
        [
            digits,
            np.sign(x),
            x == 0,
            np.log1p(mag) / math.log(2**32),
            mag - np.floor(mag),
            np.sin(phase),
            np.cos(phase),
        ],
        -1,
    )
    return np.where(visible[..., None], features, 0).astype(np.float32)


REGISTERS = numeric(INITIAL, [True] * 8)


def comparisons(values, visible):
    """Adjacency at modern Unix epochs survives subtraction *before* FP32 conversion."""
    values = np.asarray(values, dtype=np.float64)
    visible = np.asarray(visible, dtype=np.bool_)
    if values.shape != visible.shape or not np.isfinite(values).all():
        raise ValueError("non-finite comparison")
    left, right = np.broadcast_arrays(visible[..., None], visible[..., None, :])
    delta = (values[..., None] - values[..., None, :])[..., None] / SCALES
    channels = np.concatenate([np.tanh(delta), np.exp(-np.abs(delta))], -1)
    return np.concatenate(
        [np.where((left & right)[..., None], channels, 0), left[..., None], right[..., None]], -1
    ).astype(np.float32)


def clock_nodes(clock):
    clock.features()
    return (clock.elapsed, clock.utc, None if clock.utc is None else clock.utc % 86400)


def outside(clock):
    return tuple(x is not None and abs(x) >= 2**32 for x in clock_nodes(clock))


def prompt_inputs(rows, *, temporal=True, comparison=True):
    """Return only prompt-derived model inputs. Numbers are separate from their token locations."""
    if not rows:
        raise ValueError("empty prompt batch")
    b = len(rows)
    numbers = np.zeros((b, 35), np.float64)
    at = np.zeros((b, 32), np.int32)
    known = np.zeros((b, 35), np.bool_)
    clock = np.zeros((b, 16), np.float32)
    end = np.empty(b, np.int32)
    for i, item in enumerate(rows):
        if item.tokens[0] != USER or item.tokens[-2:] != (TURN, ASSISTANT):
            raise ValueError("request wire")
        end[i] = item.decision
        for j, span in enumerate(item.extraction.spans):
            if (
                span.index != j
                or span.token_end is None
                or not 1 <= span.token_start < span.token_end <= end[i] - 1
            ):
                raise ValueError("unbound occurrence")
            at[i, j] = span.token_end - 1
            numbers[i, j] = span.value
            known[i, j] = True
        if temporal:
            clock[i] = item.clock.features()
            for j, x in enumerate(clock_nodes(item.clock), 32):
                if x is not None and abs(x) < 2**32:
                    known[i, j] = True
                    numbers[i, j] = x
    angles = (numbers[:, 32:33] % PERIODS) * (math.tau / PERIODS)
    periods = (np.concatenate([np.cos(angles), np.sin(angles)], -1) * known[:, 32:33]).astype(
        np.float32
    )
    pairs = comparisons(numbers, known) if comparison else np.zeros((b, 35, 35, 10), np.float32)
    return dict(
        end=end,
        at=at,
        known=known,
        clock=clock,
        periods=periods,
        number=numeric(numbers, known),
        pairs=pairs,
    )
