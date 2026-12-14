"""Differentiable III objectives. Normalize once per update, including uneven microbatches."""

from dataclasses import dataclass

import mlx.core as mx

from .batch import operands
from .config import ADDRESSES, CALL, OPS, TURN


@dataclass(frozen=True)
class Work:
    stream: str
    depth: int
    batches: tuple
    counts: dict
    identity: str


def text_work(x, y, depth):
    from .config import fingerprint

    if (
        not x
        or len(x) != len(y)
        or not x[0]
        or any(len(a) != len(x[0]) or len(b) != len(a) for a, b in zip(x, y, strict=True))
    ):
        raise ValueError("invalid shifted natural microbatches")
    n = len(x) * len(x[0])
    return Work(
        "text",
        depth,
        tuple(
            (mx.array([a]), mx.array([b]), mx.array(n, mx.float32))
            for a, b in zip(x, y, strict=True)
        ),
        dict(natural=n),
        fingerprint([depth, x, y]),
    )


def event_work(data, microbatch):
    if not data.examples or not 0 < microbatch <= len(data.examples):
        raise ValueError("missing event examples")
    counts = data.counts
    batches = []
    denom = mx.array([max(1, counts[key]) for key in ("assistant", "fields", "places")], mx.float32)
    for i in range(0, len(data.examples), microbatch):
        examples = data.examples[i : i + microbatch]

        def tensor(name, dtype=mx.int32):
            return mx.array([getattr(ex, name) for ex in examples], dtype)

        batches.append(
            (
                tensor("x"),
                tensor("y"),
                tensor("mask", mx.bool_),
                tensor("roles"),
                tensor("position"),
                tensor("decision"),
                tensor("payload", mx.float32),
                tensor("fields"),
                mx.array([x.event.clock.features() for x in examples]),
                mx.array([len(operands(x.event)) if x.event.required else 0 for x in examples]),
                denom,
            )
        )
    return Work("event", data.depth, tuple(batches), dict(data.exposure()), data.identity)


def sum_count(values, mask):
    return mx.stack(
        [mx.sum(mx.where(mask, values.astype(mx.float32), 0.0)), mx.sum(mask.astype(mx.float32))]
    )


def label_loss(logits, labels):
    losses = mx.fast.cross_entropy(logits.astype(mx.float32), mx.maximum(0, labels))
    return sum_count(losses, labels >= 0)


def field_losses(writer, labels, literals):
    columns = mx.arange(ADDRESSES)
    legal = (columns[None, None, :] >= 32) | (columns[None, None, :] < literals[:, None, None])
    opcode = label_loss(writer[:, :, :OPS], labels[:, :, 0])

    def address(start, slot):
        scores = mx.where(legal, writer[:, :, start : start + ADDRESSES], -1e9)
        return label_loss(scores, labels[:, :, slot])

    return opcode, address(OPS, 1), address(OPS + ADDRESSES, 2)


TEXT = ("natural",)
EVENT = (
    "assistant",
    "fields",
    "places",
    "opcode",
    "left",
    "right",
    "routing",
    "marker",
    "direct",
    "returned",
    "termination",
    "invalid_role",
)


def objective(model, stream, depth, *, dtype=mx.bfloat16, recompute=False):
    train = model.config.training

    def text(x, y, denominator):
        scores = model(x, depth, dtype=dtype, recompute=recompute)
        losses = mx.fast.cross_entropy(scores, y)
        stats = mx.stack([mx.sum(losses.astype(mx.float32)), mx.array(y.size, mx.float32)])
        return stats[0] / denominator, stats[None]

    def event(x, y, mask, roles, positions, decision, returns, labels, clock, literals, denom):
        out = model.forward(
            x,
            depth,
            dtype=dtype,
            clock=clock,
            positions=positions,
            returns=returns,
            recompute=recompute,
        )
        nll = mx.fast.cross_entropy(model.logits(out.hidden), y)
        assistant = sum_count(nll, mask)
        op, left, right = field_losses(out.writer, labels, literals)
        fields = op + left + right
        places = label_loss(out.places, roles)
        main = mx.stack([assistant, fields, places])
        weights = mx.array([train.answer_weight, train.field_weight, train.place_weight])
        loss = mx.sum(weights * main[:, 0] / denom)
        route = mx.arange(y.shape[1])[None, :] == decision[:, None]
        stats = mx.stack(
            [
                assistant,
                fields,
                places,
                op,
                left,
                right,
                sum_count(nll, mask & route),
                sum_count(nll, mask & (y == CALL)),
                sum_count(nll, mask & (positions[:, None] < 0)),
                sum_count(nll, mask & (roles >= 0)),
                sum_count(nll, mask & (y == TURN)),
                sum_count(mx.ones_like(nll), (roles >= 0) != out.active),
            ]
        )
        return loss, stats

    if stream not in ("text", "event"):
        raise ValueError("unknown stream")
    return event if stream == "event" else text


def measurements(work, stats):
    names = TEXT if work.stream == "text" else EVENT
    values = dict(zip(names, stats.tolist(), strict=True))
    if work.stream == "event" and values.pop("invalid_role")[1]:
        raise ArithmeticError("teacher and causal role activity disagree")
    for key in (
        ("natural",) if work.stream == "text" else ("assistant", "fields", "places", "routing")
    ):
        if values[key][1] != work.counts.get(key, 0):
            raise ArithmeticError(f"incorrect label denominator for {key}")
    return {k: dict(nll=s, count=int(n), mean=s / n if n else None) for k, (s, n) in values.items()}
