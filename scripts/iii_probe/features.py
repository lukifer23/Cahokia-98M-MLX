"""Frozen causal prefix observations. Semantic offsets are segregated oracle measurements."""

from time import monotonic

import mlx.core as mx

from cahokia.iii.config import CALL, PAD, USER, TURN, ASSISTANT, SLOTS, FIELDS, RETURN_SIZE
from cahokia.iii.model import norm
from cahokia.iii.tokenizer import prompt_ids
from scripts.iii_analysis.pointer import ends
from .data import oracle_positions


def prefix(tok, text):
    tokens = prompt_ids(tok, text)
    at = ends(tok, text)
    if (
        tokens[0] != USER
        or tokens[-2:] != [TURN, ASSISTANT]
        or CALL in tokens
        or tok.decode(tokens[1:-2]) != text
        or not at
    ):
        raise ValueError("not a causal user prefix")
    return tokens + [CALL], at


def normalized(x):
    return norm(x.astype(mx.float32))


def capture(model, tok, batch, *, audit=False, length=64):
    """Right padding only. No program, post-CALL tokens, bridge, or result in either invocation."""
    entries = [prefix(tok, r.event.text) for r in batch]
    n = batch[0].n
    if any(len(ids) > length or len(at) != n for ids, at in entries):
        raise ValueError("invalid literal or prefix geometry")
    ids = mx.array([ids + [PAD] * (length - len(ids)) for ids, _ in entries])
    at = mx.array([at for _, at in entries])
    marker = mx.array([len(ids) - 1 for ids, _ in entries])
    idx = mx.arange(len(batch))
    clock = mx.array([r.event.clock.features() for r in batch])
    trace = []
    out = model.forward(ids, 2, clock=clock, trace=trace)
    if out.writer is not None or len(trace) != 2:
        raise ValueError("unexpected execution")
    h = trace[0]["output"]
    x = normalized(h[idx, marker])
    y = normalized(trace[1]["output"][idx, marker])
    features = dict(
        first=x,
        second=y,
        literal=normalized(h[idx[:, None], at]),
        user=normalized(h[idx, marker - 3]),
        decision=normalized(h[idx, marker - 1]),
        anchor=normalized(trace[0]["anchor"][idx, marker]),
        native=model.writer(x).reshape(len(batch), SLOTS, FIELDS)[:, :2],
        delayed=model.writer(y).reshape(len(batch), SLOTS, FIELDS)[:, :2],
    )
    if audit:
        keys, queries = zip(*(oracle_positions(tok, r.event.text) for r in batch), strict=True)
        for name, pos in (("oracle_key", keys), ("oracle_query", queries)):
            features[name] = normalized(h[idx[:, None], mx.array(pos)])
            features["embedding_" + name] = normalized(
                model.embedding[ids[idx[:, None], mx.array(pos)]]
            )
    mx.eval(features)
    return features


def check_cache(model, tok, row, features):
    seq, at = prefix(tok, row.event.text)
    clock = mx.array([row.event.clock.features()])
    cache = model.new_cache(2, len(seq))
    before = []
    model.forward(mx.array([seq[:-1]]), 2, clock=clock, cache=cache, trace=before)
    now = []
    model.forward(mx.array([[CALL]]), 2, cache=cache, trace=now)
    signals = dict(
        first=normalized(now[0]["output"][0, 0]),
        second=normalized(now[1]["output"][0, 0]),
        literal=normalized(before[0]["output"][0, mx.array(at)]),
    )
    errors = {k: mx.sqrt(mx.mean(mx.square(v - features[k][0]))).item() for k, v in signals.items()}
    exact = model.forward(
        mx.array([seq]),
        2,
        clock=clock,
        positions=mx.array([len(seq) - 1]),
        returns=mx.zeros((1, RETURN_SIZE)),
    ).writer[0, :2]
    errors["writer"] = mx.max(mx.abs(exact - features["native"][0])).item()
    if cache.length != len(seq) or any(
        not 0 <= x <= (0.35 if k == "writer" else 0.05) for k, x in errors.items()
    ):
        raise ArithmeticError(f"cached prefix mismatch {errors}")
    return errors


def timing(model, tok, rows, guard):
    """Synchronized shared-stack timings. Skip lazy suffix and all execution paths."""
    entries = [prefix(tok, r.event.text)[0] for r in rows]
    length = max(map(len, entries))
    ids = mx.array([s + [PAD] * (length - len(s)) for s in entries])
    pos = mx.array([len(s) - 1 for s in entries])
    clock = mx.array([r.event.clock.features() for r in rows])
    idx = mx.arange(len(rows))
    mx.eval(ids, clock, pos, idx)
    trials = {"1": [], "2": []}
    for i in range(9):
        for depth in ((1, 2) if i % 2 == 0 else (2, 1)):
            guard()
            t = monotonic()
            trace = []
            model.forward(ids, depth, clock=clock, trace=trace)
            score = model.writer(normalized(trace[-1]["output"][idx, pos]))
            mx.eval(score)
            if i:
                trials[str(depth)].append(monotonic() - t)
    return dict(rows=len(rows), length=length, seconds=trials)


def collect(model, tok, rows, guard, *, audit=False, check=False):
    parts = []
    errors = []
    start = monotonic()
    for i in range(0, len(rows), 16):
        guard()
        batch = rows[i : i + 16]
        part = capture(model, tok, batch, audit=audit)
        parts.append(part)
        if check and i < 64:
            errors.append(check_cache(model, tok, batch[0], part))
    out = {k: mx.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    mx.eval(out)
    if not mx.all(mx.stack([mx.isfinite(v).all() for v in out.values()])).item():
        raise ArithmeticError("nonfinite representation")
    return out, dict(seconds=monotonic() - start, rows=len(rows), cache=errors)
