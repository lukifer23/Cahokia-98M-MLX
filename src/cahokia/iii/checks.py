"""Short production forward checks. No weight update or campaign artifacts."""

import fcntl
from contextlib import contextmanager

from cahokia.campaign import artifact_home, ledger_report

from .config import ASSISTANT, CALL, DEPTHS, DIGITS, DOC, MINUS, TURN, USER


@contextmanager
def cpu_check():
    """Keep engineering checks off Metal and refuse concurrent campaign work."""
    home = artifact_home()
    home.mkdir(parents=True, exist_ok=True)
    with (home / "compute.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if ledger_report()["open_session"] is not None:
            raise RuntimeError("campaign ledger still open")
        import mlx.core as mx

        with mx.stream(mx.cpu):
            yield


def relative_error(a, b):
    import mlx.core as mx

    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.linalg.norm(a - b) / mx.maximum(mx.linalg.norm(a), 1.0e-12)).item()


def check_forward(model, dtype, tolerance):
    """Compare sequential, tiled, teacher forced and cached paths at the live dimensions."""
    import mlx.core as mx
    from cahokia.compute.decimal import DecimalEngine, DecimalReturn

    engine = DecimalEngine()
    result = engine.run(((2, 0, 1),), (-79, 1))
    if result.value != -78:
        raise ArithmeticError("unexpected verification result")
    payload = mx.array([result.features()])
    unavailable = mx.array([DecimalReturn("unavailable").features()])
    tokens = mx.array([[DOC, USER, 54, 31, 55, ASSISTANT, CALL, MINUS, DIGITS[7], DIGITS[8], TURN]])
    pos = mx.array([6])
    clk = mx.arange(16, dtype=mx.float32)[None] / 16
    observations = {}
    previous_writer = None
    for depth in DEPTHS:
        values = dict(dtype=dtype, positions=pos, returns=payload, clock=clk)
        full = model.forward(tokens, depth, **values)
        ref = model.forward(tokens, depth, reference=True, **values)
        cache = model.new_cache(depth, tokens.shape[1])
        prefix = model.forward(tokens[:, :6], depth, cache=cache, clock=clk, dtype=dtype)
        call = model.forward(
            tokens[:, 6:7],
            depth,
            cache=cache,
            positions=mx.array([0]),
            returns=payload,
            dtype=dtype,
        )
        parts = [call]
        for j in range(7, tokens.shape[1]):
            parts.append(model.forward(tokens[:, j : j + 1], depth, cache=cache, dtype=dtype))
        cached = mx.concatenate([prefix.hidden] + [p.hidden for p in parts], 1)
        active = mx.concatenate([p.active for p in parts], 1)
        if (
            active.tolist() != [[True, True, True, True, False]]
            or full.active[:, :6].any().item()
            or not mx.array_equal(active, full.active[:, 6:]).item()
        ):
            raise ArithmeticError("cached readout progress mismatch")
        no_result = model.forward(
            tokens, depth, dtype=dtype, positions=pos, returns=unavailable, clock=clk
        )
        if (
            no_result.active.any().item()
            or not mx.array_equal(full.writer, no_result.writer).item()
        ):
            raise ArithmeticError("invalid return gating or writer leakage")
        if previous_writer is not None and not mx.array_equal(previous_writer, full.writer).item():
            raise ArithmeticError("writer changed across fixed-prefix invocation counts")
        previous_writer = full.writer
        logits = model.logits(full.hidden)
        if not mx.isfinite(logits).all().item():
            raise ArithmeticError("nonfinite decoder output")

        def error(a, b):
            return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()

        row = dict(
            cached=error(full.hidden, cached),
            sequential=error(full.hidden, ref.hidden),
            writer=error(full.writer, call.writer),
            prefix=error(full.hidden[:, :6], no_result.hidden[:, :6]),
            selector=error(full.places[:, 6:], mx.concatenate([p.places for p in parts], 1)),
        )
        if row["prefix"] != 0 or not all(v <= tolerance for v in row.values()):
            raise ArithmeticError(f"depth {depth} consistency failed {row}")
        for name, a, b in (
            ("hidden_relative", full.hidden, cached),
            ("writer_relative", full.writer, call.writer),
        ):
            row[name] = relative_error(a, b)
            if not row[name] < 0.05:
                raise ArithmeticError(f"excess relative error at depth {depth}")
        observations[str(depth)] = row
    return observations


def cpu_model(config):
    with cpu_check():
        import mlx.core as mx
        from .model import CahokiaIII

        model = CahokiaIII(config)
        return dict(
            device="cpu",
            dtype="float32",
            config=config.identity,
            model=config.model.summary(),
            max_abs=check_forward(model, mx.float32, 1e-4),
        )
