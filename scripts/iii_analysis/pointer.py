"""An isolated, never-trained address residual and a local test of query sensitivity."""

from math import sqrt
from statistics import median
from time import monotonic

from cahokia.compute.integers import INTEGER, strict_literals
from cahokia.iii.artifacts import sign
from cahokia.iii.config import OPS, ADDRESSES, CALL, DIGITS, FIELDS, SLOTS, fingerprint
from cahokia.iii.protocol import intervals
from cahokia.iii.tokenizer import prompt_ids
from scripts.iii_foundation.binding import panel

RANK = 32
VERSION = "iii-literal-tangent-v1"


def ends(tok, text):
    """Absolute final digit indices in the user prefix, including its role token."""
    literals = strict_literals(text)
    prefix = prompt_ids(tok, text)
    encoded = tok.encode(text, add_special_tokens=False)
    if prefix[1:-2] != encoded.ids:
        raise ValueError("ambiguous user offset")
    lookup = {pair: j + 1 for j, pair in enumerate(encoded.offsets)}
    result = []
    for v, match in zip(literals, INTEGER.finditer(text), strict=True):
        start = match.end() - 1
        i = lookup.get((start, start + 1))
        if i is None or prefix[i] != DIGITS[abs(v) % 10]:
            raise ValueError("literal-end token mismatch")
        result.append(i)
    return result


def initial(width, seed):
    import mlx.core as mx

    return dict(
        keys=mx.random.normal((RANK, width), key=mx.random.key(seed)) / sqrt(width),
        roles=mx.zeros((2 * RANK, width)),
        slots=mx.zeros((SLOTS, 2, RANK)),
    )


def keys(params, states):
    from cahokia.iii.model import norm
    import mlx.core as mx

    return norm(states.astype(mx.float32)) @ params["keys"].T


def residual(params, projected, marker, base, count):
    """No effects on opcodes, padding, registers or implicit constants."""
    import mlx.core as mx
    from cahokia.iii.model import norm

    b, n, r = projected.shape
    if n > 32 or r != RANK or base.shape != (b, SLOTS, FIELDS) or count.shape != (b,):
        raise ValueError("wrong pointer layout")
    q = (norm(marker.astype(mx.float32)) @ params["roles"].T).reshape(b, 1, 2, RANK)
    scores = (
        (q + params["slots"]).reshape(b, SLOTS * 2, RANK) @ projected.swapaxes(1, 2)
    ) / sqrt(RANK)
    delta = mx.where(mx.arange(n) < count[:, None, None], scores, 0).reshape(b, SLOTS, 2, n)
    native = base[:, :, OPS:].reshape(b, SLOTS, 2, ADDRESSES)
    addresses = mx.concatenate((native[..., :n] + delta, native[..., n:]), axis=-1)
    return mx.concatenate((base[:, :, :OPS], addresses.reshape(b, SLOTS, -1)), axis=-1)


def scope(cfg, tok, engine):
    root_ids = [p.identity for name, p in panel(cfg, tok, engine) if name == "familiar"]
    if len(root_ids) != 64:
        raise ValueError("expected registered binding roots")
    return dict(
        policy=VERSION,
        roots=fingerprint(root_ids),
        presentations=256,
        depth=2,
        rank=RANK,
        seed=int(fingerprint([VERSION, cfg.seed])[:8], 16),
        updates=0,
    )


def cached_states(model, tok, event):
    """Gather from the unmodified first invocation before supplying any result."""
    import mlx.core as mx

    prefix = prompt_ids(tok, event.text)
    pos = ends(tok, event.text)
    if len(pos) != 2:
        raise ValueError("not the two-record contrast")
    trace = []
    cache = model.new_cache(2, len(prefix) + 1)
    clock = mx.array([event.clock.features()])
    model.forward(mx.array([prefix]), 2, cache=cache, clock=clock, trace=trace)
    contextual = trace[0]["output"][:, mx.array(pos)]
    trace = []
    marker_inputs = dict(positions=mx.array([0]), returns=mx.zeros((1, 48)))
    raw = model.forward(mx.array([[CALL]]), 2, cache=cache, trace=trace, **marker_inputs).writer
    h = trace[0]["output"][:, 0]
    return prefix, pos, clock, contextual, h, raw


def probe(model, tok, engine, context, expected, guard):
    """Compare signed query contrasts under display reversal. Never apply a gradient."""
    import mlx.core as mx
    from cahokia.iii.model import norm
    from cahokia.iii.objectives import field_losses
    from cahokia.iii.batch import fields_for

    if expected != scope(model.config, tok, engine):
        raise ValueError("unregistered probe")
    parameters = initial(model.config.model.width, expected["seed"])
    mx.eval(parameters)
    rows = []
    timings = []
    first = None
    for name, p in panel(model.config, tok, engine):
        if name != "familiar":
            continue
        queries = []
        literals = []
        scores = []
        for j in (1, 3, 5, 7):
            guard()
            event = p.events[j]
            prefix, pos, clock, contextual, h, raw = cached_states(model, tok, event)
            k = keys(parameters, contextual)
            counts = mx.array([2])
            revised = residual(parameters, k, h, raw, counts)
            mx.eval(k, h, raw, revised)
            if not (mx.array_equal(raw, revised) & mx.all(mx.isfinite(revised))).item():
                raise ArithmeticError("nonidentical writer initialization")
            if first is None:
                # Verify the actual label loss and initial gradients on the unmodified scores.
                targets = mx.array([fields_for(event.program)])

                def loss(params):
                    z = residual(params, keys(params, contextual), h, raw, counts)
                    return sum(x[0] for x in field_losses(z, targets, counts)) / 4

                grad = mx.grad(loss)(parameters)
                first = {n: mx.linalg.norm(x).item() for n, x in grad.items()}
                if not (first["keys"] == 0 and first["roles"] > 0 and first["slots"] > 0):
                    raise ArithmeticError("unexpected tangent at zero")
                # Full prefix and marker in a single pass versus separate cached calls.
                full = []
                model.forward(
                    mx.array([prefix + [CALL]]),
                    2,
                    clock=clock,
                    trace=full,
                    positions=mx.array([len(prefix)]),
                    returns=mx.zeros((1, 48)),
                )
                z = full[0]["output"]
                if not mx.array_equal(z[:, mx.array(pos)], contextual).item():
                    raise ArithmeticError("literal state changed with suffix")
                full_marker = mx.linalg.norm(
                    z[:, -1].astype(mx.float32) - h.astype(mx.float32)
                ).item()
                if not mx.isfinite(mx.array(full_marker)).item():
                    raise ArithmeticError("nonfinite marker difference")
            for _ in range(2):
                before = monotonic()
                mx.eval(residual(parameters, keys(parameters, contextual), h, raw, counts))
                timings.append(monotonic() - before)
            _, a, b = event.program[0]
            q = norm(h.astype(mx.float32))[0]
            signed = 1 if a < b else -1
            queries.append(q * signed)
            literals.append(k[0])
            w = raw[0, 0]
            scores.append(
                signed * ((w[OPS] - w[OPS + 1]) - (w[OPS + ADDRESSES] - w[OPS + ADDRESSES + 1]))
            )
        # Opposite queries in one display have the same literal ends. Both slots and
        # constant positional biases cancel out of this difference of log odds.
        if any(not mx.array_equal(literals[i], literals[i + 1]).item() for i in (0, 2)):
            raise ArithmeticError("future query contaminated the literal bank")

        def cosine(a, b):
            product = mx.linalg.norm(a) * mx.linalg.norm(b)
            if not product.item() > 0:
                raise ArithmeticError("unresolved contrast")
            return (mx.sum(a * b) / product).item()

        q0, q1 = [queries[i] + queries[i + 1] for i in (0, 2)]
        l0, l1 = [literals[i][0] - literals[i][1] for i in (0, 2)]
        marker = cosine(q0, q1)
        key = cosine(l0, l1)
        # Jacobian of the new role weight is proportional to outer(q, k0-k1).
        rows.append(
            dict(
                scenario=p.identity,
                writer=marker,
                projected_key=key,
                pointer=marker * key,
                logit_change=sum(scores).item() / 2,
                relative_move=(mx.linalg.norm(q0) + mx.linalg.norm(q1)).item()
                / (2 * sqrt(q0.size)),
            )
        )
    if fingerprint([r["scenario"] for r in rows]) != expected["roots"]:
        raise ValueError("changed familiar roots")
    summary = {k: intervals([r[k] for r in rows], k) for k in rows[0] if k != "scenario"}
    return sign(
        dict(
            binding=context,
            scope=expected,
            records=rows,
            summary=summary,
            leaves={k: v.size for k, v in parameters.items()},
            gradient=first,
            cache_marker_l2=full_marker,
            isolated_seconds=median(timings),
        )
    )
