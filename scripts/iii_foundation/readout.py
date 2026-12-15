"""Locate continuation errors on the frozen neutral echo pairs at Standard depth."""

from collections import Counter

from cahokia.iii.artifacts import sign
from cahokia.iii.batch import encode
from cahokia.iii.config import END, SIGN, fingerprint
from cahokia.iii.protocol import ROOTS, TOKENS, Review, scenario_plan

from .scoring import continuation


def pairs(config, tok, engine):
    review = Review()
    for i in range(ROOTS):
        plan = scenario_plan(config, tok, engine, review, "echo", i)
        first, mode, _ = plan.requests[0]
        second, swap, other = plan.requests[1]
        if (mode, swap) != ("verified", "swapped") or first != second or other == first:
            raise ValueError("changed registered contrast")
        a, b = [
            encode(plan.events[j], tok, engine, config.training.event_length)
            for j in (first, other)
        ]
        if (
            a.x[: a.position + 1] != b.x[: b.position + 1]
            or a.event.clock != b.event.clock
            or a.payload[32:] != b.payload[32:]
            or abs(int(a.event.answer) - int(b.event.answer)) != 1
        ):
            raise ValueError("uncontrolled numerical substitution")
        yield plan, a, b


def measure_echo(model, tok, engine, *, guard, binding):
    """Managed assessment only. Record ranks separately from free prefix survival."""
    import mlx.core as mx
    from cahokia.iii.inference import intervention

    if not callable(guard):
        raise ValueError("managed guard required")
    rows = []
    for plan, a, b in pairs(model.config, tok, engine):
        root = {}
        for mode, ex in (("verified", a), ("swapped", b)):
            guard()
            response = intervention(
                model,
                tok,
                engine,
                a.event,
                mode,
                depth=2,
                limit=TOKENS,
                other=b.event if mode == "swapped" else None,
                guard=guard,
            )
            # The teacher prefix is only constructed for scoring, after generation.
            guard()
            pos = ex.position
            n = sum(ex.mask)
            out = model.forward(
                mx.array([ex.x[: pos + n]]),
                2,
                dtype=mx.bfloat16,
                positions=mx.array([pos]),
                returns=mx.array([ex.payload]),
                clock=mx.array([ex.event.clock.features()]),
            )
            logits = model.logits(out.hidden[0, pos:]).astype(mx.float32)
            roles = out.places[0, pos:]
            if not (
                mx.all(out.active[0, pos:])
                & mx.all(mx.isfinite(logits))
                & mx.all(mx.isfinite(roles))
            ).item():
                raise ArithmeticError("bad selector evidence")

            def ranks(scores, labels):
                gold = mx.take_along_axis(scores, mx.array(labels)[:, None], axis=-1)
                return (1 + mx.sum((scores > gold).astype(mx.int32), axis=-1)).tolist()

            expected = ex.roles[pos : pos + n]
            a_rank = ranks(roles, expected)
            y_rank = ranks(logits, ex.y[pos : pos + n])
            forced = Counter()

            def probabilities(scores, labels):
                return (
                    mx.take_along_axis(mx.softmax(scores), mx.array(labels)[:, None], axis=-1)
                    .reshape(-1)
                    .tolist()
                )

            role_p = probabilities(roles, expected)
            token_p = probabilities(logits, ex.y[pos : pos + n])
            decisions = []
            for role, ar, yr, ap, yp in zip(
                expected, a_rank, y_rank, role_p, token_p, strict=True
            ):
                key = (
                    "sign" if role == SIGN else "turn" if role == END else f"remaining{role+1}"
                )
                forced[key] += 1
                forced[key + "/role_top"] += ar == 1
                forced[key + "/token_top"] += yr == 1
                forced[key + "/role_only"] += ar == 1 and yr > 1
                decisions.append(
                    dict(
                        role=key,
                        role_rank=ar,
                        token_rank=yr,
                        role_probability=ap,
                        token_probability=yp,
                    )
                )
            root[mode] = dict(
                free=dict(continuation(ex.event.answer, response.text, response.stop)),
                teacher=dict(forced),
                decisions=decisions,
                output=fingerprint([response.tokens, response.stop, response.control]),
            )
        rows.append(dict(scenario=plan.identity, **root))
    return sign(dict(protocol="iii-echo-position-v1", binding=binding, roots=rows))
