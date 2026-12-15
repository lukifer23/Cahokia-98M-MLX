"""Transfer of a local gradient direction. No fitted predictor or intervention in inference."""

from collections import defaultdict
from statistics import fmean

from cahokia.compute.program import decode
from cahokia.iii.artifacts import sign
from cahokia.iii.config import CALL, fingerprint
from cahokia.iii.protocol import intervals
from scripts.iii_foundation.binding import panel
from scripts.iii_foundation.curriculum import matched_batches
from scripts.iii_pair.window import trial, outcome
from .pointer import cached_states, initial, keys, VERSION

CONDITIONS = ("familiar", "names", "range", "wording")


def contrasts(cfg, tok, engine):
    for row in trial()["order"]:
        if row["stream"] != "event":
            continue
        batch = matched_batches(cfg, tok, engine, row["index"])[1]
        if batch.identity != row["work"][1]:
            raise ValueError("wrong comparison events")
        for i in range(0, len(batch.examples), 4):
            first, last = [ex.event for ex in batch.examples[i + 1 : i + 4 : 2]]
            if first.family == "action" and first.program[0][0] == last.program[0][0] == 3:
                yield "practice", first.root, [(first, last)]
    for name, p in panel(cfg, tok, engine):
        if name in CONDITIONS:
            yield name, p.identity, [(p.events[1], p.events[3]), (p.events[5], p.events[7])]


def scope(cfg, tok, engine):
    ids = defaultdict(list)
    for key, digest, _ in contrasts(cfg, tok, engine):
        ids[key].append(digest)
    if set(ids) != {"practice", *CONDITIONS} or any(
        len(set(xs)) != 64 or len(xs) != 64 for xs in ids.values()
    ):
        raise ValueError("missing directional contrasts")
    return dict(
        policy="iii-literal-transfer-v1",
        reference=outcome("pointer")["result"],
        roots={k: fingerprint(xs) for k, xs in ids.items()},
        depth=2,
        updates=0,
        seed=int(fingerprint([VERSION, cfg.seed])[:8], 16),
        presentations=64 * (2 + 4 * len(CONDITIONS)),
    )


def run(model, tok, engine, binding, expected, guard):
    from cahokia.iii.checks import relative_error
    from cahokia.iii.model import norm
    import mlx.core as mx

    if scope(model.config, tok, engine) != expected:
        raise ValueError("unexpected geometry scope")
    params = initial(model.config.model.width, expected["seed"])
    gaps = defaultdict(list)
    features = defaultdict(list)
    for key, digest, group in contrasts(model.config, tok, engine):
        xs = []
        for pair in group:
            changes = []
            bank = []
            for event in pair:
                guard()
                prefix, pos, clock, states, h, raw = cached_states(model, tok, event)
                q = norm(h.astype(mx.float32))[0]
                k = keys(params, states)[0]
                _, a, b = event.program[0]
                if {a, b} != {0, 1}:
                    raise ArithmeticError("not a two-literal address")
                changes.append(q if a == 0 else -q)
                bank.append(k[0] - k[1])
                # Full sequence uses the identical prompt and marker, without gold suffix.
                if key == "familiar":
                    trace = []
                    full = model.forward(
                        mx.array([prefix + [CALL]]),
                        2,
                        clock=clock,
                        trace=trace,
                        positions=mx.array([len(prefix)]),
                        returns=mx.zeros((1, 48)),
                    ).writer
                    first = trace[0]["output"].astype(mx.float32)
                    gaps["literal"].append(
                        relative_error(first[:, mx.array(pos)], states.astype(mx.float32))
                    )
                    gaps["marker"].append(relative_error(first[:, -1], h.astype(mx.float32)))
                    gaps["writer"].append(relative_error(full, raw))
                    gaps["max_score"].append(mx.max(mx.abs(raw - full)).item())
                    gaps["changed_tape"].append(
                        decode(full[0].tolist(), 2) != decode(raw[0].tolist(), 2)
                    )
            if (
                not mx.array_equal(*bank).item()
                or pair[0].program[0][1:] == pair[1].program[0][1:]
            ):
                raise ValueError("query order or literal content drift")
            dq = changes[0] + changes[1]
            xs.append((dq, bank[0]))
        features[key].append(xs)

    # A normalized signed query difference per display, with no row used for both roles.
    def normalize(v):
        stacked = mx.stack(v)
        lengths = mx.linalg.norm(stacked, axis=-1, keepdims=True)
        if not mx.all(lengths > 0).item():
            raise ArithmeticError("degenerate tangent")
        return stacked / lengths

    def get(name):
        q, k = zip(*(p for row in features[name] for p in row), strict=True)
        return normalize(q), normalize(k)

    train_q, train_k = get("practice")
    observations = {}
    for key in CONDITIONS:
        guard()
        q, k = get(key)
        writer = q @ train_q.T
        pointer = writer * (k @ train_k.T)
        observations[key] = {}
        for name, values in (
            ("writer", writer),
            ("pointer", pointer),
            ("difference", pointer - writer),
        ):
            # Condition on this fixed set of practice roots, pair the two test displays.
            alignment = mx.mean(values.reshape(64, 2, 64), axis=(1, 2)).tolist()
            observations[key][name] = dict(
                intervals(alignment, key + "/" + name), positive=sum(x > 0 for x in alignment)
            )
    return sign(
        dict(
            binding=binding,
            scope=expected,
            geometry=observations,
            cache={k: dict(n=len(v), maximum=max(v), mean=fmean(v)) for k, v in gaps.items()},
        )
    )
