"""One cached greedy decoder. Supplied interventions are explicit and review-only."""

from dataclasses import dataclass
from time import monotonic
import math

import mlx.core as mx

from cahokia.compute.decimal import DecimalReturn
from cahokia.data.tokenizer import CONTROLS

from .config import CALL, TURN
from .execution import Call, Clock, execute
from .tokenizer import prompt_ids


@dataclass(frozen=True)
class Response:
    condition: str
    text: str
    tokens: tuple
    stop: str
    control: int | None
    first: int
    marker_probability: float
    marker_margin: float
    turn_probability: float
    execution: Call | None
    seconds: float


def generate(
    model,
    tokenizer,
    engine,
    prompt,
    *,
    depth=2,
    clock=Clock(),
    limit=64,
    dtype=mx.bfloat16,
    guard=None,
):
    return decode(
        model,
        tokenizer,
        engine,
        prompt,
        depth,
        clock,
        limit,
        dtype,
        "autonomous",
        None,
        "native",
        guard,
    )


def intervention(
    model,
    tokenizer,
    engine,
    event,
    condition,
    *,
    depth=2,
    limit=16,
    dtype=mx.bfloat16,
    other=None,
    message="native",
    guard=None,
):
    """Supply either an action or an independently verified result. No answer input."""
    from .batch import verify_event

    if condition not in ("autonomous", "marker", "verified", "swapped", "opposite", "missing"):
        raise ValueError("unknown intervention")
    if event.supplied and condition in ("autonomous", "marker"):
        raise ValueError("echo is a supplied-return task")
    if condition != "autonomous" and not event.program:
        raise ValueError("no reference computation")
    payload = None
    if condition in ("verified", "swapped", "opposite", "missing"):
        payload = verify_event(engine, event)
        if condition in ("swapped", "opposite"):
            if (
                other is None
                or other.root != event.root
                or other.clock != event.clock
                or other.text != event.text
            ):
                raise ValueError("contrast changes exogenous context")
            alt = verify_event(engine, other)
            if (
                alt is None
                or alt.features()[32:] != payload.features()[32:]
                or payload.value == alt.value
                or (condition == "swapped" and (alt.value < 0) != (payload.value < 0))
                or (condition == "opposite" and alt.value != -payload.value)
            ):
                raise ValueError("uncontrolled numerical substitution")
            payload = alt
        if condition == "missing":
            payload = DecimalReturn("unavailable")
    return decode(
        model,
        tokenizer,
        engine,
        event.text,
        depth,
        event.clock,
        limit,
        dtype,
        condition,
        payload,
        message,
        guard,
    )


def decode(
    model, tokenizer, engine, prompt, depth, clock, limit, dtype, condition, payload, message, guard
):
    if not isinstance(prompt, str) or len(prompt) > 65536 or type(limit) is not int or limit < 1:
        raise ValueError("invalid generation request")
    if (condition in ("autonomous", "marker")) != (payload is None):
        raise ValueError("incompatible decoder payload")
    started = monotonic()
    prefix = prompt_ids(tokenizer, prompt)
    cache = model.new_cache(depth, len(prefix) + limit + 1)
    options = dict(cache=cache, dtype=dtype, message_mode=message)

    def feed(tokens, **kwargs):
        if guard is not None:
            guard()
        output = model.forward(mx.array([tokens]), depth, **options, **kwargs)
        return model.logits(output.hidden[0, -1]).astype(mx.float32)

    def greedy(logits):
        # Never suppress forbidden controls or constrain numerical tokens.
        token = mx.where(mx.all(mx.isfinite(logits)), mx.argmax(logits).astype(mx.int32), -1).item()
        if token < 0:
            raise ArithmeticError("nonfinite generation logits")
        return token

    logits = feed(prefix, clock=mx.array([clock.features()]))
    probabilities = mx.softmax(logits)
    margin = logits[CALL] - mx.maximum(mx.max(logits[:CALL]), mx.max(logits[CALL + 1 :]))
    p_call, p_turn, delta = mx.stack([probabilities[CALL], probabilities[TURN], margin]).tolist()
    first = greedy(logits)
    selected = None
    if (first == CALL and condition == "autonomous") or condition == "marker":

        def dispatch(scores):
            nonlocal selected
            selected = execute(engine, prompt, scores[0].tolist())
            return mx.array([selected.result.features()])

        logits = feed([CALL], positions=mx.array([0]), execute=dispatch)
    elif payload is not None:
        logits = feed([CALL], positions=mx.array([0]), returns=mx.array([payload.features()]))

    answer = []
    stop = "length"
    control = None
    for i in range(limit):
        token = greedy(logits)
        if token < len(CONTROLS):
            stop = "turn" if token == TURN else "invalid"
            control = token
            break
        answer.append(token)
        if i + 1 < limit:
            logits = feed([token])
    text = tokenizer.decode(answer, skip_special_tokens=False)
    return Response(
        condition,
        text,
        tuple(answer),
        stop,
        control,
        first,
        p_call,
        delta,
        p_turn,
        selected,
        monotonic() - started,
    )


def likelihoods(model, tokenizer, events, results, depth, dtype, *, message="native"):
    """Teacher-forced likelihoods, ranks and termination at a supplied marker."""
    from .tokenizer import answer_ids
    from .config import PAD

    prefix = prompt_ids(tokenizer, events[0].text) + [CALL]
    targets = [answer_ids(tokenizer, event.answer) for event in events]
    n = len(targets)
    if len(results) != n or any(
        e.text != events[0].text or e.clock != events[0].clock for e in events
    ):
        raise ValueError("likelihoods require identical contexts")
    maximum = max(map(len, targets))
    y = mx.array([ids + [PAD] * (maximum - len(ids)) for ids in targets])
    x = mx.concatenate([mx.array([prefix] * n), y[:, :-1]], axis=1)
    out = model.forward(
        x,
        depth,
        dtype=dtype,
        positions=mx.full((n,), len(prefix) - 1, mx.int32),
        returns=mx.array([r.features() for r in results]),
        clock=mx.array([e.clock.features() for e in events]),
        message_mode=message,
    )
    if not mx.array_equal(out.writer, mx.broadcast_to(out.writer[:1], out.writer.shape)).item():
        # Numerically equivalent prefix rows may use different matrix tiles.
        error = mx.max(mx.abs(out.writer - out.writer[:1])).item()
        if not error <= (1.0e-4 if dtype == mx.float32 else 0.1):
            raise ArithmeticError("writer changed across numerical interventions")
    logits = model.logits(out.hidden[:, len(prefix) - 1 :]).astype(mx.float32)
    picked = mx.take_along_axis(logits, y[..., None], axis=-1)
    rank = 1 + mx.sum((logits > picked).astype(mx.int32), axis=-1)
    nll = mx.fast.cross_entropy(logits, y)
    mx.eval(nll, rank)
    measured = []
    for ids, loss, r in zip(targets, nll.tolist(), rank.tolist(), strict=True):
        values = loss[: len(ids)]
        if not all(math.isfinite(x) for x in values):
            raise ArithmeticError("nonfinite teacher-forced loss")
        measured.append(dict(sequence_nll=sum(values), nll=values, ranks=r[: len(ids)]))
    return measured
