"""Prompt-only prefill, a single learned gate, one bounded dispatch and greedy generation."""

from collections import defaultdict
from dataclasses import dataclass, replace
import math
import time

import mlx.core as mx
from mlx.utils import tree_map

from cahokia.compute.decimal import DecimalReturn, DecimalEngine
from cahokia.data.tokenizer import CONTROLS, encode_text
from cahokia.iii.config import CALL, DOC, TURN

from .decoder import tape, decode, fields
from .features import request, prompt_inputs, outside
from .scoring import probability
from .objectives import conditional


@dataclass(frozen=True)
class Options:
    depth: int = 2
    temperature: float = 1.0
    threshold: float = 0.5
    max_new: int = 16
    carry: bool = True
    temporal: bool = True
    comparison: bool = True
    first: bool = False

    def __post_init__(self):
        if (
            type(self.depth) is not int
            or self.depth not in (1, 2, 3)
            or type(self.max_new) is not int
            or not 1 <= self.max_new <= 2048
            or not 0 <= self.threshold <= 1
            or not 0 < self.temperature < math.inf
        ):
            raise ValueError("invalid decoding controls")


@dataclass(frozen=True)
class Reply:
    extraction: str
    reason: str | None
    occurrences: int
    out_of_range: tuple
    logit: float
    probability: float
    called: bool
    source: str
    program: tuple
    execution: DecimalReturn | None
    tokens: tuple
    terminated: bool
    text: str
    seconds: float
    diagnostics: dict | None = None


def dispatch(engine, parsed, actions):
    program = tape(actions, len(parsed.values))
    if parsed.status != "ok":
        return program, DecimalReturn("unavailable")
    # The fixed no-import WASM module checks every instruction against host arithmetic.
    return program, engine.run(program, parsed.values)


def subset(cache, ids):
    index = mx.array(ids, mx.int32)

    def take(x):
        return x[index] if isinstance(x, mx.array) else x

    n = len(ids)
    saved = replace(
        cache,
        slots=tree_map(take, cache.slots),
        segment=take(cache.segment),
        signature=(cache.signature[0], n, *cache.signature[2:]),
    )
    saved.prompt = tree_map(take, cache.prompt)
    saved.memory = tree_map(take, cache.memory)
    return saved


def diagnostics(model, memory, marker, programs):
    """Optional evaluation after greedy selection. These labels cannot affect the reply."""
    forced = mx.array([[*p, *([(0, 0, 0)] * (8 - len(p)))] for p in programs], mx.int32)
    branch = decode(model, memory, marker, forced=forced)
    logits = branch["logits"]
    best = fields(mx.argmax(logits, -1).astype(mx.int32))
    p = mx.softmax(logits[:, 0], -1)
    masses = mx.concatenate(
        [p[:, :40].sum(-1, keepdims=True), p[:, 40:].reshape(len(programs), 6, -1).sum(-1)], -1
    )
    selected = mx.where(
        (branch["halt"] >= 0)[:, :, None] & (mx.arange(8) > 0)[None, :, None], 0, best
    )
    return [
        dict(forced=seq, op_mass=op)
        for seq, op in zip(selected.tolist(), masses.tolist(), strict=True)
    ]


def grounding(state):
    # These are predictions only. No gold relation is passed even to select a pair.
    m = state["memory"]
    aux = m["aux"]
    live = m["live"][:, :32, None]
    roles = mx.argmax(mx.where(live, aux["roles"][:, :, 2:], -1e9), axis=1)
    early = state["history"][0]
    first = mx.argmax(mx.where(live, early["roles"][:, :, 2:], -1e9), axis=1)
    assignment = (early["roles"][:, :, :2] >= 0).astype(mx.int32)
    previous = mx.argmax(early["previous"], axis=-1)
    classes = mx.argmax(early["order"], axis=-1)
    mx.eval(roles, first, assignment, previous, classes)
    return [
        dict(roles=r, first_roles=f, versions=a, previous=p, order=c)
        for r, f, a, p, c in zip(
            roles.tolist(),
            first.tolist(),
            assignment.tolist(),
            previous.tolist(),
            classes.tolist(),
            strict=True,
        )
    ]


class Runtime:
    def __init__(self, model, tokenizer, engine=None, tick=None):
        self.model = model
        self.tokenizer = tokenizer
        self.engine = engine if engine is not None else DecimalEngine()
        self.tick = tick

    def route_logits(self, questions, depth=2):
        """Prefill only on the calibration split with the actual serving path."""
        buckets = defaultdict(list)
        for i, q in enumerate(questions):
            buckets[len(q.tokens)].append(i)
        scores = [None] * len(questions)
        for width, group in buckets.items():
            size = max(1, min(32, 2048 // width))
            for j in range(0, len(group), size):
                if self.tick:
                    self.tick()
                indices = group[j : j + size]
                qs = [questions[i] for i in indices]
                x = mx.array([q.tokens for q in qs], mx.int32)
                event = self.model.event(x, depth, prompt=tree_map(mx.array, prompt_inputs(qs)))
                for i, value in zip(indices, event["memory"]["route"].tolist(), strict=True):
                    scores[i] = value
        return scores

    def answer(self, text, clock, options=Options()):
        q = request(self.tokenizer, text, clock)
        return self.generate([q], options)[0]

    def generate(self, questions, options=Options(), *, mode="auto", provided=None, teachers=None):
        """Group by exact length. Padding cannot change a cache position or an answer."""
        if mode not in ("auto", "marker", "verified", "swapped", "missing", "invalid"):
            raise ValueError("bad inference intervention")
        supplied = mode not in ("auto", "marker")
        if supplied != (provided is not None) or (
            provided is not None and len(provided) != len(questions)
        ):
            raise ValueError("mismatched return intervention")
        if teachers is not None and (len(teachers) != len(questions) or supplied):
            raise ValueError("teacher diagnostic outside writer")
        groups = defaultdict(list)
        for i, q in enumerate(questions):
            groups[len(q.tokens)].append(i)
        replies = [None] * len(questions)
        for length, indices in groups.items():
            batch = max(1, min(32, 2048 // length))
            for pos in range(0, len(indices), batch):
                if self.tick:
                    self.tick()
                keys = indices[pos : pos + batch]
                results = self._run(
                    [questions[k] for k in keys],
                    options,
                    mode,
                    None if provided is None else [provided[k] for k in keys],
                    None if teachers is None else [teachers[k] for k in keys],
                )
                for k, v in zip(keys, results, strict=True):
                    replies[k] = v
        return replies

    def _run(self, qs, options, mode, provided, teachers):
        start = time.monotonic()
        size = len(qs)
        model = self.model
        depth = options.depth
        tokens = mx.array([q.tokens for q in qs], mx.int32)
        cap = tokens.shape[1] + 1 + options.max_new
        cache = model.new_cache(depth, cap)
        data = tree_map(
            mx.array, prompt_inputs(qs, temporal=options.temporal, comparison=options.comparison)
        )
        flags = dict(carry=options.carry, comparison=options.comparison, first=options.first)
        state = model.event(tokens, depth, prompt=data, cache=cache, **flags)
        raw = state["memory"]["route"]
        mx.eval(raw, cache.slots, state["hidden"])
        logits = raw.tolist()
        probabilities = [probability(x, options.temperature) for x in logits]
        if not all(math.isfinite(x) for x in logits):
            raise ArithmeticError("nonfinite route")
        calls = [mode != "auto" or p >= options.threshold for p in probabilities]
        programs = [()] * size
        returned = [None] * size
        replies = [None] * size
        details = grounding(state) if teachers is not None else [None] * size
        for called in (False, True):
            keys = [i for i, x in enumerate(calls) if x == called]
            if not keys:
                continue
            local = subset(cache, keys)
            if called:
                marker = mx.full((len(keys), 1), CALL, mx.int32)
                if provided is None:

                    def execute(actions):
                        selected = actions.tolist()
                        for i, wire in zip(keys, selected, strict=True):
                            programs[i], returned[i] = dispatch(self.engine, qs[i].extraction, wire)
                        return mx.array([returned[i].features() for i in keys], mx.float32)

                    chosen = model.event(marker, depth, execute=execute, cache=local, **flags)
                else:
                    for i in keys:
                        returned[i] = provided[i]
                    payload = mx.array([provided[i].features() for i in keys], mx.float32)
                    chosen = model.event(marker, depth, returns=payload, cache=local, **flags)
                hidden = chosen["hidden"][:, -1]
            else:
                hidden = state["hidden"][mx.array(keys), -1]
            answers = self._tokens(hidden, local, depth, options.max_new, flags)
            if called and teachers is not None:
                info = diagnostics(
                    model, local.memory, chosen["writer"], [teachers[i] for i in keys]
                )
                for i, d in zip(keys, info, strict=True):
                    details[i].update(d)
            for i, ids in zip(keys, answers, strict=True):
                q = qs[i]
                done = ids[-1] == TURN
                content = ids[:-1] if done else ids
                replies[i] = Reply(
                    q.extraction.status,
                    q.extraction.reason,
                    len(q.extraction.spans),
                    outside(q.clock),
                    logits[i],
                    probabilities[i],
                    called,
                    mode,
                    programs[i],
                    returned[i],
                    tuple(ids),
                    done,
                    self.tokenizer.decode(content, skip_special_tokens=False),
                    0.0,
                    details[i],
                )
        elapsed = (time.monotonic() - start) / size
        return [replace(r, seconds=elapsed) for r in replies]

    def _tokens(self, hidden, cache, depth, limit, flags):
        live = [True] * hidden.shape[0]
        out = [[] for _ in live]
        for j in range(limit):
            predictions = conditional(self.model.logits(hidden))
            ids = mx.argmax(predictions, -1).astype(mx.int32)
            for i, v in enumerate(ids.tolist()):
                if live[i]:
                    out[i].append(v)
                    live[i] = v != TURN
            if not any(live) or j + 1 == limit:
                break
            if self.tick and j % 16 == 15:
                self.tick()
            hidden = self.model.event(ids[:, None], depth, cache=cache, **flags)["hidden"][:, -1]
        return out

    def complete(self, text, options=Options()):
        ids = [DOC, *encode_text(self.tokenizer, text)]
        cache = self.model.new_cache(options.depth, len(ids) + options.max_new)
        x = mx.array([ids])
        answer = []
        for i in range(options.max_new):
            if self.tick and i % 8 == 0:
                self.tick()
            logits = self.model(x, options.depth, last_only=True, cache=cache)[0, 0]
            columns = mx.arange(logits.shape[0])
            next_id = mx.argmax(
                mx.where((columns == DOC) | (columns >= len(CONTROLS)), logits, -mx.inf)
            ).item()
            if next_id == DOC:
                break
            answer.append(next_id)
            x = mx.array([[next_id]])
        return self.tokenizer.decode(answer, skip_special_tokens=False)
