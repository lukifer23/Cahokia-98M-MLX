"""Verified references, compact presentation records and causally shifted loss masks."""

from collections import Counter
from dataclasses import dataclass
import numpy as np

from cahokia.compute.decimal import DecimalReturn
from cahokia.compute.program import INITIAL, validate
from cahokia.data.tokenizer import encode_text
from cahokia.iii.config import CALL, TURN, PAD, SIGN, END
from cahokia.iii.execution import Clock

from .features import Request, request, prompt_inputs, clock_nodes
from .spans import Span, Extraction
from .worlds import Case, Retry, calculate


@dataclass(frozen=True, slots=True)
class Example:
    request: Request
    answer: tuple[int, ...]
    result: DecimalReturn | None
    program: tuple
    supplied: bool
    direct: int
    entities: tuple
    relation: tuple
    changed: bool
    family: str
    # Optional half-open token spans for training-only fact-name attention targets.
    names: tuple = ()

    @property
    def length(self):
        return len(self.request.tokens) + int(self.result is not None) + len(self.answer) - 1

    @property
    def places(self):
        if self.result is None or self.result.status != "ok":
            return ()
        value = self.result.value
        return (*([SIGN] if value < 0 else []), *reversed(range(len(str(abs(value))))), END)

    def record(self):
        q = self.request
        return [
            q.tokens,
            [[s.start, s.end, s.value, s.token_start, s.token_end] for s in q.extraction.spans],
            [q.clock.utc, q.clock.elapsed],
            self.answer,
            None
            if self.result is None
            else [
                self.result.status,
                self.result.value,
                self.result.opcode,
                self.result.trace,
                self.result.fuel,
            ],
            self.program,
            self.supplied,
            self.direct,
            self.entities,
            self.relation,
            self.changed,
            self.family,
            q.extraction.status,
            q.extraction.reason,
        ] + ([self.names] if self.names else [])

    @classmethod
    def restore(cls, row):
        (
            ids,
            spans,
            clock,
            answer,
            result,
            program,
            supplied,
            direct,
            entities,
            relation,
            changed,
            family,
            status,
            reason,
            *extra,
        ) = row
        if len(extra) > 1:
            raise ValueError("unrecognized event metadata")
        found = Extraction(status, tuple(Span(i, *s) for i, s in enumerate(spans)), reason)
        q = Request(tuple(ids), found, Clock(*clock))
        ret = None if result is None else DecimalReturn(*result[:3], tuple(result[3]), result[4])
        return cls(
            q,
            tuple(answer),
            ret,
            tuple(map(tuple, program)),
            supplied,
            direct,
            tuple(entities),
            tuple(relation),
            changed,
            family,
            tuple(map(tuple, extra[0])) if extra else (),
        )


def check_tape(program, values):
    if not validate(program, values):
        raise ValueError("invalid teaching program")
    bank = list(values) + [None] * (32 - len(values)) + list(INITIAL)
    trace = []
    for t, (op, a, b) in enumerate(program):
        if op == 1 and b != 32:
            raise ValueError("non-canonical unary right")
        x = bank[a] if op == 1 else calculate(op, bank[a], bank[b])
        if not -(2**31) <= x < 2**31:
            raise Retry("intermediate overflow")
        bank[32 + t] = x
        trace.append(x)
    return tuple(trace)


def encode(case: Case, tokenizer, engine, limit):
    q = request(tokenizer, case.text, case.clock)
    if (
        q.extraction.status == "unsupported"
        or q.extraction.values != case.values
        or len(case.entities) != len(case.values)
    ):
        raise ValueError(("IV occurrence identity", case.family, q.extraction.reason))
    if case.supplied and (case.family != "reading" or q.extraction.values or not case.tape):
        raise ValueError("unapproved supplied result")
    labels = tuple(encode_text(tokenizer, case.answer)) + (TURN,)
    result = None
    if case.tape:
        values = case.supplied or case.values
        trace = check_tape(case.tape, values)
        result = engine.run(case.tape, values)
        if (
            result.status != "ok"
            or result.trace != trace
            or str(result.value) != case.answer
            or result.fuel <= 0
        ):
            raise ArithmeticError("execution or independent task mismatch")
    elif case.direct >= 0:
        if case.answer != str(q.extraction.values[case.direct]):
            raise ValueError("wrong direct source")
    elif case.answer != "unknown":
        raise ValueError("unproved direct label")
    item = Example(
        q,
        labels,
        result,
        case.tape if case.required else (),
        bool(case.supplied),
        case.direct,
        case.entities,
        case.relation,
        case.changed,
        case.family,
    )
    if result is not None and len(item.places) != len(labels):
        raise ValueError("reader labels")
    if item.length > limit:
        raise Retry("length")
    return item


def assistant(q, reply):
    if not reply or reply[-1] != TURN or CALL in reply:
        raise ValueError("invalid instruction transcript")
    return Example(q, tuple(reply), None, (), False, -1, (), (), False, "instruction")


def role_labels(row):
    """Null predecessor is 32. Unobserved roles have no loss."""
    originals = {}
    current = {}
    previous = []
    for j, entity in enumerate(row.entities):
        previous.append(current.get(entity, 32))
        originals.setdefault(entity, j)
        current[entity] = j
    return previous, [
        (int(originals[e] == j), int(current[e] == j)) for j, e in enumerate(row.entities)
    ]


TERMS = (
    "route",
    "answer",
    "action",
    "halt",
    "place",
    "same",
    "previous",
    "version",
    "role",
    "order",
    "improve",
)
WEIGHTS = (1.0, 1.0, 1.0, 1.0, 0.25, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
AUX = ("prefix_action", "prefix_halt", "compatibility")


def supervision(rows, context, *, depth=2):
    """Build CPU labels and masks on one update before slicing into microbatches."""
    b = len(rows)
    answer_width = 12 if all(r.family != "instruction" for r in rows) else context
    if not b or context not in (128, 256, 512, 1024):
        raise ValueError("wrong structured geometry")
    x = np.full((b, context), PAD, np.int32)
    answer = np.full((b, answer_width), -1, np.int32)
    positions = np.zeros_like(answer)
    place = np.full_like(answer, -1)
    route = np.full(b, -1, np.int32)
    tape = np.zeros((b, 8, 3), np.int32)
    writes = np.zeros((b, 8), np.bool_)
    halt = np.full((b, 8), -1, np.int32)
    payload = np.zeros((b, 48), np.float32)
    same = np.full((b, 32, 32), -1, np.int32)
    pred = np.full((b, 32), -1, np.int32)
    version = np.full((b, 32, 2), -1, np.int32)
    roles = np.full((b, 3), -1, np.int32)
    changed = np.zeros(b, np.bool_)
    order = np.full((b, 35, 35), -1, np.int32)
    for i, r in enumerate(rows):
        if r.length > context or len(r.answer) > answer_width or r.answer[-1] != TURN:
            raise ValueError("uncapped teacher answer")
        q = r.request
        result = r.result is not None
        start = q.decision + int(result)
        ids = (*q.tokens, *((CALL,) if result else ()), *r.answer)
        x[i, : r.length] = ids[:-1]
        if x[i, q.decision + 1 : q.decision + 2].tolist() == [CALL] and not result:
            raise ValueError("false marker")
        if result and x[i, start] != CALL:
            raise ValueError("missing actual marker")
        # Natural Q&A has no program annotation. Teach no-call only when the
        # prompt has no numerical operands and extraction was conclusive.
        if not r.supplied and (r.family != "instruction" or q.extraction.status == "empty"):
            route[i] = int(result)
        n = len(r.answer)
        answer[i, :n] = r.answer
        positions[i, :n] = np.arange(start, start + n)
        if result:
            if r.result.status == "ok":
                place[i, :n] = r.places
            elif (
                not r.supplied
                or r.result.status not in ("invalid", "unavailable")
                or r.result.value is not None
                or r.program
                or r.direct >= 0
            ):
                raise ValueError("invalid unavailable-return supervision")
            payload[i] = r.result.features()
        if r.program:
            k = len(r.program)
            if k > 8 or not result or r.supplied:
                raise ValueError("invalid tape supervision")
            tape[i, :k] = r.program
            writes[i, :k] = True
            halt[i, 1:k] = 0
            if k < 8:
                halt[i, k] = 1
            _, a, c = r.program[0]
            if a < 32:
                roles[i, 1] = a
            if c < 32 and r.program[0][0] != 1:
                roles[i, 2] = c
        if r.direct >= 0:
            roles[i, 0] = r.direct
        changed[i] = bool(r.changed and depth >= 2 and (roles[i] >= 0).any())
        previous, versions = role_labels(r)
        for j, entity in enumerate(r.entities):
            if entity >= 50:
                continue
            pred[i, j] = previous[j]
            version[i, j] = versions[j]
            for earlier in range(j):
                if r.entities[earlier] < 50:
                    same[i, j, earlier] = int(r.entities[earlier] == entity)
        if r.relation:
            a, c = r.relation
            numbers = (
                *q.extraction.values,
                *([None] * (32 - len(q.extraction.values))),
                *clock_nodes(q.clock),
            )
            u, v = numbers[a], numbers[c]
            key = 3 if u is None or v is None else 1 + int(u > v) - int(u < v)
            order[i, a, c] = key
            order[i, c, a] = key if key == 3 else 2 - key
    data = dict(
        x=x,
        prompt=prompt_inputs([r.request for r in rows]),
        answer=answer,
        positions=positions,
        route=route,
        place=place,
        tape=tape,
        writes=writes,
        halt=halt,
        payload=payload,
        same=same,
        previous=pred,
        version=version,
        role=roles,
        order=order,
        improve=changed,
    )
    counts = Counter(
        {
            k: int((data[k] >= 0).sum())
            for k in (
                "route",
                "answer",
                "place",
                "halt",
                "same",
                "previous",
                "version",
                "role",
                "order",
            )
        }
    )
    counts.update(
        action=int(writes.sum()),
        improve=int(changed.sum()),
        calls=int((route == 1).sum()),
        supplied=sum(r.supplied for r in rows),
        presentations=b,
        eighth=int(writes[:, 7].sum()),
    )
    return data, counts


def divide(batch, micro):
    n = batch["x"].shape[0]
    if not 0 < micro <= n or n % micro:
        raise ValueError("uneven microbatches")
    for i in range(0, n, micro):
        yield {
            k: (
                {kk: w[i : i + micro] for kk, w in v.items()}
                if isinstance(v, dict)
                else v[i : i + micro]
            )
            for k, v in batch.items()
        }
