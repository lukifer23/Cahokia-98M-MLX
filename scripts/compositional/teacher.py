"""III.3 teacher interface. The decoder and all registered historical encoders are unchanged."""

from collections import Counter
from dataclasses import replace

from cahokia.compute.program import decode, validate
from cahokia.iii import batch as v1
from cahokia.iii.config import (
    ADDRESSES,
    CALL,
    DIGITS,
    END,
    FIELDS,
    OPS,
    PAD,
    PLACES,
    RETURN_SIZE,
    SIGN,
    SLOTS,
    TURN,
)
from cahokia.iii.state import Progress as Previous
from cahokia.iii.tokenizer import answer_ids, prompt_ids


def fields_for(program):
    if len(program) > SLOTS:
        raise ValueError("more writes than the bounded executor")
    for instruction in program:
        if (
            not isinstance(instruction, tuple)
            or len(instruction) != 3
            or any(type(k) is not int for k in instruction)
            or not 1 <= instruction[0] < OPS
            or any(not 0 <= k < ADDRESSES for k in instruction[1:])
        ):
            raise ValueError("invalid teacher instruction")
    if len(program) < SLOTS:
        return v1.fields_for(program)
    return [(op, a, b if op != 1 else -1) for op, a, b in program]


def encode(event, tokenizer, engine, length):
    if len(event.program) > SLOTS:
        raise ValueError("teacher exceeds capacity")
    if len(event.program) < SLOTS or not event.required:
        return v1.encode(event, tokenizer, engine, length)
    # Only the new, full-width required rows reach here. Reuse the same prompt, return
    # and label primitives. No fabricated program or truncated execution is needed.
    result = v1.verify_event(engine, event)
    prefix = prompt_ids(tokenizer, event.text)
    answer = answer_ids(tokenizer, event.answer)
    marker = len(prefix)
    sequence = prefix + [CALL] + answer
    n = len(sequence) - 1
    if n > length:
        raise v1.RejectGroup("length")
    digits = len(str(abs(result.value)))
    active = ([SIGN] if result.value < 0 else []) + list(range(digits - 1, -1, -1)) + [END]
    if len(active) != len(answer) or not 1 <= digits <= PLACES:
        raise ValueError("numerical label mismatch")
    pad = [PAD] * (length - n)
    return v1.Example(
        event,
        sequence[:-1] + pad,
        sequence[1:] + pad,
        [marker - 1 <= i < n for i in range(length)],
        [-1] * marker + active + [-1] * (length - n),
        marker,
        marker - 1,
        result.features(),
        fields_for(event.program),
    )


class Batch(v1.Batch):
    def exposure(self):
        result = super().exposure()
        full = sum(e.event.required and len(e.event.program) == SLOTS for e in self.examples)
        if full:
            result[f"bounded/{self.depth}"] = full
        validate_counts(result)
        return result


def validate_counts(counts):
    """writer/d/0 counts only *supervised* halts, never implicit ends."""
    c = Counter(counts)
    ends = sum(c[f"op/{SLOTS - 1}/{op}"] for op in range(1, OPS))
    fields = sum(v for k, v in c.items() if k.startswith(("op/", "address/")))
    if (
        fields != c["fields"]
        or ends != sum(c[f"bounded/{d}"] for d in (1, 2, 3))
        or sum(c[f"op/{j}/0"] for j in range(SLOTS)) + ends != c["calls"]
    ):
        raise ValueError("incomplete instruction, address or termination exposure")
    for d in (1, 2, 3):
        if c[f"writer/{d}/0"] + c[f"bounded/{d}"] != c[f"route/{d}/call"]:
            raise ValueError("missing halt or bounded ending at a recurrent depth")


def endings(counts):
    """View for the legacy coverage check only. Never saved or supplied to the objective."""
    validate_counts(counts)
    return {
        f"writer/{d}/0": counts[f"bounded/{d}"] for d in (1, 2, 3) if counts.get(f"bounded/{d}")
    }


def check_period(stage, counts):
    logical = Counter(counts)
    logical.update(endings(counts))
    v1.check_period(stage, logical)


class Progress(Previous):
    """Adapt the period check only at the boundary where the temporary cell is discarded."""

    def __eq__(self, other):
        return isinstance(other, Previous) and vars(self) == vars(other)

    def applied(self, config, total, receipt):
        if receipt["stream"] == "event":
            validate_counts(receipt["exposure"])
            next_event = self.cursor.event_steps - self.cursor.start_event + 1
            if next_event % v1.period(config) == 0:
                cell = Counter(self.period_exposure)
                cell.update(endings(cell + Counter(receipt["exposure"])))
                # The inherited transition checks one logical ending per call and then
                # clears the cell. The receipt and cumulative counts keep actual labels.
                result = Previous.applied(
                    replace(self, period_exposure=dict(cell)), config, total, receipt
                )
                if result.period_exposure:
                    raise ArithmeticError("end-of-period view escaped validation")
                return result
        return super().applied(config, total, receipt)


def roundtrip(fields, inputs):
    """Check label reachability with the real bounded decoder. Never a model score."""
    rows = []
    for op, a, b in fields:
        logits = [0.0] * FIELDS
        if op >= 0:
            logits[op] = 1.0
        for field, offset in ((a, OPS), (b, OPS + ADDRESSES)):
            if field >= 0:
                logits[field + offset] = 1.0
        rows.append(logits)
    return decode(rows, len(inputs))


def audit_example(ex, tok, engine, length):
    e = ex.event
    xs = v1.operands(e)
    result = v1.verify_event(engine, e)
    prefix = prompt_ids(tok, e.text)
    labels = answer_ids(tok, e.answer)
    start = len(prefix) - 1 + int(bool(e.supplied))
    marker = len(prefix) if e.program else -1
    raw = prefix + ([CALL] if e.program else []) + labels
    n = len(raw) - 1
    fields = fields_for(e.program if e.required else ())
    payload = result.features() if result is not None else [0.0] * RETURN_SIZE
    roles = [-1] * length
    if result is not None:
        roles[marker:n] = [
            SIGN if c == "-" else len(e.answer) - 1 - i for i, c in enumerate(e.answer)
        ] + [END]
    if (
        n > length
        or ex.x != raw[:-1] + [PAD] * (length - n)
        or ex.y != raw[1:] + [PAD] * (length - n)
        or ex.mask != [start <= i < n for i in range(length)]
        or ex.decision != (-1 if e.supplied else start)
        or ex.position != marker
        or ex.y[n - 1] != TURN
        or ex.roles != roles
        or len(roles) != length
        or ex.payload != payload
        or ex.fields != fields
        or tok.decode(prefix[1:-2], skip_special_tokens=False) != e.text
        or (ex.y[start] == CALL) != e.required
    ):
        raise ValueError("incorrect shift, marker, mask, reader, halt or field")
    if e.required:
        if not validate(e.program, xs) or roundtrip(ex.fields, xs) != e.program:
            raise ValueError("unreachable program target")
        count = sum(2 + (op != 1) for op, a, b in e.program) + int(len(e.program) < SLOTS)
        if ex.counts["fields"] != count:
            raise ValueError("incorrect number of writer labels")
    elif ex.counts["fields"]:
        raise ValueError("unsolicited supervision")
    features = e.clock.features()
    if features[0] != float(e.clock.utc is not None) or features[5] != float(
        e.clock.elapsed is not None
    ):
        raise ValueError("wrong availability flags")
    # Digit runs on the causal prompt determine the selector's literal rows.
    ends = [
        i for i in range(1, len(prefix) - 2) if prefix[i] in DIGITS and prefix[i + 1] not in DIGITS
    ]
    if len(ends) != (0 if e.supplied else len(xs)):
        raise ValueError("tokenized literal count disagrees with the executor")
    return ends


def packed(cfg, batch, tok, engine):
    """Verify MLX microbatches, address endpoints, causal reader activity and denominators."""
    import mlx.core as mx
    from cahokia.iii.objectives import event_work
    from cahokia.iii.reader import progress
    from scripts.confluence.model import boundaries

    expected = [audit_example(e, tok, engine, cfg.training.event_length) for e in batch.examples]
    work = event_work(batch, cfg.training.event_microbatch)
    if len(work.batches) != 4 or len(expected) != 16 or work.counts != dict(batch.exposure()):
        raise ValueError("unmatched procedural geometry")
    denominators = [max(1, work.counts[k]) for k in ("assistant", "fields", "places")]
    for m, parts in enumerate(work.batches):
        x, y, mask, roles, pos, decision, payload, fields, clock, literals, denom = parts
        group = batch.examples[m * 4 : m * 4 + 4]
        marker = (mx.arange(x.shape[1])[None, :] == pos[:, None]) & (x == CALL)
        active = progress(x, marker, payload)[2]
        last = mx.array([len(prompt_ids(tok, e.event.text)) - 3 for e in group])
        _, positions = boundaries(x, last)
        mx.eval(parts, active, positions)
        labels = mx.array([e.fields for e in group])
        points = [list(filter(bool, row)) for row in positions.tolist()]
        if (
            x.shape != (4, 128)
            or denom.tolist() != denominators
            or points != expected[m * 4 : m * 4 + 4]
            or literals.tolist()
            != [len(v1.operands(e.event)) if e.event.required else 0 for e in group]
            or not mx.array_equal(active, roles >= 0).item()
            or not mx.array_equal(fields, labels).item()
            or not mx.array_equal(clock, mx.array([e.event.clock.features() for e in group])).item()
            or any(
                t.tolist() != [getattr(e, k) for e in group]
                for t, k in (
                    (x, "x"),
                    (y, "y"),
                    (mask, "mask"),
                    (roles, "roles"),
                    (payload, "payload"),
                    (pos, "position"),
                    (decision, "decision"),
                )
            )
        ):
            raise ArithmeticError("native packing, causal features, labels or denominator changed")
    return work.identity
