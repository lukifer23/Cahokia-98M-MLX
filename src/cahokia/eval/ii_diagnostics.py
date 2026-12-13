"""Checkpoint-only observations on real II prompts. Never imported by the trainer."""

from collections import Counter
from dataclasses import replace
from statistics import mean, median

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import Execution, decode, literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import FAMILIES, Clock, Event, event
from cahokia.data.tokenizer import encode_text

PROTOCOL = "ii-decision-v1"


def marker_metrics(logits):
    """Score the first actual decoder query, using token ID to break ties as argmax does."""
    import mlx.core as mx

    scores = logits[0, -1].astype(mx.float32)
    logp = scores - mx.logsumexp(scores)
    rank = 1 + mx.sum(scores > scores[6]) + mx.sum(scores[:6] == scores[6])
    rival = mx.maximum(mx.max(scores[:6]), mx.max(scores[7:]))
    fields = dict(marker_p=mx.exp(logp[6]), marker_logit=scores[6], marker_rank=rank,
                  marker_margin=scores[6]-rival, marker_nll=-logp[6], end_p=mx.exp(logp[5]),
                  first=mx.argmax(scores), entropy=-mx.sum(mx.exp(logp)*logp))
    mx.eval(list(fields.values()))
    return {k: v.item() for k, v in fields.items()}


class ObserveFirst:
    """Delegate the unchanged greedy protocol to the same decoder, retaining one logits row."""

    def __init__(self, model):
        self.model = model
        self.config = model.config
        self.new_cache = model.new_cache
        self.first = None

    def __call__(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        if self.first is None:
            self.first = output
        return output


def autonomous(model, tokenizer, engine, case, depth):
    from cahokia.eval.ii import generate
    observer = ObserveFirst(model)
    result = generate(observer, tokenizer, engine, case.text, case.clock, depth)
    ended = result["stop"] == "turn"
    markers = marker_metrics(observer.first)
    return dict(**markers, required=bool(case.program), family=case.family,
                called=result["program"] is not None, terminated=ended, empty=not result["answer"],
                invalid=result["stop"] == "invalid-control", length=result["generated"],
                exact=ended and result["answer"] == case.answer), result


def population(rows):
    out = {}
    for name, required in (("required", True), ("unnecessary", False)):
        group = [r for r in rows if r["required"] == required]
        if not group:
            raise ValueError("both decision classes are required")
        out[name] = dict(n=len(group), calls=sum(r["called"] for r in group),
                         call_rate=mean(r["called"] for r in group), median_rank=median(r["marker_rank"] for r in group),
                         first_token=dict(Counter(r["first"] for r in group)),
                         immediate_end=sum(r["first"] == 5 for r in group),
                         **{k: mean(r[k] for r in group) for k in
                            ("marker_p", "marker_logit", "marker_rank", "marker_margin", "marker_nll",
                             "end_p", "entropy", "terminated", "empty", "invalid", "length", "exact")})
    out["probability_gap"] = out["required"]["marker_p"] - out["unnecessary"]["marker_p"]
    out["auc"] = mean(float(a["marker_nll"] < b["marker_nll"]) + .5*(a["marker_nll"] == b["marker_nll"])
                      for a in rows if a["required"] for b in rows if not b["required"])
    return out


def compare_program(case, program, output, canonical, engine):
    correct = output.status == "ok" and output.value == canonical.value
    active = [(i, j) for i, ins in enumerate(case.program) for j in range(3) if j != 2 or ins[0] != 1]
    matches = [sum(i < len(program) and program[i][j] == case.program[i][j]
                   for i, col in active if col == j) for j in range(3)]
    # Value equality on a single input can be accidental. Distinguish structurally
    # equivalent alternatives from a finite probe, without claiming a proof.
    alternative = correct and program != case.program
    consistent = False
    if alternative:
        inputs = strict_literals(case.text)
        consistent = True
        for i, value in enumerate(inputs):
            for new in (0, value+1, -value-1):
                changed = inputs[:i] + (new,) + inputs[i+1:]
                ref, actual = engine.run(case.program, changed), engine.run(program, changed)
                if ref.status != "ok" or actual.status != "ok" or ref.value != actual.value:
                    consistent = False
                    break
            if not consistent:
                break
    return dict(empty=not program, status=output.status, correct_value=correct,
                wrong_value=output.status == "ok" and not correct,
                exact_program=program == case.program, alternative_value_match=alternative,
                consistent_alternative=consistent,
                correct_length=len(program) == len(case.program), registers=len(canonical.trace),
                correct_registers=sum(a == b for a, b in zip(output.trace, canonical.trace)),
                fields=[sum(col == j for _, col in active) for j in range(3)], matches=matches)


def alternatives(case, engine, values, canonical):
    """Interventions never send corrupted results back to the executor or optimizer."""
    yield "canonical", case, canonical
    yield "unavailable", case, Execution("unavailable")
    for bit in (0, 15, 31):
        # Change exactly one two's-complement value bit. Keep opcode, status and length fixed.
        value = (canonical.value ^ (1 << bit)) & 0xffffffff
        if value >= 2**31:
            value -= 2**32
        yield f"flipped_{bit}", case, replace(canonical, value=value)
    # Swapping the inputs preserves opcode and trace length. Omit uninformative equal results.
    for i in range(1, len(values)):
        other = list(values)
        other[0], other[i] = other[i], other[0]
        result = engine.run(case.program, tuple(other))
        if result.status == "ok" and result.value != canonical.value:
            yield "alternative_result", case, result
            break
    yield "irrelevant_event", replace(case, clock=replace(case.clock, event=case.clock.event+1)), canonical
    if case.family == "expired":
        op, address, rhs = case.program[0]
        program = ((op, 3-address, rhs),)
        changed = engine.run(program, values)
        if changed.status != "ok":
            raise ArithmeticError("invalid counterfactual")
        age = values[0] if address == 1 else values[0]-1
        yield "relevant_time", replace(case, clock=replace(case.clock, elapsed=age),
                                       program=program, answer=str(changed.value)), changed


def sequence_nll(model, tokenizer, case, depth, result):
    """Sum over the entire answer, including end-turn."""
    import mlx.core as mx

    ids = user_prompt_ids(tokenizer, case.text)
    labels = encode_text(tokenizer, case.answer) + [5]
    clock = mx.array([case.clock.features()])
    features = mx.array([result.features()])
    tokens = mx.array([ids + [6] + labels[:-1]])
    scores = model(tokens, depth, positions=mx.array([len(ids)]), returns=features, clock=clock)
    loss = mx.sum(mx.fast.cross_entropy(scores[:, len(ids):], mx.array([labels])))
    return loss.item(), len(labels)


def forced_answer(model, tokenizer, case, depth, result):
    """Greedy generation and teacher-forced likelihood after a supplied marker and return."""
    import mlx.core as mx

    loss, targets = sequence_nll(model, tokenizer, case, depth, result)
    ids = user_prompt_ids(tokenizer, case.text)
    clock = mx.array([case.clock.features()])
    features = mx.array([result.features()])
    cache = model.new_cache(depth, capacity=len(ids) + 32)
    mx.eval(model(mx.array([ids]), depth, cache=cache, clock=clock, last_only=True))
    logits = model(mx.array([[6]]), depth, cache=cache, clock=clock, positions=mx.array([0]),
                   returns=features, last_only=True)
    answer, stop = [], "budget"
    for i in range(31):
        token = mx.argmax(logits[0, -1]).item()
        if token < 10:
            stop = "turn" if token == 5 else "invalid-control"
            break
        answer.append(token)
        if i < 30:
            logits = model(mx.array([[token]]), depth, cache=cache, clock=clock, last_only=True)
    text = tokenizer.decode(answer)
    return dict(nll=loss, targets=targets, exact=stop == "turn" and text == case.answer,
                returned_value_echo=stop == "turn" and result.status == "ok" and text == str(result.value),
                stop=stop, length=len(answer)), (text, stop)


def selected_program(model, tokenizer, engine, case, depth, values, *, losses=None):
    import mlx.core as mx

    ids = user_prompt_ids(tokenizer, case.text)
    clock = mx.array([case.clock.features()])
    cache = model.new_cache(depth, capacity=len(ids)+1)
    mx.eval(model(mx.array([ids]), depth, cache=cache, clock=clock, last_only=True))
    _, scores = model.forward(mx.array([[6]]), depth, cache=cache, clock=clock, positions=mx.array([0]),
                              returns=mx.zeros((1, 48)))
    rows = scores[0].tolist()
    program = decode(rows, len(values))
    if losses is not None:
        from cahokia.eval.ii_writer import field_losses
        losses.extend(field_losses(case.program, rows, len(values)))
    return program, engine.run(program, values)


def result_probes():
    """Separate signed readout probes. Each result occurs with two different decompositions."""
    for value in (0, 1, -1, 2, -2, 127, -127, 128, -128, 32768, -32768):
        for offset in (-17, 23):
            yield Event("readout", f"Return the sum of {value-offset} and {offset}.",
                        Clock(), str(value), ((2, 0, 1),))


def interventions(model, tokenizer, engine, case, depth, values, canonical, selected=None):
    forced = {}
    changes = list(alternatives(case, engine, values, canonical))
    if selected is not None:
        changes.append(("writer", case, selected))
    for label, target, execution in changes:
        observation, response = forced_answer(model, tokenizer, target, depth, execution)
        if label == "canonical":
            reference = response
        observation["changed"] = response != reference
        forced[label] = observation
    return forced


def diagnose(model, tokenizer, engine, depth, guard):
    rows = []
    for i in range(32):
        case = event("development", i)
        values = strict_literals(case.text)
        if values != literals(case.text):
            raise ValueError("diagnostic operands differ from the historical interface")
        row, result = autonomous(model, tokenizer, engine, case, depth)
        rows.append(row)
        if case.program:
            canonical = engine.run(case.program, values)
            if canonical.status != "ok" or str(canonical.value) != case.answer:
                raise ArithmeticError("canonical verification failed")
            row["field_nll"] = []
            program, selected = selected_program(model, tokenizer, engine, case, depth, values, losses=row["field_nll"])
            row["tapes"] = dict(autonomous=result["program"], supplied=program)
            row["supplied_marker"] = compare_program(case, program, selected, canonical, engine)
            row["operand_count"] = len(values)
            row["operation"] = canonical.opcode
            row["sign"] = (canonical.value > 0) - (canonical.value < 0)
            row["bits"] = abs(canonical.value).bit_length()
            if result["program"] is not None:
                row["autonomous_writer"] = compare_program(case, result["program"],
                                                            Execution(**result["execution"]), canonical, engine)
            forced = interventions(model, tokenizer, engine, case, depth, values, canonical, selected)
            row["forced"] = forced
            row["correct_despite_wrong"] = row["supplied_marker"]["wrong_value"] and forced["writer"]["exact"]
            row["wrong_despite_correct"] = row["supplied_marker"]["correct_value"] and not forced["writer"]["exact"]
        guard()
    probes = []
    for case in result_probes():
        values = strict_literals(case.text)
        canonical = engine.run(case.program, values)
        if canonical.status != "ok" or str(canonical.value) != case.answer:
            raise ArithmeticError("invalid readout probe")
        probes.append({"sign": (canonical.value > 0)-(canonical.value < 0),
                       "bits": abs(canonical.value).bit_length(), "operation": canonical.opcode,
                       "forced": interventions(model, tokenizer, engine, case, depth, values, canonical)})
        guard()
    return {"protocol": PROTOCOL, "depth": depth, "selection": population(rows), "cases": rows,
            "readout": probes}


def transitions(lower, higher):
    if len(lower) != len(higher):
        raise ValueError("unpaired prompt records")
    for a, b in zip(lower, higher, strict=True):
        if a["family"] != b["family"] or a["required"] != b["required"]:
            raise ValueError("case order mismatch")
    return dict(first_agree=sum(a["first"] == b["first"] for a, b in zip(lower, higher)),
                fixed=sum(not a["exact"] and b["exact"] for a, b in zip(lower, higher)),
                harmed=sum(a["exact"] and not b["exact"] for a, b in zip(lower, higher)),
                exact_delta=sum(int(b["exact"]) - a["exact"] for a, b in zip(lower, higher)))


def verify_event_counts(before, restored):
    """Compare greedy behavior by family. Execution latency varies between processes."""
    keys = ("cases", "required", "calls", "false_calls", "execution_ok", "canonical",
            "correct_value", "terminated", "exact")
    if set(before) != set(restored) or set(before) != {"all", *FAMILIES}:
        raise ValueError("restored event families differ")
    for family in before:
        for key in keys:
            value = before[family][key]
            if type(value) is not int or value != restored[family][key]:
                raise ArithmeticError(f"restored {family} event count differs for {key}")
    return before["all"]["cases"]


def verify_outgoing(report, state, restored, restored_events=None):
    """Match one timed broad exit to its actual save on the producing segment."""
    from cahokia.eval.depth_review import STANDARD_TOLERANCE

    segments = {s["segment"] for s in report["segments"] if s["ledger_row_id"] == state["ledger_row_id"]}
    writes = [r for r in report["checkpoint_writes"] if r["segment"] in segments
              and (r["update"], r.get("state_digest")) == (state["update"], state["state_digest"])]
    matches = [r for r in report["evaluations"] if r["evaluation_segment"] in segments
               and r["evaluation"] == "after" and r["update"] == state["update"]
               and r["evaluation_commit"] == state["source_commit"] and not r["evaluation_dirty"]]
    if len(segments) != 1 or len(writes) != 1 or len(matches) != 1:
        raise ValueError("missing or ambiguous outgoing Standard evaluation")
    before = matches[0]
    errors = []
    for key in (None, "educational", "code", "encyclopedic"):
        a, b = (before, restored) if key is None else (before["by_domain"][key], restored["by_domain"][key])
        if any(a[k] != b[k] for k in ("documents", "targets", "utf8_bytes")):
            raise ValueError("restored language support differs")
        errors.append(abs(a["loss_nats"] - b["loss_nats"]) / a["targets"])
        if not errors[-1] <= STANDARD_TOLERANCE:
            raise ArithmeticError("restored Standard language loss differs")
    verified = {"ledger_row": state["ledger_row_id"], "update": state["update"],
                "event": before["evaluation_event_id"], "max_nats_per_target": max(errors)}
    if restored_events is not None:
        verified["event_cases"] = verify_event_counts(before["events"], restored_events)
        if verified["event_cases"] != state["event_examples"]:
            raise ValueError("outgoing event count differs from the checkpoint protocol")
    return verified
