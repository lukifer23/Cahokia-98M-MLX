"""CPU reconstruction of writer behavior from private decoded programs."""

import math
from collections import Counter, defaultdict
from statistics import median

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import OPS
from cahokia.data.events import event
from cahokia.eval.ii_diagnostics import compare_program
from cahokia.eval.ii_transfer import labels


def field_losses(program, rows, count):
    """Unreduced inference NLLs from the supplied marker, including labels after a predicted stop."""
    output = []
    for i, head, target in labels(program):
        offset = (0, 8, 48)[head]
        support = range(8) if not head else (*range(count), *range(32, 40))
        if target not in support:
            raise ValueError("unreachable reference label")
        logits = [rows[i][offset+j] for j in support]
        peak = max(logits)
        output.append((peak-rows[i][offset+target])+math.log(sum(math.exp(x-peak) for x in logits)))
    return output


def loss_summary(observations):
    groups = defaultdict(list)
    for case, losses in observations:
        for (i, head, target), value in zip(labels(case.program), losses, strict=True):
            if not 0 <= value < math.inf:
                raise ValueError("invalid field NLL")
            key = "halt" if not head and target == 0 else ("opcode", "left", "right")[head]
            groups[key].append(value)
            groups[f"{key}/{i}"].append(value)
    return {k: dict(n=len(v), mean=sum(v)/len(v), median=median(v), p95=sorted(v)[math.ceil(.95*len(v))-1])
            for k, v in groups.items()}


def tape(raw):
    if raw is None:
        return None
    if len(raw) > 8 or any(len(op) != 3 or any(type(k) is not int for k in op)
                           or op[0] not in range(1, 8) or not all(0 <= k < 40 for k in op[1:])
                           for op in raw):
        raise ValueError("invalid decoded instruction")
    return tuple(tuple(op) for op in raw)


def bit_profile(rows):
    """Actual signed values only. A constant feature has undefined correlation."""
    if len(rows) < 8:
        return {"n": len(rows)}
    values = [v for _, v in rows]
    neg = [int(v < 0) for v in values]
    magnitude = [abs(v) for v in values]

    def correlation(x, y):
        sx, sy = sum(x), sum(y)
        n = len(x)
        variance = (n*sum(a*a for a in x)-sx*sx)*(n*sum(b*b for b in y)-sy*sy)
        return (n*sum(a*b for a, b in zip(x, y, strict=True))-sx*sy)/math.sqrt(variance) if variance else None

    bits = [[(v >> j) & 1 for v in values] for j in range(32)]
    return dict(n=len(rows), negative=sum(neg), zero=values.count(0),
                distinct=len(set(values)), ones=[sum(b) for b in bits],
                sign_mismatches=[sum(a != c for a, c in zip(b, neg, strict=True)) for b in bits],
                correlation_negative=[correlation(b, neg) for b in bits],
                correlation_magnitude=[correlation(b, magnitude) for b in bits])


def writer_report(cases, engine):
    """Keep the historical field convention, and count HALT and absent predictions separately."""
    from cahokia.eval.ii_supervision import minimum_proof

    counts = Counter()
    lengths = defaultdict(Counter)
    confusion = defaultdict(Counter)
    by_slot = defaultdict(lambda: defaultdict(Counter))
    addresses = {name: defaultdict(Counter) for name in ("left", "right")}
    values = []
    fields, matches = [0]*3, [0]*3
    for case, raw in cases:
        actual = tape(raw)
        inputs = strict_literals(case.text)
        ref = engine.run(case.program, inputs)
        if ref.status != "ok" or str(ref.value) != case.answer:
            raise ValueError("invalid writer reference")
        counts["cases"] += 1
        if actual is None:
            counts["no_call"] += 1
            continue
        out = engine.run(actual, inputs)
        details = compare_program(case, actual, out, ref, engine)
        counts["calls"] += 1
        lengths[len(case.program)][len(actual)] += 1
        counts[out.status] += 1
        counts["premature_halt"] += len(actual) < len(case.program)
        counts["overrun"] += len(actual) > len(case.program)
        if case.family == "chain" and minimum_proof(case.program, len(inputs)):
            proven = minimum_proof(actual, len(inputs))
            counts["minimum_cases"] += 1
            counts["proven_alternative"] += proven and actual != case.program
            counts["finite_only"] += not proven and details["consistent_alternative"]
            counts["counterexample_found"] += (details["alternative_value_match"]
                                                and not details["consistent_alternative"])
        for key in ("correct_value", "exact_program", "empty", "correct_length", "wrong_value",
                    "alternative_value_match", "consistent_alternative"):
            counts[key] += details[key]
        if out.status == "ok":
            values.append((case.family, out.value))
        for j in range(3):
            fields[j] += details["fields"][j]
            matches[j] += details["matches"][j]
        for i, head, target in labels(case.program):
            if head == 0:
                predicted = OPS[actual[i][0]] if i < len(actual) else "halt" if i == len(actual) else "absent"
                confusion[OPS[target]][predicted] += 1
                by_slot[i][OPS[target]][predicted] += 1
                if not target:
                    counts["halt_targets"] += 1
                    counts["halt_matches"] += predicted == "halt"
                continue
            # LOAD's unused right address is a decoder filler. Never treat it as a chosen operand.
            action = actual[i] if i < len(actual) else None
            choice = ("absent" if not action else "unused" if head == 2 and action[0] == 1
                      else str(action[head]))
            addresses[("left", "right")[head-1]][str(target)][choice] += 1
    return dict(counts=counts, fields=fields, matches=matches, lengths=lengths, opcode=confusion,
                opcode_by_slot=by_slot, addresses=addresses, selected_values=bit_profile(values),
                by_family={k: bit_profile([pair for pair in values if pair[0] == k])
                           for k in sorted({pair[0] for pair in values})})


def check_diagnostics(decisions, recurrence, tokenizer):
    """Recount labels from event definitions, independently sum the stored CE components."""
    from cahokia.data.tokenizer import encode_text
    rows = decisions["cases"]
    if len(rows) != 32 or decisions["depth"] != recurrence["depth"] or recurrence["cases"] != 16:
        raise ValueError("unexpected diagnostic support")
    fields, matches = [0]*3, [0]*3
    denominators = Counter()
    halt = 0
    for i, row in enumerate(rows):
        case = event("development", i)
        if (case.family, bool(case.program)) != (row["family"], row["required"]):
            raise ValueError("unexpected event order")
        if i < 16:
            denominators["marker"] += bool(case.program)
            denominators["nonmarker"] += len(encode_text(tokenizer, case.answer))+1
            for _, j, _ in labels(case.program):
                denominators[("opcode", "lhs", "rhs")[j]] += 1
        if not case.program:
            continue
        halt += len(case.program) < 8
        expected = [len(case.program), len(case.program), sum(op != 1 for op, _, _ in case.program)]
        tape_row = row["supplied_marker"]
        if tape_row["fields"] != expected:
            raise ValueError("unexpected writer denominators")
        for j in range(3):
            if not 0 <= tape_row["matches"][j] <= expected[j]:
                raise ValueError("impossible writer matches")
            fields[j] += expected[j]
            matches[j] += tape_row["matches"][j]
    denominators["assistant"] = denominators["marker"] + denominators["nonmarker"]
    result = dict(fields=fields, matches=matches, additional_halt_labels=halt, loss_targets=denominators)
    for name in ("canonical", "predicted"):
        t = recurrence[name]
        for key, n in denominators.items():
            if n != t[key+"_targets"] or not math.isclose(t[key+"_sum"]/n, t[key+"_nll"], rel_tol=1e-6):
                raise ValueError("inconsistent field loss")
        heads = ("opcode", "lhs", "rhs")
        pooled = sum(t[k+"_sum"] for k in heads)/sum(denominators[k] for k in heads)
        if (abs(pooled-t["fields_nll"]) > 1e-5 or
                abs(t["assistant_sum"]-t["marker_sum"]-t["nonmarker_sum"]) > 1e-4 or
                abs(pooled+t["assistant_nll"]-t["differentiated_nll"]) > 1e-4 or
                max(t["forward_error"], t["differentiated_error"]) > 1e-4):
            raise ArithmeticError("inconsistent event objective")
        result[name] = {k: t[k+"_nll"] for k in denominators}
        result[name]["gradient_l2"] = {k: float(t["gradient_l2"][k]) for k in
                                      ("writer", "reader", "message", "shared", "clock")}
    return result
