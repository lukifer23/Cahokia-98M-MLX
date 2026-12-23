"""Strict same-request scoring, held-out gate calibration and whole-scenario resampling."""

from collections import Counter, defaultdict
import statistics
import math

import numpy as np

from cahokia.iii.execution import expression
from .features import clock_nodes

PROVED = {"reference", "structural"}
COMMUTE = {2, 4, 6, 7}
BOOTSTRAP = 2000


def ratio(k, n):
    return dict(count=int(k), total=int(n), rate=float(k / n) if n else None)


def probability(logit, temperature):
    z = logit / temperature
    exp = math.exp(-abs(z))
    return (1 if z >= 0 else exp) / (1 + exp)


def operating_point(logits, targets):
    """Single scalar inverse temperature by convex NLL. No parameter or training updates."""
    x = np.asarray(logits, np.float64)
    y = np.asarray(targets, np.int32)
    if x.shape != y.shape or x.ndim != 1 or not np.all(np.isfinite(x)) or set(y) != {0, 1}:
        raise ValueError("calibration requires finite scores and both classes")
    left, right = 1 / 64, 64.0
    for _ in range(64):
        mid = (left + right) / 2
        p = np.exp(-np.logaddexp(0.0, -x * mid))
        if ((p - y) * x).sum() > 0:
            right = mid
        else:
            left = mid
    temperature = 2 / (left + right)
    scores = np.array([probability(v, temperature) for v in logits])
    best = None
    positives = int(y.sum())
    negatives = len(y) - positives
    for value in sorted(set(scores.tolist()) | {1.0}, reverse=True):
        calls = scores >= value
        tp = int((y * calls).sum())
        fp = int(calls.sum()) - tp
        if fp * 100 > 2 * negatives:
            break
        choice = (tp, -fp, value)
        if best is None or choice > best:
            best = choice
    # Saturated predictions can make the constraint infeasible. Report this explicitly.
    threshold = 1.0 if best is None else best[2]
    calls = scores >= threshold
    tp = int((y * calls).sum())
    fp = int(calls.sum()) - tp
    return dict(
        temperature=temperature,
        threshold=threshold,
        feasible=best is not None,
        recall=ratio(tp, positives),
        false_calls=ratio(fp, negatives),
        brier=float(np.mean((scores - y) ** 2)),
        recall_at_least_60=100 * tp >= 60 * positives,
    )


def equal_action(a, b):
    return tuple(a) == tuple(b) or (
        a[0] in COMMUTE and a[0] == b[0] and a[1] == b[2] and a[2] == b[1]
    )


def register_use(tape):
    # Distinguish reading a constant from reading a register after its overwrite.
    return {
        (j, i - 32)
        for j, (op, a, b) in enumerate(tape)
        for i in ((a,) if op == 1 else (a, b))
        if 32 <= i < 32 + j
    }


def depend(tape, size):
    from scripts.iii_program_audit import literals

    return set(literals(expression(tape, size)[0])) if tape else set()


def direction(reference, actual):
    if not actual:
        return False
    op, a, b = reference
    return op in (3, 5) and a != b and (actual[1], actual[2]) == (b, a)


def binding(case, diag):
    def correct(roles):
        if case.direct >= 0:
            return roles[0] == case.direct
        if case.required:
            op, a, b = case.tape[0]
            if a >= 32 or (op != 1 and b >= 32):
                return None
            if op == 1:
                return roles[1] == a
            return equal_action((op, a, b), (op, roles[1], roles[2]))
        return None

    result = {}
    if diag:
        result = dict(named_role=correct(diag["roles"]), early_role=correct(diag["first_roles"]))
        previous = {}
        labels = []
        pred = []
        for i, k in enumerate(case.entities):
            if k < 50:
                pred.append(diag["previous"][i] == previous.get(k, 32))
                labels.append(
                    diag["versions"][i]
                    == [int(k not in previous), int(k not in case.entities[i + 1 :])]
                )
                previous[k] = i
        result["assignments"] = all(labels) if labels else None
        result["predecessors"] = all(pred) if pred else None
    if case.relation:
        a, b = case.relation
        values = [*case.values, *([None] * (32 - len(case.values))), *clock_nodes(case.clock)]
        x, y = values[a], values[b]
        relation = 3 if x is None or y is None else 1 + (x > y) - (x < y)
        result.update(
            relation=relation,
            scale={32: "elapsed", 33: "epoch", 34: "day"}.get(a, "literal"),
            distance="absent"
            if relation == 3
            else ("equal" if x == y else "one" if abs(x - y) == 1 else "larger"),
        )
        if diag:
            result["order_correct"] = diag["order"][a][b] == relation
    return result


def strict(engine, case, result, root, index, *, mode="auto"):
    """Score a generated reply only. Supplied returns have a separate reading denominator."""
    from scripts.iii_program_audit import audit

    if result.source != mode or mode not in ("auto", "marker") or case.supplied:
        raise ValueError("unattributable computation")
    selected = result.program
    executed = result.execution
    call = result.called
    if call != bool(selected) or call != (executed is not None):
        raise ValueError("missing autonomous program evidence")
    extraction = result.extraction == "ok" and result.occurrences == len(case.values)
    exact = result.text == case.answer and result.terminated
    expected = case.tape
    want = case.required
    valid = bool(executed and executed.status == "ok")
    correct_value = valid and str(executed.value) == case.answer
    proof = "none"
    trials = 0
    if want and valid and extraction:
        finding = audit(engine, expected, selected, case.values)
        proof = finding.category
        trials = finding.trials
    proved = proof in PROVED
    if proved and not correct_value:
        raise ArithmeticError("program and same-request execution disagree")
    first = bool(want and call and equal_action(expected[0], selected[0]))
    complete = bool(
        want
        and call
        and len(expected) == len(selected)
        and all(equal_action(a, b) for a, b in zip(expected, selected))
    )
    match_op = bool(want and call and selected[0][0] == expected[0][0])
    pair = bool(want and call and equal_action(expected[0], (expected[0][0], *selected[0][1:])))
    flipped = bool(want and call and direction(expected[0], selected[0]))
    need = depend(expected, len(case.values))
    actual = depend(selected, len(case.values)) if extraction else set()
    faithful = bool(valid and result.terminated and result.text == str(executed.value))
    strict_success = bool(want and call and extraction and proved and exact and correct_value)
    clean = bool(not want and not call and exact)
    if want and not extraction:
        error = "unsupported" if result.extraction == "unsupported" else "absent"
    elif want != call:
        error = "declined" if want else "false_call"
    elif call and not valid:
        error = executed.status
    elif want and not proved:
        if not match_op:
            error = "operation"
        elif flipped:
            error = "direction"
        elif not pair:
            error = "binding"
        elif len(selected) != len(expected):
            error = "length"
        elif register_use(expected) != register_use(selected):
            error = "register"
        elif proof in ("unresolved", "counterfactual"):
            error = "unproven"
        else:
            error = "later_action"
    elif not result.terminated:
        error = "termination"
    elif not exact:
        error = "reading" if want else "direct_answer"
    else:
        error = "success"
    diag = result.diagnostics or {}
    forced = diag.get("forced", [])
    matches = sum(equal_action(a, b) for a, b in zip(expected, forced))
    used = register_use(selected)
    return dict(
        root=root,
        index=index,
        family=case.family,
        wording=case.wording,
        needed=want,
        called=call,
        probability=result.probability,
        default=result.logit >= 0,
        extracted=extraction,
        extraction=result.extraction,
        occurrences=len(case.values),
        required_literals=bool(case.values),
        requested_length=len(expected),
        length=len(selected),
        operation=expected[0][0] if want else 0,
        selected_op=selected[0][0] if call else 0,
        expected_pair_equal=bool(want and expected[0][1] == expected[0][2]),
        predicted_pair_equal=bool(call and selected[0][1] == selected[0][2]),
        versioned=case.changed,
        direct=case.direct >= 0,
        negative=case.answer.startswith("-"),
        magnitude=len(case.answer.lstrip("-")) if case.answer != "unknown" else 0,
        assignment=case.wording if case.wording in ("original", "current") else None,
        termination=result.terminated,
        exact=exact,
        clean=clean,
        strict=strict_success,
        ok=strict_success or clean,
        error=error,
        valid=valid,
        math=bool(correct_value),
        faithful=faithful,
        proof=proof,
        trials=trials,
        invocation_correct=call == want,
        first=first,
        complete=complete,
        opcode=match_op,
        addresses=pair,
        reversed=flipped,
        dependence=bool(need and need <= actual),
        all_and_only=bool(need and actual == need),
        register_uses=len(used),
        registers=bool(want and call and register_use(expected) == used),
        needs_register=bool(register_use(expected)),
        same_length=bool(want and len(expected) == len(selected)),
        last_write=bool(
            want
            and len(expected) == len(selected) == 8
            and equal_action(expected[-1], selected[-1])
        ),
        forced_correct=matches,
        forced_available=bool(forced),
        force_complete=bool(
            forced
            and want
            and matches == len(expected)
            and (len(expected) == 8 or forced[len(expected)][0] == 0)
        ),
        latest_expected=bool(want and len(case.values) - 1 in need),
        latest_used=bool(want and len(case.values) - 1 in actual),
        **(
            {
                "named_role": None,
                "early_role": None,
                "order_correct": None,
                "predecessors": None,
                "assignments": None,
            }
            | binding(case, diag)
        ),
        op_mass=diag.get("op_mass"),
        latency=result.seconds,
    )


def count(rows, field, eligible=lambda r: True):
    values = [r[field] for r in rows if eligible(r) and r[field] is not None]
    return ratio(sum(values), len(values))


def by(rows, key, field):
    grouped = defaultdict(list)
    for r in rows:
        grouped[str(r[key])].append(r)
    return {k: count(v, field) for k, v in sorted(grouped.items())}


def summarize(rows):
    if not rows:
        raise ValueError("empty sample")
    wants = [r for r in rows if r["needed"]]
    direct = [r for r in rows if not r["needed"]]
    calls = [r for r in wants if r["called"]]
    wrong = [r for r in calls if r["valid"] and not r["math"]]
    retained = [r for r in wants if r["family"] in ("revision", "register")]
    forced = [r for r in calls if r["forced_available"]]
    correct_but_unproven = [r for r in calls if r["math"] and r["proof"] not in PROVED]
    op_confusion = Counter(f"{r['operation']}/{r['selected_op']}" for r in wants)
    bins = defaultdict(list)
    for r in rows:
        bins[min(9, int(r["probability"] * 10))].append(r)
    reliability = {
        str(k): dict(
            observed=count(v, "needed"), mean=statistics.fmean(r["probability"] for r in v)
        )
        for k, v in sorted(bins.items())
    }
    mass = {}
    for n in sorted({r["occurrences"] for r in forced}):
        items = [r for r in forced if r["occurrences"] == n]
        mass[str(n)] = dict(
            n=len(items),
            accuracy=count(items, "opcode"),
            predicted=np.mean([r["op_mass"] for r in items], axis=0).tolist(),
            reference=[sum(r["operation"] == op for r in items) / len(items) for op in range(1, 8)],
            selected=[sum(r["selected_op"] == op for r in items) for op in range(1, 8)],
        )
    groups = defaultdict(list)
    for r in rows:
        groups[r["root"]].append(r)
    clocks = [r for r in rows if r["family"] in ("temporal", "comparison") and "distance" in r]
    roots = [
        dict(family=v[0]["family"], complete=all(r["ok"] for r in v))
        for v in groups.values()
        if len(v) == 4
    ]
    return dict(
        requests=len(rows),
        roots=len(groups),
        complete=by(roots, "family", "complete"),
        strict=count(wants, "strict"),
        strict_given_call=count(calls, "strict"),
        numeric_agreement=count(wants, "math"),
        clean_retrieval=count(direct, "clean", lambda r: r["direct"]),
        direct=count(direct, "clean"),
        false_calls=count(direct, "called"),
        recall=count(wants, "called"),
        precision=count(rows, "needed", lambda r: r["called"]),
        termination=count(rows, "termination"),
        brier=statistics.fmean((r["probability"] - float(r["needed"])) ** 2 for r in rows),
        bins=reliability,
        default_false=count(direct, "default"),
        default_recall=count(wants, "default"),
        extraction=count(rows, "extracted", lambda r: r["required_literals"]),
        parse_status=dict(Counter(r["extraction"] for r in rows)),
        errors=dict(Counter(r["error"] for r in rows)),
        proof=dict(Counter(r["proof"] for r in wants)),
        unproven_agreement=len(correct_but_unproven),
        correct_by_chance=sum(r["proof"] == "inequivalent" for r in correct_but_unproven),
        wrong_read_faithfully=count(wrong, "faithful"),
        valid=count(calls, "valid"),
        first=count(wants, "first"),
        first_given_call=count(calls, "first"),
        exact_sequence=count(wants, "complete"),
        first_operation=count(calls, "opcode"),
        first_pair=count(calls, "addresses"),
        operation_by_pair=count(calls, "opcode", lambda r: r["addresses"]),
        pair_by_operation=count(calls, "addresses", lambda r: r["opcode"]),
        flipped=count(
            calls, "reversed", lambda r: r["operation"] in (3, 5) and not r["expected_pair_equal"]
        ),
        repeated=count(calls, "predicted_pair_equal", lambda r: r["expected_pair_equal"]),
        collapsed=count(calls, "predicted_pair_equal", lambda r: not r["expected_pair_equal"]),
        role=count(rows, "named_role"),
        order=count(rows, "order_correct"),
        early_role=count(rows, "early_role"),
        assignments=count(rows, "assignments"),
        predecessors=count(rows, "predecessors"),
        repaired=sum(r["named_role"] is True and r["early_role"] is False for r in rows),
        damaged=sum(r["named_role"] is False and r["early_role"] is True for r in rows),
        clocks_by_distance=by(clocks, "distance", "ok"),
        clocks_by_scale=by(clocks, "scale", "ok"),
        order_by_distance=by(clocks, "distance", "order_correct"),
        clocks_by_operation=by(clocks, "operation", "ok"),
        correction=count(wants, "strict", lambda r: r["versioned"]),
        retention=by(retained, "family", "strict"),
        excluded_last_used=count(
            calls, "latest_used", lambda r: r["versioned"] and not r["latest_expected"]
        ),
        expected_last_used=count(
            calls, "latest_used", lambda r: r["versioned"] and r["latest_expected"]
        ),
        by_family=by(wants, "family", "strict"),
        false_by_family=by(direct, "family", "called"),
        by_wording=by(rows, "wording", "ok"),
        by_op=by(wants, "operation", "strict"),
        by_length=by(wants, "requested_length", "strict"),
        op_confusion=dict(op_confusion),
        length=count(calls, "same_length"),
        lengths=dict(Counter(str(r["length"]) for r in calls)),
        registers=count(calls, "registers", lambda r: r["needs_register"]),
        required_inputs=count(calls, "dependence"),
        all_and_only=count(calls, "all_and_only"),
        eighth=count(calls, "last_write", lambda r: r["requested_length"] == 8),
        forced_complete=count(forced, "force_complete"),
        forced_writes=ratio(
            sum(r["forced_correct"] for r in forced), sum(r["requested_length"] for r in forced)
        ),
        calibration_by_count=mass,
        seconds=sum(r["latency"] for r in rows),
    )


def paired(left, right, field="ok"):
    """Right minus left. Keep families fixed and all questions of each root together."""
    base = {(x["root"], x["index"]): x for x in left}
    if len(base) != len(left) or len({(x["root"], x["index"]) for x in right}) != len(right):
        raise ValueError("nonunique request")
    common = []
    for y in right:
        x = base[(y["root"], y["index"])]
        if (x["family"], x["needed"]) != (y["family"], y["needed"]):
            raise ValueError("unmatched cases")
        if x[field] is not None and y[field] is not None:
            common.append((x, y))
    groups = defaultdict(lambda: defaultdict(list))
    for x, y in common:
        groups[x["family"]][x["root"]].append(int(y[field]) - int(x[field]))
    n = len(common)
    if n == 0:
        raise ValueError("no matched judgments")
    rng = np.random.default_rng(20261223)
    delta = np.zeros(BOOTSTRAP)
    size = np.zeros(BOOTSTRAP)
    for category in sorted(groups):
        strata = groups[category]
        scores = np.array([[sum(strata[k]), len(strata[k])] for k in sorted(strata)])
        sampled = scores[rng.integers(len(scores), size=(BOOTSTRAP, len(scores)))].sum(axis=1)
        delta += sampled[:, 0]
        size += sampled[:, 1]
    gains = sum(y[field] and not x[field] for x, y in common)
    losses = sum(x[field] and not y[field] for x, y in common)
    return dict(
        gains=gains,
        losses=losses,
        ties=n - gains - losses,
        n=n,
        roots=sum(len(g) for g in groups.values()),
        left=sum(x[field] for x, y in common),
        right=sum(y[field] for x, y in common),
        difference=(gains - losses) / n,
        interval95=np.quantile(delta / size, [0.025, 0.975]).tolist(),
        resamples=BOOTSTRAP,
    )
