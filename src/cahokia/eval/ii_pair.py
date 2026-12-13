"""Paired transfer evidence. Only explicit row identities qualify for a new comparison."""

from dataclasses import asdict

from cahokia.compute.integers import strict_literals
from cahokia.data.events import event
from cahokia.eval import ii_transfer as protocol
from cahokia.eval.ii_diagnostics import PROTOCOL, compare_program
from cahokia.eval.ii_writer import check_diagnostics, loss_summary, tape, writer_report
from cahokia.eval.temporal import summarize

SEED = "ii-transfer-pins-v1"
MODES = ("autonomous", "supplied")


def paired(before, after):
    """Whole-scenario bootstrap of differences. A constant sample cannot resolve tail risk."""
    if not before or any(row.keys() != before[0].keys() for row in before+after):
        raise ValueError("incomplete paired rows")
    diffs = []
    for a, b in zip(before, after, strict=True):
        if any(type(v) is not bool for v in (*a.values(), *b.values())):
            raise ValueError("binary outcomes required")
        diffs.append({k: b[k]-a[k] for k in a})
    intervals = summarize(diffs, seed=SEED)
    out = {"scenarios": len(diffs)}
    for k in before[0]:
        delta, lo, hi = intervals[k]
        n, m = sum(row[k] for row in before), sum(row[k] for row in after)
        plus, minus = (sum(row[k] == side for row in diffs) for side in (1, -1))
        out[k] = dict(before=n, after=m, improved=plus, regressed=minus, unchanged_pass=n-minus,
                      unchanged_fail=len(diffs)-n-plus, delta=delta, paired_ci95=[lo, hi],
                      constant_difference=len({r[k] for r in diffs}) == 1)
    return out


def outcomes(row, mode):
    if mode not in MODES:
        raise ValueError("unknown writer condition")
    prefix = "" if mode == "autonomous" else "supplied_"

    def pair(field):
        a, b = (row[k+"_"+prefix+field] for k in ("base", "edit"))
        return {"base_"+field: a, "edit_"+field: b, "both_"+field: a and b}

    result = pair("value")
    if mode == "autonomous":
        result.update(pair("call"))
    if "base_"+prefix+"exact" in row:
        result.update(pair("exact"))
        for label in ("base", "edit"):
            result[label+"_joint"] = result[label+"_value"] and result[label+"_exact"]
        result["both_joint"] = result["both_value"] and result["both_exact"]
    return result


def verify_order(records):
    for index, (variants, record) in enumerate(zip(protocol.scenarios(), records, strict=True)):
        if (record["identity"] != protocol.scenario_id(index, variants)
                or tuple(record["cases"]) != tuple(variants)):
            raise ValueError("scenario identity or variant order changed")


def verify_scenarios(data, panel, engine, historical=False):
    if (any(data[k] != v for k, v in panel.items())
            or tuple(data["scenario_metrics"]) != protocol.FAMILIES
            or tuple(data["families"]) != protocol.FAMILIES):
        raise ValueError("panel or family order changed")
    metrics = data["scenario_metrics"]
    for family, rows in metrics.items():
        if (len(rows) != 28 or any(set(r) != set(protocol.metrics(family)) for r in rows)
                or data["families"][family] != summarize(rows, seed=protocol.VERSION)):
            raise ValueError("incomplete or inconsistent scenario metrics")
    records = [None]*panel["scenarios"] if historical else data["records"]
    if not historical:
        verify_order(records)
    loss_rows = []
    outputs = {f: [] for f in protocol.FAMILIES}
    tapes = {mode: [] for mode in MODES}
    for variants, record in zip(protocol.scenarios(), records, strict=True):
        family = variants["base"].family
        row = metrics[family][len(outputs[family])]
        observed, extra = {}, {}
        for label, case in variants.items():
            if historical:
                observed[label] = {k: row[label+"_"+k] for k in protocol.OUTCOMES}
                continue
            item = record["cases"][label]
            loss_rows.append((case, item["field_nll"]))
            auto, supplied = tape(item["program"]), tape(item["supplied"])
            if supplied is None or any(item[k] not in ("turn", "invalid-control", "budget")
                                       for k in ("stop", "supplied_stop")):
                raise ValueError("invalid supplied condition or termination")
            values = strict_literals(case.text)
            result = dict(program=auto, answer=item["answer"], stop=item["stop"],
                          execution=None if auto is None else asdict(engine.run(auto, values)))
            observed[label] = protocol.score(case, result, supplied, engine.run(supplied, values))
            extra[label+"_supplied_exact"] = item["supplied_stop"] == "turn" and item["supplied_answer"] == case.answer
            tapes["autonomous"].append((case, auto))
            tapes["supplied"].append((case, supplied))
        if (any(type(row[f"{label}_{k}"]) is not bool for label in variants for k in protocol.OUTCOMES)
                or protocol.contrast(observed) != row):
            raise ValueError("scenario outcomes or contrast changed")
        outputs[family].append({**row, **extra})
    decoded = {} if historical else {m: writer_report(tapes[m], engine) for m in MODES}
    if not historical:
        decoded["supplied"]["field_nll"] = loss_summary(loss_rows)
    return outputs, decoded


def original(decisions, losses, tokenizer, engine, historical):
    if decisions["protocol"] != PROTOCOL:
        raise ValueError("unknown decision protocol")
    summary = check_diagnostics(decisions, losses, tokenizer)
    tapes = {m: [] for m in MODES}
    populations = {"no_call": [], "required": []}
    for i, row in enumerate(decisions["cases"]):
        case = event("development", i)
        if not case.program:
            populations["no_call"].append(dict(correct_rejection=not row["called"], exact=row["exact"]))
            continue
        populations["required"].append(dict(call=row["called"], exact=row["exact"],
                                           value=row.get("autonomous_writer", {}).get("correct_value", False),
                                           supplied_value=row["supplied_marker"]["correct_value"],
                                           supplied_exact=row["forced"]["writer"]["exact"]))
        if historical:
            continue
        args = strict_literals(case.text)
        canonical = engine.run(case.program, args)
        for mode in MODES:
            p = tape(row["tapes"][mode])
            tapes[mode].append((case, p))
            if mode == "autonomous" and row["called"] != (p is not None):
                raise ValueError("unmatched call")
            if p is None and mode == "autonomous":
                continue
            key = "supplied_marker" if mode == "supplied" else "autonomous_writer"
            if p is None or compare_program(case, p, engine.run(p, args), canonical, engine) != row[key]:
                raise ValueError("writer receipt mismatch")
    if not historical:
        summary["decoded"] = {m: writer_report(tapes[m], engine) for m in MODES}
        summary["decoded"]["supplied"]["field_nll"] = loss_summary(
            (event("development", i), r["field_nll"]) for i, r in enumerate(decisions["cases"]) if r["required"])
    return populations, summary


def ordered(rows, key):
    items = [r if key == "language" else r[key] for r in rows if key in r]
    if [r["depth"] for r in items] != [1, 2, 3]:
        raise ValueError(f"expected exactly one ordered {key} receipt per depth")
    return items


def compare(before, after, tokenizer, engine, *, historical=False):
    from cahokia.eval.depth_review import compare_documents

    fields = ["evaluation_source", "review_sha256"]
    if not historical:
        fields.extend(["delta_sha256", "mlx", "tokenizer"])
    if (any(k not in before[0] or k not in after[0] or before[0][k] != after[0][k] for k in fields)
            or before[0]["update"] >= after[0]["update"]):
        raise ValueError("evaluator mismatch or reversed checkpoint order")
    panel = protocol.identity(tokenizer, engine)
    result = dict(panel=panel, bootstrap_draws=2000, seed=SEED,
                  order="legacy-implicit-rehearsal" if historical else "explicit-verified", depths={})
    for depth in (1, 2, 3):
        transfer, decisions, audits, docs = [], [], [], []
        for receipt in (before, after):
            groups, decoded = verify_scenarios(ordered(receipt, "transfer")[depth-1], panel, engine, historical)
            transfer.append(groups)
            pop, audit = original(ordered(receipt, "diagnostics")[depth-1], ordered(receipt, "recurrence")[depth-1],
                                  tokenizer, engine, historical)
            decisions.append(pop)
            audits.append(dict(original=audit, transfer=decoded))
            if not historical:
                docs.append(ordered(receipt, "language")[depth-1])
        families = {}
        for family in protocol.FAMILIES:
            families[family] = {m: paired(*[[outcomes(r, m) for r in pin[family]] for pin in transfer])
                                for m in MODES}
        summary = dict(families=families, writer=audits,
                       original={k: paired(*(d[k] for d in decisions)) for k in decisions[0]})
        if docs:
            if (docs[0]["panel"] != docs[1]["panel"] or
                    any(len({r["document_id"] for r in d["documents"]}) != 72
                        or len(d["documents"]) != 72 or not 0 <= d["max_reference_delta"] <= 1e-4 for d in docs)):
                raise ValueError("language panel mismatch")
            summary["language"] = compare_documents(*(d["documents"] for d in docs))
            if set(summary["language"]["by_domain"]) != {"educational", "code", "encyclopedic"}:
                raise ValueError("changed document domains")
        result["depths"][depth] = summary
    return result
