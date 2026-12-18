"""Recheck the registered 'probed' classification from authenticated native rows. No inference."""

from collections import Counter, defaultdict
from itertools import product
from math import prod

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import support
from cahokia.iii.scoring import writer_counts, VALID
from scripts.iii_native_cases import joined
from scripts.iii_program_audit import audit

CATEGORIES = (
    "reference",
    "structural",
    "counterfactual",
    "unresolved",
    "inequivalent",
    "unavailable",
)


def recorded(record, programs):
    """Only index a program after matching its exact invocation in the native receipt."""
    saved = {}
    if programs is None:
        return saved
    expected = {
        (i, r["member"]): r
        for i, g in enumerate(record["roots"])
        for r in g["rows"]
        if r["condition"] == "marker"
    }
    if len(expected) != 1408:
        raise ValueError("wrong program denominator")
    for cell in programs["observations"]:
        row = expected.pop((cell["root"], cell["member"]))
        t = cell["trace"]
        tape = tuple(map(tuple, t["tape"]))
        key = fingerprint(tape)
        if (
            key != row["tape"]
            or row["output"] != t["response_id"]
            or any(row[k] != t[k] for k in ("valid", "exact", "margin"))
            or t["supported"] != row["robust"]
            or (key in saved and saved[key] != tape)
        ):
            raise ValueError("unbound Standard trace")
        saved[key] = tape
    if expected:
        raise ValueError("incomplete Standard traces")
    return saved


def traced_fields(row, event):
    """An explicit HALT and the equality flags can leave only a few possible short tapes.

    Check only valid decodings from the recorded opcode sequence, retaining an exact digest
    match. Missing or broad field evidence is left unassigned.
    """
    fields = row["writer"]
    end = next((j for j, v in enumerate(fields) if v["chosen"] == 0), None)
    if not end or end > len(event.program):
        return None
    slots = (*range(len(operands(event))), *range(32, 40))
    choices = []
    for (_, left_ref, right_ref), f in zip(event.program[:end], fields[:end], strict=True):
        code = f["chosen"]
        left = [i for i in slots if (i == left_ref) == f["left"]]
        right = [32] if code == 1 else [i for i in slots if (i == right_ref) == f["right"]]
        choices.append([(code, x, y) for x in left for y in right])
    if prod(len(v) for v in choices) > 4096:
        return None
    return next((t for t in product(*choices) if fingerprint(t) == row["tape"]), None)


def classification(engine, event, row, known, direct_trace):
    key = row["tape"]
    program = known.get(key)
    method = "trace" if direct_trace else "matched_digest"
    if program is None:
        if direct_trace:
            raise ValueError("missing native marker trace")
        program = traced_fields(row, event)
        if program is None:
            return "unavailable", "missing"
        method = "verified_fields"
    xs = operands(event)
    result = engine.run(program, xs)
    if (
        fingerprint(program) != key
        or writer_counts(event.program, program) != row["writer"]
        or result.status != "ok"
        or str(result.value) != event.answer
        or support(engine, event.program, program, xs) != row["equivalent"]
    ):
        raise ValueError("unreproducible archived program")
    finding = audit(engine, event.program, program, xs)
    if finding.category == "inequivalent" and finding.witness is None:
        raise ValueError("missing WASM counterexample")
    return finding.category, method


def panel(record, split, saved, *, direct_trace):
    """Deduplicate repeated calculations privately, but retain both response denominators."""
    engine = DecimalEngine()
    counts = defaultdict(Counter)
    for group, events, rows in joined(record, split):
        family = group["family"]
        for e in events:
            if not e.required:
                continue
            auto, marker = (rows[e.member, k] for k in ("autonomous", "marker"))
            if auto["called"] and any(
                auto[k] != marker[k]
                for k in ("tape", "writer", "equivalent", "output", "robust", "exact")
            ):
                raise ValueError("autonomous and supplied calls disagree")
            if marker["equivalent"] == "probed":
                outcome, source = classification(engine, e, marker, saved, direct_trace)
            for kind, row in (("autonomous", auto), ("marker", marker)):
                legacy = row["equivalent"]
                if row["robust"] != (legacy in VALID) or (legacy is not None) != row["computed"]:
                    raise ValueError("wrong registered support")
                labels = ["all", family]
                if family == "reduction":
                    labels.append(family + "/" + e.member)
                for label in labels:
                    c = counts[kind + "/" + label]
                    c.update(
                        n=1,
                        registered=int(row["robust"]),
                        joint=int(row["robust"] and row["exact"]),
                    )
                    if legacy != "probed":
                        continue
                    c["probed"] += 1
                    c["source/" + source] += 1
                    c["result/" + outcome] += 1
                    if row["exact"]:
                        c["probed_exact"] += 1
                        c["exact/" + outcome] += 1
    stats = dict(counts)
    verify(stats)
    return stats


def verify(stats):
    for key, c in stats.items():
        if (
            any(type(v) is not int or v < 0 for v in c.values())
            or not 0 <= c.get("probed_exact", 0) <= c["joint"] <= c["registered"] <= c["n"]
            or c.get("probed", 0) > c["registered"]
            or sum(c.get("result/" + v, 0) for v in CATEGORIES) != c.get("probed", 0)
            or sum(c.get("exact/" + v, 0) for v in CATEGORIES) != c.get("probed_exact", 0)
            or any(c.get("exact/" + v, 0) > c.get("result/" + v, 0) for v in CATEGORIES)
            or sum(
                c.get("source/" + k, 0)
                for k in ("missing", "trace", "matched_digest", "verified_fields")
            )
            != c.get("probed", 0)
            or c.get("source/missing", 0) != c.get("result/unavailable", 0)
        ):
            raise ValueError("inconsistent supplemental counts")
    for kind in ("autonomous", "marker"):
        for tag, names, n in (
            (
                "all",
                [
                    k.split("/")[1]
                    for k in stats
                    if k.startswith(kind + "/") and k.count("/") == 1 and k != kind + "/all"
                ],
                1408,
            ),
            ("reduction", ["reduction/" + s for s in ("base", "edit", "span", "sum")], 256),
        ):
            values = Counter()
            for name in names:
                values.update(stats[kind + "/" + name])
            v = stats[kind + "/" + tag]
            if v["n"] != n or dict(values) != dict(v):
                raise ValueError("unmatched family totals")
