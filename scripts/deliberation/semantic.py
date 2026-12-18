"""Keep historical support intact and re-execute each observed native tape separately."""

from collections import Counter, defaultdict
from dataclasses import asdict
from statistics import fmean

from cahokia.compute.program import decode
from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import support
from cahokia.iii.protocol import panel
from scripts.iii_program_audit import audit
from scripts.iii_binding_coverage import KEYWORD

PROVEN = ("reference", "structural")


class Capture:
    """Observe the same scores passed to the actual dispatch, never make a second model call."""

    def __init__(self, model):
        self.model = model
        self.scores = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def forward(self, *args, **opts):
        dispatch = opts.get("execute")
        if dispatch is not None:

            def capture(scores):
                self.scores.append(scores[0])
                return dispatch(scores)

            opts["execute"] = capture
        return self.model.forward(*args, **opts)

    def drain(self):
        # Transfer only the scores of a single root, outside the measured decoder interval.
        values = [rows.tolist() for rows in self.scores]
        self.scores.clear()
        return values


def recover(plans, record, observed):
    saved = {}
    for g, root, scores in zip(plans, record["roots"], observed, strict=True):
        members = {e.member: e for e in g.events}
        invoked = [row for row in root["rows"] if row["tape"] is not None]
        for row, fields in zip(invoked, scores, strict=True):
            tape = decode(fields, len(operands(members[row["member"]])))
            digest = fingerprint(tape)
            if digest != row["tape"] or digest in saved and saved[digest] != tape:
                raise ArithmeticError("recorded scores do not reproduce the native invocation")
            saved[digest] = tape
    return saved


def classify(e, row, tape, engine):
    if not e.required or row["condition"] not in ("autonomous", "marker"):
        raise ValueError("missing executable reference")
    if row["tape"] is None:
        if row["called"] or row["condition"] == "marker" or row["computed"] or tape is not None:
            raise ValueError("missing program evidence")
        return dict(category="declined", trials=0, witness=None)
    if tape is None or fingerprint(tape) != row["tape"]:
        raise ValueError("different invoked instructions")
    xs = operands(e)
    result = engine.run(tape, xs)
    correct = result.status == "ok" and str(result.value) == e.answer
    if (
        result.status != row["status"]
        or correct != row["computed"]
        or (support(engine, e.program, tape, xs) if correct else None) != row["equivalent"]
    ):
        raise ValueError("different native execution or support")
    finding = audit(engine, e.program, tape, xs)
    if finding.category == "inequivalent" and finding.witness is None:
        raise ValueError("missing counterexample")
    return asdict(finding)


def recount(plans, record, saved, engine, guard):
    counts = defaultdict(Counter)
    routing = defaultdict(list)
    audit_rows = []
    for k, (g, root) in enumerate(zip(plans, record["roots"], strict=True)):
        if k % 16 == 0:
            guard()
        if g.identity != root["scenario"]:
            raise ValueError("different review roots")
        members = {e.member: e for e in g.events}
        for row in root["rows"]:
            condition = row["condition"]
            if condition not in ("autonomous", "marker"):
                continue
            e = members[row["member"]]
            if condition == "autonomous":
                cue = int(bool(KEYWORD.search(e.text.lower())))
                task = "required" if e.required else "direct"
                for name in ("all", e.family):
                    routing[f"{task}/{name}/{cue}"].append(row)
            if not e.required:
                continue
            tape = tuple(map(tuple, saved[row["tape"]])) if row["tape"] is not None else None
            found = classify(e, row, tape, engine)
            category = found["category"]
            audit_rows.append(dict(root=k, member=e.member, condition=condition, **found))
            for name in ("all", e.family):
                s = counts[f"{condition}/{name}"]
                s.update(
                    n=1,
                    historical=int(row["robust"] and row["exact"]),
                    proven=int(category in PROVEN and row["exact"]),
                    finite=int(category == "counterfactual" and row["exact"]),
                )
                s["audit/" + category] += 1
                if row["equivalent"] == "probed":
                    s["probed/" + category] += 1
    if any(counts[k + "/all"]["n"] != 1408 for k in ("autonomous", "marker")):
        raise ValueError("missing program audit opportunities")
    rates = {
        k: dict(
            n=len(v),
            calls=sum(r["called"] for r in v),
            probability=fmean(r["marker"] for r in v),
            margin=fmean(r["margin"] for r in v),
        )
        for k, v in routing.items()
    }
    return dict(counts=dict(counts), routing=rates, findings=audit_rows, programs=saved)


def check(net, tok, engine, protocol, record, observed, guard):
    plans = panel(net.config, tok, engine, protocol)
    saved = recover(plans, record, observed)
    return recount(plans, record, saved, engine, guard)
