"""Original decode path, retained invocations and independent WASM replay. No fits."""

from math import isfinite

import mlx.core as mx

from cahokia.iii.batch import operands
from cahokia.iii.config import ADDRESSES, OPS, fingerprint
from cahokia.iii.execution import Call
from cahokia.iii.inference import intervention, Response
from cahokia.iii.protocol import TOKENS
from cahokia.iii.scoring import grade
from cahokia.iii.tokenizer import answer_ids
from scripts.confluence_analysis.behavior import margin
from . import checks, semantic


class Trace:
    """Read intermediate tensors only after the timed unrestricted decoder returns."""

    def __init__(self, net):
        self.net = net
        self.new_cache = net.new_cache
        self.log = []
        self.first = None
        self.selected = None
        self.raw = None

    def logits(self, hidden):
        value = self.net.logits(hidden)
        if self.first is None:
            self.first = value
        return value

    def forward(self, *args, **kw):
        if kw.get("positions") is None:
            return self.net.forward(*args, **kw)
        fn = kw.get("execute")
        if fn is not None:

            def observe(scores):
                if self.selected is not None:
                    raise ArithmeticError("duplicate writer dispatch")
                self.selected = scores
                return fn(scores)

            kw["execute"] = observe
        result = self.net.forward(*args, trace=self.log, **kw)
        self.raw = result.writer
        return result

    def evidence(self, event, reply, when, ids):
        out = {}
        if event.family == "elapsed":
            yes, no, unknown = self.first.astype(mx.float32)[mx.array(ids)].tolist()
            out.update(yes_minus_no=yes - no, missing_margin=unknown - max(yes, no))
        if not event.required:
            return out
        if reply.condition == "autonomous" and reply.execution is None:
            return out

        def norm(v):
            return mx.linalg.norm(v[0, -1].astype(mx.float32)).item()

        out.update(
            commit=when,
            passes=[
                dict(
                    hidden=norm(x["output"]),
                    message=norm(x["message"]) if x["message"] is not None else None,
                )
                for x in self.log
            ],
        )
        if when < len(self.log):
            rec = self.log[when]
            x = rec["anchor"] + rec["conditioning"]
            delta = rec["source"] - (x + rec["message"].astype(x.dtype))
            out["bridge"] = norm(delta)
        if self.selected is not None:
            raw = self.raw[0, 0].tolist()
            final = self.selected[0, 0].tolist()
            inherited = self.log[when - 1].get("blended")
            blend = inherited[0, 0].tolist() if inherited is not None else final
            if any(len(row) != OPS + 2 * ADDRESSES for row in (raw, blend, final)):
                raise ValueError("wrong field trace")
            op, a, b = event.program[0]
            eligible = (*range(len(operands(event))), *range(32, 40))

            def first(row):
                def operand(start, target):
                    values = row[start : start + ADDRESSES]
                    return dict(
                        choice=max(eligible, key=values.__getitem__),
                        margin=margin(values, target, eligible),
                    )

                return dict(
                    op=margin(row, op, range(OPS)),
                    left=operand(OPS, a),
                    right=operand(OPS + ADDRESSES, b),
                )

            out.update(raw=first(raw), blend=first(blend), final=first(final))
        return out


def requests(groups, mode):
    if mode not in ("primary", "early", "short"):
        raise ValueError("unknown frozen timing intervention")
    for i, g in enumerate(groups):
        for e in g:
            if not e.required and mode != "primary":
                continue
            if mode != "short":
                yield i, e, "autonomous"
            if e.required:
                yield i, e, "marker"
                yield i, e, "verified"


def collect(net, tok, engine, groups, mode, guard, show):
    depth = 2 if mode == "short" else 3
    when = net.commit(depth) if hasattr(net, "commit") else 1
    ids = [answer_ids(tok, s)[0] for s in ("yes", "no", "unknown")]
    if len(set(ids)) != 3:
        raise ValueError("first token margin ambiguous")
    results = []
    for i, e, condition in requests(groups, mode):
        if len(results) % 128 == 0:
            show("independent-" + mode, roots=i, observations=len(results), depth=depth)
        trace = Trace(net)
        reply = intervention(
            trace, tok, engine, e, condition, depth=depth, limit=TOKENS, guard=guard
        )
        score = grade(e, reply, engine)
        call = reply.execution
        tape = call.program if call is not None else None
        if (call is not None) != (trace.selected is not None) or not 0 < reply.seconds < float(
            "inf"
        ):
            raise ArithmeticError("missing invocation or duration")
        finding = None
        if e.required and condition != "verified":
            finding = semantic.classify(e, score, tape, engine)
        payload = call.result if call is not None else None
        results.append(
            dict(
                root=i,
                identity=e.root,
                member=e.member,
                mode=mode,
                depth=depth,
                condition=condition,
                read=payload is not None
                and payload.status == "ok"
                and reply.stop == "turn"
                and str(payload.value) == reply.text,
                returned=fingerprint(payload.features()) if payload is not None else None,
                first=reply.first,
                tokens=list(reply.tokens),
                program=tape,
                score=score,
                trace=trace.evidence(e, reply, when, ids),
                finding=finding,
            )
        )
    if len(results) != {"primary": 7488, "early": 4224, "short": 2816}[mode]:
        raise ValueError("lost independent research cases")
    return results


def measure(net, b, engine, groups, candidate, guard, show):
    tok = b.corpus.tokenizer
    result = dict(primary=collect(net, tok, engine, groups, "primary", guard, show))
    if candidate:
        early = checks.variant(b, net, early=True)
        for name in ("early", "short"):
            result[name] = collect(early, tok, engine, groups, name, guard, show)
    return result


def replay(records, groups, tok, engine, guard, candidate):
    expected = {"primary", "early", "short"} if candidate else {"primary"}
    if set(records) != expected:
        raise ValueError("unmatched frozen contrasts")
    for mode, rows in records.items():
        for n, ((i, e, kind), r) in enumerate(zip(requests(groups, mode), rows, strict=True)):
            if n % 64 == 0:
                guard()
            s = r["score"]
            if (
                (r["root"], r["identity"], r["member"], r["mode"], r["condition"])
                != (i, e.root, e.member, mode, kind)
                or r["depth"] != (2 if mode == "short" else 3)
                or not 0 < s["seconds"] < float("inf")
                or not all(isfinite(s[k]) for k in ("marker", "turn", "margin"))
                or len(r["tokens"]) > TOKENS
            ):
                raise ValueError("different request or decoding limit")
            tape = None if r["program"] is None else tuple(map(tuple, r["program"]))
            call = None if tape is None else Call(tape, engine.run(tape, operands(e)))
            text = tok.decode(r["tokens"], skip_special_tokens=False)
            reply = Response(
                kind,
                text,
                tuple(r["tokens"]),
                s["stop"],
                s["control"],
                r["first"],
                s["marker"],
                s["margin"],
                s["turn"],
                call,
                s["seconds"],
            )
            actual = grade(e, reply, engine)
            finding = (
                semantic.classify(e, actual, tape, engine)
                if e.required and kind != "verified"
                else None
            )
            read = (
                call is not None
                and call.result.status == "ok"
                and reply.stop == "turn"
                and str(call.result.value) == text
            )
            if (
                actual != s
                or fingerprint(finding) != fingerprint(r["finding"])
                or r["read"] != read
                or r["returned"] != (None if call is None else fingerprint(call.result.features()))
            ):
                raise ArithmeticError(
                    "independent program, output or returned-feature disagreement"
                )
            if "commit" in r["trace"] and (
                r["trace"]["commit"] != (2 if candidate and mode == "primary" else 1)
                or len(r["trace"]["passes"]) != r["depth"]
            ):
                raise ValueError("incorrect timing")
