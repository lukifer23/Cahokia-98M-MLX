"""Post-decoding observations of actual calls, paired marker states and free continuations."""

from dataclasses import replace
from math import isfinite

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.compute.program import decode
from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.batch import operands
from cahokia.iii.config import DOC, TURN, SLOTS, fingerprint
from cahokia.iii.execution import Call
from cahokia.iii.inference import intervention, Response
from cahokia.iii.protocol import TOKENS
from cahokia.iii.scoring import grade
from cahokia.iii.tokenizer import exact
from scripts.deliberation import research, semantic, spec
from . import fresh


class Trace(research.Trace):
    """Read both prefix caches and the marker at its real commitment pass."""

    def forward(self, *args, **kwargs):
        if kwargs.get("positions") is not None:
            cache = kwargs["cache"]
            self.early = cache.address_prefix[1][0, -1]
            self.late = cache.refined_prefix[0, -1]
        return super().forward(*args, **kwargs)

    def states(self, when):
        if self.log[when - 1]["commit"] != when or any(q["returned"] for q in self.log[:when]):
            raise ArithmeticError("return leaked into commitment")
        a, b = [self.log[j]["output"][0, -1].astype(mx.float32) for j in (0, when - 1)]
        mix = a + mx.tanh(self.net.refiner.mix) * (b - a)
        return dict(
            first_prompt=self.early.astype(mx.float32),
            commit_prompt=self.late.astype(mx.float32),
            first_marker=a,
            commit_marker=b,
            writer_input=mix,
        )

    def programs(self, e, reply, when):
        call = reply.execution
        if call is None:
            if self.selected is not None:
                raise ValueError("missing execution")
            return None
        scores = self.log[when - 1]
        if (
            scores["commit"] != when
            or self.selected is None
            or not mx.array_equal(scores["selected"], self.selected).item()
            or not mx.array_equal(scores["raw"], self.raw).item()
        ):
            raise ValueError("unmatched invoked writer")
        choices = {
            k: decode(scores[k][0].tolist(), len(operands(e)))
            for k in ("raw", "blended", "selected")
        }
        if choices["selected"] != call.program:
            raise ValueError("recorded program differs from decoder")
        return choices


def distances(left, right):
    out = {}
    for k, a in left.items():
        b = right[k]
        an, bn = mx.linalg.norm(a), mx.linalg.norm(b)
        delta = mx.linalg.norm(a - b)
        rel, cos = mx.stack(
            [delta / mx.maximum(an, 1e-9), mx.sum(a * b) / mx.maximum(an * bn, 1e-9)]
        ).tolist()
        if not all(map(isfinite, (rel, cos))):
            raise ArithmeticError("nonfinite representation")
        out[k] = dict(relative=rel, cosine=cos)
    return out


def requests(groups, practical):
    for i, group in enumerate((*groups, practical)):
        for e in group:
            yield i, e, "autonomous", 3
            if e.required:
                yield i, e, "marker", 3
                yield i, e, "verified", 3
            if e.family == "revised" and ".difference." in e.member:
                yield i, e, "opposite", 3
                for depth in (1, 2):
                    yield i, e, "autonomous", depth
                    yield i, e, "marker", depth


def opposite(e):
    ((op, a, b),) = e.program
    if op != 3 or a == b or not int(e.answer):
        raise ValueError("not a signed contrast")
    return replace(e, answer=str(-int(e.answer)), program=((3, b, a),))


def score(e, reply, engine):
    expected = opposite(e).answer if reply.condition == "opposite" else None
    s = grade(e, reply, engine, expected=expected)
    call = reply.execution
    tape = call.program if call is not None else None
    result = call.result if call is not None else None
    if s["writer"] is not None:
        # The historical grade also records a logical end. It is not a ninth opcode.
        s["writer"] = s["writer"][:SLOTS]
    finding = (
        semantic.classify(e, s, tape, engine)
        if e.required and reply.condition in ("autonomous", "marker")
        else None
    )
    return dict(
        program=tape,
        score=s,
        finding=finding,
        read=result is not None
        and result.status == "ok"
        and reply.stop == "turn"
        and reply.text == str(result.value),
        returned=None if result is None else fingerprint(result.features()),
    )


def continuation(net, tok, prompt, guard):
    """Greedy raw document continuation at language depth. Never execute output."""
    prefix = [DOC, *exact(tok, prompt)]
    cache = net.new_cache(2, len(prefix) + fresh.COMPLETION_LIMIT)
    output = []
    x = mx.array([prefix])
    for j in range(fresh.COMPLETION_LIMIT):
        if j % 4 == 0:
            guard()
        result = net.forward(x, 2, dtype=mx.bfloat16, cache=cache)
        logits = net.logits(result.hidden[0, -1]).astype(mx.float32)
        token = mx.where(mx.all(mx.isfinite(logits)), mx.argmax(logits).astype(mx.int32), -1).item()
        if not 0 <= token < net.config.model.vocab:
            raise ArithmeticError("invalid natural generation")
        output.append(token)
        if token < len(CONTROLS):
            break
        x = mx.array([[token]])
    return dict(
        prefix=fingerprint(prefix),
        tokens=output,
        text=tok.decode(output, skip_special_tokens=False),
    )


def movement(net, origin):
    """Per tensor relative and absolute displacement from the same migrated weights."""
    from cahokia.iii.snapshots import FILES

    before = mx.load(str(origin.pin / FILES[0]))
    after = dict(tree_flatten(net.trainable_parameters()))
    if before.keys() != after.keys():
        raise ValueError("different parameter inventory")
    out = {}
    for k in net.config.model.additions():
        a, b = before[k], after[k]
        start, end, delta = mx.stack([mx.linalg.norm(v) for v in (a, b, b - a)]).tolist()
        if not start > 0 or not all(map(isfinite, (start, end, delta))):
            raise ArithmeticError("invalid movement")
        out[k] = dict(n=b.size, start=start, end=end, delta=delta, relative=delta / start)
    return out


def measure(net, tok, engine, data, origin, guard, show):
    groups, practical, prompts = fresh.unpack(data)
    results = []
    paired = {}
    for idx, (i, e, kind, depth) in enumerate(requests(groups, practical)):
        if idx % 128 == 0:
            show("fresh", observations=idx, roots=i, depth=depth)
        trace = Trace(net)
        reply = intervention(
            trace,
            tok,
            engine,
            e,
            kind,
            depth=depth,
            limit=TOKENS,
            guard=guard,
            other=opposite(e) if kind == "opposite" else None,
        )
        when = net.commit(depth)
        extra = {}
        if e.family == "revised" and kind == "marker" and depth == 3:
            flip, key = e.member.split(".", 1)
            current = trace.states(when)
            if flip == "0":
                paired[i, key] = current
            else:
                extra["display"] = distances(paired.pop((i, key)), current)
        results.append(
            dict(
                root=i,
                identity=e.root,
                member=e.member,
                depth=depth,
                condition=kind,
                first=reply.first,
                tokens=list(reply.tokens),
                commit=when,
                stages=trace.programs(e, reply, when),
                trace=trace.evidence(e, reply, when, ()),
                **score(e, reply, engine),
                **extra,
            )
        )
    if paired:
        raise ValueError("unpaired display")
    free = {k: continuation(net, tok, prompt, guard) for k, prompt in prompts.items()}
    return dict(rows=results, free=free, displacement=movement(net, origin))


def replay(observed, data, tok, engine, guard):
    """Reexecute only the archived bounded tape on the very same request and regrade its tokens."""
    groups, practical, prompts = fresh.unpack(data)
    rows = observed["rows"]
    cases = requests(groups, practical)
    for idx, ((i, e, kind, depth), r) in enumerate(zip(cases, rows, strict=True)):
        if idx % 64 == 0:
            guard()
        s = r["score"]
        start = r["first"]
        tokens = tuple(r["tokens"])
        stop = s["stop"]
        ctrl = s["control"]
        when = spec.commitment(depth)
        display = (
            e.family == "revised" and kind == "marker" and depth == 3 and e.member.startswith("1.")
        )
        if (
            (r["root"], r["identity"], r["member"], r["depth"], r["condition"])
            != (i, e.root, e.member, depth, kind)
            or r["commit"] != when
            or display != ("display" in r)
            or not 0 < s["seconds"] < float("inf")
            or not all(isfinite(s[k]) for k in ("margin", "turn", "marker"))
            or not 0 <= s["marker"] <= 1
            or not 0 <= s["turn"] <= 1
            or len(tokens) > TOKENS
            or any(not len(CONTROLS) <= v < tok.get_vocab_size() for v in tokens)
            or stop not in ("turn", "length", "invalid")
            or (ctrl == TURN) != (stop == "turn")
            or (ctrl is None) != (stop == "length")
            or (len(tokens) == TOKENS) != (stop == "length")
            or ctrl is not None
            and not 0 <= ctrl < len(CONTROLS)
        ):
            raise ValueError("unmatched decoder or request")
        tape = None if r["program"] is None else tuple(map(tuple, r["program"]))
        call = None if tape is None else Call(tape, engine.run(tape, operands(e)))
        if (
            (call is None) != (r["stages"] is None)
            or call is not None
            and fingerprint(r["stages"]["selected"]) != fingerprint(tape)
        ):
            raise ValueError("incorrect selection trace")
        reply = Response(
            kind,
            tok.decode(list(tokens), skip_special_tokens=False),
            tokens,
            stop,
            ctrl,
            start,
            s["marker"],
            s["margin"],
            s["turn"],
            call,
            s["seconds"],
        )
        check = score(e, reply, engine)
        if fingerprint({k: r[k] for k in check}) != fingerprint(check):
            raise ArithmeticError("mismatched execution, exact output or proof")
        if e.required and (kind != "autonomous" or call is not None):
            if r["trace"]["commit"] != when or len(r["trace"]["passes"]) != depth:
                raise ValueError("incorrect marker pass")
    if len(rows) != 5906 or set(observed["free"]) != set(prompts):
        raise ValueError("incomplete observations")
    for k, prompt in prompts.items():
        rec = observed["free"][k]
        ids = rec["tokens"]
        if (
            rec["prefix"] != fingerprint([DOC, *exact(tok, prompt)])
            or not 1 <= len(ids) <= fresh.COMPLETION_LIMIT
            or any(t < len(CONTROLS) for t in ids[:-1])
            or len(ids) < fresh.COMPLETION_LIMIT
            and ids[-1] >= len(CONTROLS)
            or tok.decode(ids, skip_special_tokens=False) != rec["text"]
        ):
            raise ValueError("incomplete bounded generation")
    return groups
