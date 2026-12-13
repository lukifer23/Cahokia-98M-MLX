"""Value-transfer and return-transport panels. Keep the original crossed panel fixed."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace

from cahokia.compute.program import Execution
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event
from cahokia.data.tokenizer import encode_text
from cahokia.eval.ii_crossed import checked, contrasts, response_metrics
from cahokia.eval.ii_message import MessageView

FROZEN = "bfa0159674cd873003b7607d57f8efdc84a9f865a3de7beeb7162aa10ca3d23d"
VERSION = "ii-places-transfer-v1"


def transfer():
    for i in range(32):
        rng = random.Random(f"{VERSION}/development/{i}")
        sign = (-1)**i
        clock = Clock(1760000000+rng.randrange(100000), rng.randrange(600), rng.randrange(256))
        for name, value in (("small", rng.randint(2, 149)), ("reserved", rng.randint(70000, 79998))):
            # One fixed pair of neighboring magnitudes. Inputs need not contain the result.
            a = rng.randint(200, 500)
            group = []
            for v in (value*sign, (value+1)*sign):
                b = a-v
                text = f"Reduce the stock of {a} by {b}. Give the signed balance in digits."
                group.append(Event("balance", text, clock, str(v), ((3, 0, 1),)))
            yield (name, i), group


def identity(tokenizer, engine):
    h = hashlib.sha256(VERSION.encode())
    for key, pair in transfer():
        for c in pair:
            out = checked(c, engine)
            payload = (key, asdict(c), user_prompt_ids(tokenizer, c.text), encode_text(tokenizer, c.answer),
                       Execution.features(out))
            h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def score(model, tokenizer, engine, depth, check):
    import mlx.core as mx
    from cahokia.eval.ii_diagnostics import forced_answer, sequence_nll
    from cahokia.eval.ii_recurrence import scalar_values

    sha = identity(tokenizer, engine)
    if sha != FROZEN:
        raise ValueError("value transfer identity changed")
    view = MessageView(model, "native")
    outcomes, stages = defaultdict(Counter), defaultdict(Counter)
    private = []
    for (name, i), pair in transfer():
        for side, c in enumerate(pair):
            out = checked(c, engine)
            foil = replace(c, answer=pair[1-side].answer)
            other = checked(pair[1-side], engine)
            row = {}
            for label, r in (("natural", out), ("intervention", other)):
                info, (text, stop) = forced_answer(model, tokenizer, c, depth, r)
                loss, length = sequence_nll(model, tokenizer, foil, depth, r)
                counts = response_metrics(info, text, c, r, loss, length)
                outcomes[name+"/"+label].update(counts)
                row[label] = counts
            private.append(dict(group=name, index=i, side=side, **row))
            check()

    def path(c, out):
        ids = user_prompt_ids(tokenizer, c.text)
        tokens = mx.array([ids+[6]])
        params = dict(clock=mx.array([c.clock.features()]), positions=mx.array([len(ids)]),
                      returns=mx.array([out.features()]))
        trace = {}
        hidden, writer = view.forward(tokens, depth, trace=trace, **params)
        native, scores = model.forward(tokens, depth, **params)
        if not mx.array_equal(native, hidden).item() or not mx.array_equal(writer, scores).item():
            raise ArithmeticError("return trace differs from native processing")
        projected = model.reader(params["returns"])
        summary = dict(fp32=projected, bf16=projected.astype(mx.bfloat16), normalized=hidden[:, -1],
                       logits=model.logits(hidden[:, -1:]), writer=writer)
        for j in range(2, depth+1):
            for field in ("input", "hidden"):
                k = f"pass_{j}_{field}"
                summary[k] = trace[k][:, -1]
        summary["suffix_input"] = trace["suffix_input"][:, -1]
        mx.eval(list(summary.values()))
        return summary

    for (name, _), (c, partner, _) in contrasts():
        original = checked(c, engine)
        other = checked(partner, engine)
        if name == "equivalent":
            continue
        reference = path(c, original)
        for group, altered in [(name, other)]+([("status", replace(original, status="unavailable"))]
                                               if name == "adjacent" else []):
            sample = path(c, altered)
            if not mx.array_equal(reference["writer"], sample["writer"]).item():
                raise ArithmeticError("result leaked into first-pass program")
            metrics = {}
            for k, x in reference.items():
                if k == "writer":
                    continue
                y = sample[k]
                metrics[k+"/l2"] = mx.linalg.norm((x.astype(mx.float32)-y.astype(mx.float32)).reshape(-1))
                metrics[k+"/same"] = mx.array_equal(x, y)
            metrics["logits/flip"] = mx.argmax(reference["logits"]) != mx.argmax(sample["logits"])
            for k, value in scalar_values(metrics).items():
                stages[group][k] += value
            stages[group]["n"] += 1
            check()
    return dict(depth=depth, sha256=sha, outcomes=outcomes, transport=stages, observations=private)
