"""Inference-only message interventions on the restored model. No copied parameters or state writes."""

import hashlib
import math
from collections import Counter, defaultdict

from cahokia.compute.integers import strict_literals
from cahokia.config import WIDTH, execution_order
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import event
from cahokia.data.tokenizer import encode_text
from cahokia.eval.depth_review import compare_documents
from cahokia.eval.language import score_documents

VERSION = "ii-channel-derangement-v1"
MODES = ("native", "zero", "permuted")


def permutation(width):
    """Single cycle fixed before scoring. No temporal, cross-prompt or cross-request mixing."""
    order = sorted(range(width), key=lambda i: hashlib.sha256(f"{VERSION}/{i}".encode()).digest())
    indices = [0]*width
    for i, j in zip(order, order[1:]+order[:1], strict=True):
        indices[i] = j
    return indices


class MessageView:
    """Restricted BF16 inference path using the actual mixers, writer, reader and per-invocation slots."""

    def __init__(self, model, mode):
        import mlx.core as mx
        if mode not in MODES:
            raise ValueError("unknown message intervention")
        self.model = model
        self.config = model.config
        self.new_cache = model.new_cache
        self.mode = mode
        self.indices = mx.array(permutation(WIDTH))
        self.stats = defaultdict(Counter)

    def observe(self, j, regions, anchor, message, previous, current):
        import mlx.core as mx
        for name, region in regions.items():
            a, m, p, h = [x[:, region].astype(mx.float32) for x in (anchor, message, previous, current)]
            values = dict(anchor=mx.sum(a*a), message=mx.sum(m*m), prior=mx.sum(p*p),
                          current=mx.sum(h*h), change=mx.sum((h-p)**2), dot=mx.sum(p*h))
            mx.eval(list(values.values()))
            self.stats[f"{name}/pass_{j+1}"].update(dict(elements=a.size, **{k: v.item() for k, v in values.items()}))

    def summary(self):
        return {k: dict(positions=v["elements"]//WIDTH, anchor_rms=math.sqrt(v["anchor"]/v["elements"]),
                        message_rms=math.sqrt(v["message"]/v["elements"]),
                        message_to_anchor=math.sqrt(v["message"]/v["anchor"]),
                        relative_change=math.sqrt(v["change"]/v["prior"]),
                        cosine=v["dot"]/math.sqrt(v["current"]*v["prior"])) for k, v in self.stats.items()}

    def forward(self, tokens, depth, *, clock=None, cache=None, positions=None, execute=None, returns=None,
                regions=None, trace=None, split_delta=False, repeat_return=False):
        import mlx.core as mx
        from cahokia.model import EPSILON
        from cahokia.model.ii import rms

        model = self.model
        dtype = mx.bfloat16
        if tokens.shape[0] != 1 or depth not in (1, 2, 3) or not 0 < tokens.shape[1] <= model.config.context_limit:
            raise ValueError("expected single-sequence review inputs")
        length = tokens.shape[1]
        if (positions is None) != (returns is None and execute is None) or (returns is not None and execute is not None):
            raise ValueError("ambiguous return source")
        if repeat_return:
            # Single verified call, one segment, full causal replay. Never retain across examples.
            if cache is not None or positions is None or execute is not None or returns is None:
                raise ValueError("persistent diagnostic requires a complete supplied prefix")
            pos = positions.item()
            if not 0<=pos<length or tokens[0,pos].item()!=6 or mx.any(tokens[:,pos+1:]<10).item():
                raise ValueError("invalid answer boundary")
        reset = tokens == 0
        segment = mx.cumsum(reset.astype(mx.int32), axis=1)
        offset = 0
        if cache is not None:
            if (cache.model is not model or cache.depth != depth or cache.length+length > cache.capacity
                    or (cache.length and cache.signature != (1, dtype))):
                raise ValueError("cache mismatch")
            offset = cache.position_offset+cache.length
            if cache.length:
                segment = segment+cache.segment
        pending = []
        order = execution_order(depth)

        def blocks(x, start, stop):
            for slot in range(start, stop):
                prior = cache.slots[slot] if cache is not None else None
                block = model.blocks[order[slot]]
                if split_delta and order[slot] == 5 and length > 16:
                    # Offline repair test. Bound real keys per solve without changing the mixer.
                    saved = prior
                    parts = []
                    for i in range(0, length, 16):
                        part, saved = block(x[:, i:i+16], segment[:, i:i+16], reset[:, i:i+16],
                                            saved, offset+i, False)
                        parts.append(part)
                    x = mx.concatenate(parts, axis=1)
                else:
                    x, saved = block(x, segment, reset, prior, offset, False)
                if cache is not None:
                    pending.append(saved)
            return x

        if clock is None:
            clock = mx.zeros((1, 12))
        anchor = blocks(model.input_embeddings(tokens).astype(dtype), 0, 5)
        if trace is not None:
            trace["anchor"] = anchor
        program = result = None
        for j in range(depth):
            step = mx.broadcast_to(mx.array([math.log1p(j), math.sin(j), math.cos(j)]), (1, 3))
            projected = model.clock(mx.concatenate((step, clock), axis=1))
            x = anchor+projected.astype(dtype)[:, None, :]
            if trace is not None:
                trace[f"pass_{j+1}_fp32"] = projected
                trace[f"pass_{j+1}_bf16"] = projected.astype(dtype)
                trace[f"pass_{j+1}_anchor_plus_clock"] = x
            if j:
                previous = h
                message = mx.tanh(model.message).astype(dtype)*rms(previous-anchor)
                if self.mode == "permuted":
                    message = mx.take(message, self.indices, axis=-1)
                elif self.mode == "zero":
                    message = mx.zeros_like(message)
                if trace is not None:
                    trace[f"pass_{j+1}_message"] = message
                x = x+message
                if result is not None:
                    x = x+result
            h = blocks(x, 5+2*j, 7+2*j)
            if trace is not None:
                trace[f"pass_{j+1}_input"] = x
                trace[f"pass_{j+1}_hidden"] = h
            if j and regions:
                self.observe(j, regions, anchor, message, previous, h)
            if not j and positions is not None:
                program = model.writer(rms(h[mx.arange(1), positions]).astype(mx.float32)).reshape(1, 8, 88)
                if execute is not None:
                    returns = execute(program)
                marker = (mx.arange(length) == positions[:, None]) & (tokens == 6)
                if repeat_return:
                    marker = mx.arange(length)[None,:] >= positions[:,None]
                result = mx.where(marker[..., None], model.reader(returns).astype(dtype)[:, None], 0)
        if depth == 1 and result is not None:
            h = h+result
        if trace is not None:
            trace["suffix_input"] = h
        x = blocks(h, len(order)-5, len(order))
        if trace is not None:
            trace["suffix_output"] = x
        if cache is not None:
            cache.segment = segment[:, -1:]
            cache.signature = (1, dtype)
            cache.slots = tuple(pending)
            cache.length += length
        return mx.fast.rms_norm(x, model.final_norm.astype(dtype), EPSILON), program

    def __call__(self, tokens, depth, *, last_only=False, **kwargs):
        import mlx.core as mx
        language = not kwargs
        h, _ = self.forward(tokens, depth, regions={"language": slice(None)} if language else None, **kwargs)
        if language and (self.mode == "native" or depth == 1):
            if not mx.array_equal(h, self.model.hidden(tokens, depth)).item():
                raise ArithmeticError("language control does not reproduce the checkpoint")
        return self.model.logits(h[:, -1:] if last_only else h)


def evaluate(model, dataset, panel, documents, tokenizer, engine, depth, guard):
    import mlx.core as mx
    from cahokia.eval.ii import generate
    from cahokia.eval.ii_diagnostics import forced_answer
    from cahokia.eval.ii_pair import paired

    views = {mode: MessageView(model, mode) for mode in MODES}
    selected = [documents[k] for k in panel["subset"]]
    if len(selected) != 12:
        raise ValueError("missing frozen language subset")
    language = {}
    for mode, view in views.items():
        rows = score_documents(view, dataset, context=1024, depth=depth, documents=selected, check_loss=True)
        language[mode] = []
        for key, row in zip(panel["subset"], rows, strict=True):
            if not abs(row["reference_loss_nats"]-row["loss_nats"])/row["targets"] <= 1e-4:
                raise ArithmeticError("language scorer disagreement")
            language[mode].append(dict(document_id=key, **row))
            guard()
    outcomes = defaultdict(list)
    changed = defaultdict(Counter)
    losses = defaultdict(Counter)
    for i in range(32):
        c = event("development", i)
        reference = generate(model, tokenizer, engine, c.text, c.clock, depth)
        if c.program:
            ids = user_prompt_ids(tokenizer, c.text)
            labels = encode_text(tokenizer, c.answer)
            tokens = mx.array([ids+[6]+labels])
            result = engine.run(c.program, strict_literals(c.text))
            if result.status != "ok" or str(result.value) != c.answer:
                raise ArithmeticError("failed reference program")
            params = dict(positions=mx.array([len(ids)]), clock=mx.array([c.clock.features()]),
                          returns=mx.array([result.features()]))
            regions = dict(prompt=slice(0, len(ids)), marker=slice(len(ids), len(ids)+1),
                           answer=slice(len(ids)+1, None))
            expected, writer = model.forward(tokens, depth, **params)
            _, expected_response = forced_answer(model, tokenizer, c, depth, result)
        for mode, view in views.items():
            obs = generate(view, tokenizer, engine, c.text, c.clock, depth)
            response = obs["answer"], obs["stop"]
            different = response != (reference["answer"], reference["stop"])
            if (mode == "native" or depth == 1) and (different or obs["program"] != reference["program"]):
                raise ArithmeticError("cached control changed behavior")
            changed[mode]["response"] += different
            outcomes[mode].append(dict(exact=response == (c.answer, "turn"),
                                       correct_selection=(obs["program"] is not None) == bool(c.program)))
            if c.program:
                actual, scores = view.forward(tokens, depth, regions=regions, **params)
                if not mx.array_equal(scores, writer).item():
                    raise ArithmeticError("later message affected the fixed-prefix first-pass writer")
                if (mode == "native" or depth == 1) and not mx.array_equal(expected, actual).item():
                    raise ArithmeticError("return path does not reproduce the checkpoint")
                info, response = forced_answer(view, tokenizer, c, depth, result)
                if (mode == "native" or depth == 1) and response != expected_response:
                    raise ArithmeticError("cached return control changed behavior")
                changed[mode]["canonical_response"] += response != expected_response
                losses[mode].update(nll=info["nll"], targets=info["targets"])
                outcomes[mode+"_forced"].append(dict(exact=info["exact"]))
            guard()
    return dict(version=VERSION, panel=panel["fingerprint"], depth=depth, unchanged_writer_cases=16,
                activations={m: v.summary() for m, v in views.items()}, changed=changed, canonical_loss=losses,
                language_nats={m: sum(r["loss_nats"] for r in rows) for m, rows in language.items()},
                language_targets=sum(r["targets"] for r in language["native"]),
                contrasts={m: dict(language=compare_documents(language["native"], language[m]),
                                   autonomous=paired(outcomes["native"], outcomes[m]),
                                   canonical=paired(outcomes["native_forced"], outcomes[m+"_forced"]))
                           for m in MODES[1:]})
