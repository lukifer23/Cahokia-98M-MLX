"""Localize the production cache test including positions outside the objective."""

import mlx.core as mx

from cahokia.eval.ii_numerics import relative


def compare(model, example, index, depth, *, precision, sequential):
    # Event batches also supervise the marker. Supplied-answer batches start one
    # position later and carry a divergence index instead of writer fields.
    tokens, _, mask, clock, marker, returns = [v[index:index+1] for v in example[:6]]
    pos = marker.item()
    end = max(i+1 for i, active in enumerate(mask[0].tolist()) if active)
    options = dict(clock=clock, dtype=mx.float32 if precision=="fp32" else mx.bfloat16, reference=sequential)
    args = dict(positions=marker, returns=returns)
    full, writer = model.forward(tokens, depth, **args, **options)
    cache = model.new_cache(depth, capacity=tokens.shape[1])
    prefix = model.hidden(tokens[:, :pos], depth, cache=cache, **options)
    mid, cached = model.forward(tokens[:, pos:pos+1], depth, positions=mx.array([0]),
                                returns=returns, cache=cache, **options)
    tail = model.hidden(tokens[:, pos+1:], depth, cache=cache, **options)
    joined = mx.concatenate((prefix, mid, tail), axis=1)
    delta = relative(full, joined)
    w = relative(writer, cached)
    # Independently check future-label invariance and document isolation in the native path.
    altered = mx.concatenate((tokens[:, :pos+1], mx.full((1, 127-pos), 11, mx.int32)), axis=1)
    future, other = model.forward(altered, depth, **args, **options)
    if not mx.array_equal(writer, other).item() or not mx.array_equal(full[:, :pos+1], future[:, :pos+1]).item():
        raise ArithmeticError("future token affected the marker")
    reset = mx.concatenate((tokens[:, :38], mx.array([[0]]), tokens[:, 39:]), axis=1)
    changed = mx.concatenate((mx.full((1, 38), 12, mx.int32), reset[:, 38:]), axis=1)
    if not mx.array_equal(model.hidden(reset, depth, **options)[:, 38:],
                          model.hidden(changed, depth, **options)[:, 38:]).item():
        raise ArithmeticError("packed reset leakage")
    return dict(depth=depth, precision=precision, explicit=sequential, full=delta, writer=w,
                passed=max(delta,w)<.05, marker=relative(full[:, pos], mid[:, 0]),
                prefix=relative(full[:, :pos], prefix), active=relative(full[:, :end], joined[:, :end]),
                answer=relative(full[:, pos:end], joined[:, pos:end]),
                padding=relative(full[:, end:], joined[:, end:]), active_positions=end)


def localize(model, example, check):
    rows = []
    for precision, explicit in (("bf16", False), ("fp32", False), ("bf16", True), ("fp32", True)):
        for depth in (1, 2, 3):
            result = compare(model, example, 0, depth, precision=precision, sequential=explicit)
            rows.append(result)
            check()
    return rows


def isolate_delta(model, example, *, backward=False):
    """Replay block 5's actual inputs with one changed factor, the size of the triangular solve."""
    import math
    from cahokia.model import delta
    from cahokia.model.ii import rms

    tokens, _, mask, clock, marker, payload, _, _ = [a[:1] for a in example]
    length = tokens.shape[1]
    reset = tokens == 0
    segment = mx.cumsum(reset.astype(mx.int32), axis=1)
    x = model.input_embeddings(tokens).astype(mx.bfloat16)
    for block in model.blocks[:5]:
        x = block(x, segment, reset, None, 0, False)[0]
    step = mx.array([[0., 0., 1.]])
    x = x + model.clock(mx.concatenate((step, clock), axis=1)).astype(x.dtype)[:, None]
    block = model.blocks[5]
    z = rms(x)
    q, k, v = [f(z).reshape(1, length, -1, 64).transpose(0, 2, 1, 3) for f in (block.q, block.k, block.v)]
    u = z[..., block._gate_start:block._gate_start+64].astype(mx.float32)
    bias = -mx.log(mx.exp(math.log(2) / mx.array([16., 64., 256.] * 4))-1)
    a = (u[..., :32] @ block.gate[0]+bias).swapaxes(1, 2)
    b = (u[..., 32:] @ block.gate[1]).swapaxes(1, 2)
    _, state = block(x, segment, reset, None, 0, False)
    native, carry = delta.delta_memory(q, k, v, (a,b), reset)
    if not mx.array_equal(state, carry).item():
        raise ArithmeticError("delta inputs do not reproduce real block")
    seq, gold = delta.delta_memory(q, k, v, (a,b), reset, reference=True)
    end = marker.item()+mx.sum(mask).item()-1

    def unit(t):
        f = t.astype(mx.float32)
        return f*mx.rsqrt(mx.maximum(mx.sum(f*f, axis=-1, keepdims=True), 1e-12))

    args = (unit(q), mx.repeat(unit(k), 4, axis=1), mx.repeat(v.astype(mx.float32), 4, axis=1),
            -mx.logaddexp(0., -a), mx.sigmoid(b), reset, mx.zeros_like(state))
    sizes = {}
    for size in (32, 16, 8):
        out, last = delta.chunked(*args, size=size)
        if size == 32 and not mx.array_equal(carry, last).item():
            raise ArithmeticError("production chunk replay mismatch")
        sizes[str(size)] = dict(full=relative(seq, out), active=relative(seq[:, :, :end], out[:, :, :end]),
                                padding=relative(seq[:, :, end:], out[:, :, end:]), state=relative(gold, last))
    if backward:
        return dict(sizes=sizes, vjp=sensitivities(args,end))
    return sizes


def sensitivities(args, end):
    """VJP of both supervised positions alone and a loss observing the final carry.

    Use the same fixed linear functional for every solver to isolate derivative error.
    """
    from cahokia.model import delta

    q,k,v,a,b,reset,state = args

    def vjp(width, active):
        def loss(key, value):
            inputs = (q,key,value,a,b,reset,state)
            if width:
                out, carry = delta.chunked(*inputs,size=width)
            else:
                out, carry = delta.sequential(*inputs)
            if active:
                return mx.sum(out[:, :, :end])
            return mx.sum(out)+mx.sum(carry)
        pair = mx.grad(loss, argnums=[0,1])(k,v)
        mx.eval(pair)
        return pair

    result = {}
    for name, active in (("supervised_prefix",True),("including_tail",False)):
        gold = vjp(None,active)
        for width in (32,16,8):
            current = vjp(width,active)
            if active and any(mx.any(g[:,:,end:]!=0).item() for g in current):
                raise ArithmeticError("gradient flowed from a future token")
            result[f"{name}/{width}"] = [relative(x,y) for x,y in zip(gold,current,strict=True)]
    return result


def replay(model, example, check):
    """Retain every block and weight. Bound only the number of real keys per delta solve."""
    from cahokia.eval.ii_message import MessageView

    view = MessageView(model,"native")
    table = []
    for index in (0,1,7,15):
        x, _, mask, clock, marker, payload, _, _ = [a[index:index+1] for a in example]
        p = marker.item()
        end = p+mx.sum(mask).item()-1
        for depth in (1,2,3):
            def run(span, pieces):
                cache = model.new_cache(depth,capacity=128) if pieces else None
                outputs = []
                for start,stop in (((0,p),(p,p+1),(p+1,128)) if pieces else ((0,128),)):
                    arguments = dict(positions=marker-start,returns=payload) if start<=p<stop else {}
                    y,w = view.forward(x[:,start:stop],depth,clock=clock,cache=cache,
                                       split_delta=span,**arguments)
                    if w is not None:
                        writer=w
                    outputs.append(y)
                return mx.concatenate(outputs,axis=1),writer
            baseline = run(False,False)
            reference = model.forward(x,depth,clock=clock,positions=marker,returns=payload,reference=True)
            if not mx.array_equal(baseline[0],model.hidden(x,depth,clock=clock,positions=marker,returns=payload)).item():
                raise ArithmeticError("instrumented full row disagrees")
            for split in (False,True):
                full,w = run(split,False) if split else baseline
                cached, wc = run(split,True)
                table.append(dict(index=index, depth=depth, span=16 if split else 32, full=relative(full,cached),
                                  active=relative(full[:,:end],cached[:,:end]), writer=relative(w,wc),
                                  against_reference=relative(reference[0],full),
                                  change_active=relative(baseline[0][:,:end],full[:,:end])))
                check()
    return table
