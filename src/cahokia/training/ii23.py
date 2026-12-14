"""Cahokia II.3. The differentiated tree contains the two late maps only."""

import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from cahokia.eval import ii23_late as late, ii23_pairs as pairs
from cahokia.eval.ii23_audit import candidate_depth


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down, self.up = late.initialize()

    def parameter_inventory(self):
        if (self.down.shape != (36, 128) or self.up.shape != (128, 768)
                or self.down.dtype != mx.float32 or self.up.dtype != mx.float32):
            raise ValueError("unexpected II.3 parameter inventory")
        return {"down": self.down.size, "up": self.up.size}

    def maps(self):
        return self.down, self.up


def initialize():
    adapter = Adapter()
    opt = optim.Adam(.001, betas=[.9, .95], eps=1e-8, bias_correction=True)
    opt.init(adapter.trainable_parameters())
    mx.eval(adapter.state, opt.state)
    if sum(adapter.parameter_inventory().values()) != late.PARAMETERS:
        raise ArithmeticError("wrong adapter size")
    return adapter, opt


class Readout:
    """Attach the late residual to final states only. The native cache owns its return."""

    def __init__(self, base, adapter):
        self.base = base
        self.adapter = adapter
        self.config = base.config
        self.new_cache = base.new_cache
        self.logits = base.logits

    def forward(self, x, depth=2, *, positions=None, returns=None, execute=None, cache=None, **kw):
        active = getattr(cache, "late_return", None)
        if active is not None and positions is not None:
            raise ValueError("second call in one numerical request")
        payload = returns

        def observe(writer):
            nonlocal payload
            payload = execute(writer)
            return payload

        h, writer = self.base.forward(x, depth, positions=positions, returns=returns,
                                      execute=observe if execute is not None else None, cache=cache, **kw)
        if positions is not None:
            steps = late.positions(x, positions, payload)
        elif active is not None:
            payload, last = active
            alive = (last[:, None] >= 0) & (mx.cumsum((x < 10).astype(mx.int32), axis=1) == 0)
            steps = mx.where(alive, last[:, None]+1+mx.arange(x.shape[1]), -1)
        else:
            return h, writer
        if cache is not None:
            cache.late_return = payload, steps[:, -1]
        return late.condition(self.adapter.maps(), h, payload, steps), writer

    def hidden(self, x, depth=2, **kw):
        return self.forward(x, depth, **kw)[0]

    def __call__(self, x, depth=2, *, last_only=False, **kw):
        h = self.hidden(x, depth, **kw)
        return self.logits(h[:, -1:] if last_only else h)


def check_finite(adapter, opt):
    flags = [mx.all(mx.isfinite(a)) for _, a in tree_flatten((adapter.state, opt.state))]
    if not mx.all(mx.stack(flags)).item():
        raise ArithmeticError("nonfinite II.3 state")


def differentiate(base, adapter, data, depth, *, profile=None):
    if profile is not None:
        start = time.monotonic()
    x, y, mask, clock, pos, payload, at = data
    steps = late.positions(x, pos, payload)
    if not mx.array_equal(mask, steps >= 0).item():
        raise ValueError("answer mask mismatch")
    h = base.hidden(x, depth, clock=clock, positions=pos, returns=payload)

    if profile is not None:
        mx.eval(h)
        split = time.monotonic()
        profile["forward"] = split-start

    def objective(weights):
        conditioned = late.condition(weights, h, payload, steps)
        ce, contrast = pairs.score(base.logits(conditioned), y, mask, at)
        change = late.condition(weights, mx.zeros(h.shape), payload, steps)
        return ce+contrast, (ce, contrast, mx.max(mx.abs(change)),
                             mx.sum(mx.abs(change) >= .24), mx.sum(mask))

    (loss, terms), (down, up) = mx.value_and_grad(objective)(adapter.maps())
    gradients = dict(down=down, up=up)
    gradients, norm = optim.clip_grad_norm(gradients, 1.)
    mx.eval(loss, terms, norm, gradients)
    if profile is not None:
        profile["loss_and_backward"] = time.monotonic()-split
    ce, contrast, maximum, saturated, targets = [a.item() for a in terms]
    if not (math.isfinite(loss.item()) and 0 < norm.item() < math.inf and math.isfinite(maximum)):
        raise ArithmeticError("invalid adapter objective or gradient")
    return gradients, dict(loss=loss.item(), ce=ce, contrast=contrast, gradient=norm.item(),
                           max_change=maximum, saturated=saturated, targets=targets)


def update(base, adapter, opt, data, index, *, profile=None):
    if opt.step.item() != index or not 0 <= index < 512:
        raise ValueError("wrong optimizer boundary")
    depth = candidate_depth(index)
    gradients, row = differentiate(base, adapter, data, depth, profile=profile)
    if profile is not None:
        start = time.monotonic()
    rate = .001*min(1., (index+1)/32)
    opt.learning_rate = rate
    opt.update(adapter, gradients)
    mx.eval(adapter.state, opt.state)
    check_finite(adapter, opt)
    if profile is not None:
        profile["optimizer"] = time.monotonic()-start
    if opt.step.item() != index+1:
        raise ArithmeticError("optimizer did not advance")
    return dict(**row, step=index+1, depth=depth, lr=rate)


def checks(base, adapter, tok, engine, trials, check):
    from cahokia.data.events import batch
    from cahokia.eval.ii_readout_cache import compare
    from cahokia.training.ii import check_causality

    view = Readout(base, adapter)
    data = batch(tok, engine, [t.case for t in trials if t.group=="novel"][:16])
    x, _, _, clock, pos, payload, _, _ = data
    causal = check_causality(view, data)
    records = []
    for d in (1, 2, 3):
        for j in (0, 1, 7, 15):
            r = compare(view, data, j, d, precision="bf16", sequential=False)
            if not r["passed"]:
                raise ArithmeticError("cache error above .05")
            records.append(r)
            check()
        args = dict(clock=clock, positions=pos, returns=payload)
        h, w = base.forward(x, d, **args)
        actual, observed = view.forward(x, d, **args)
        steps = late.positions(x, pos, payload)
        if (not mx.array_equal(w, observed).item()
                or mx.any((steps < 0) & mx.any(h != actual, axis=-1)).item()):
            raise ArithmeticError("unmarked position or writer changed")
        # Test nonzero conditioning and unavailable inputs even before the first step.
        late.check_controls(base, adapter.maps(), x, h, pos, payload, steps)
        bad = dict(args, returns=mx.zeros_like(payload))
        if not mx.array_equal(base.hidden(x,d,**bad), view.hidden(x,d,**bad)).item():
            raise ArithmeticError("unavailable result affected decoding")
    return dict(cache=records, causal=causal)
