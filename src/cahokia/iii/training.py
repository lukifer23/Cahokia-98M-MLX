"""Full-size MLX training kernels. Data admission and continuation live in the worker."""

import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from cahokia.optim import DecoupledMuon

from .batch import event_batch
from .config import partition
from .objectives import objective, measurements, event_work, text_work
from .state import opening_batch


def rates(config):
    t = config.training
    return (t.muon_lr, t.adam_lr, t.adam_lr)


def new_optimizer(model):
    model.parameter_inventory()
    t = model.config.training
    groups = [
        DecoupledMuon(t.muon_lr, weight_decay=t.weight_decay, ns_steps=t.ns_steps),
        optim.AdamW(
            t.adam_lr, betas=[0.9, 0.95], weight_decay=t.weight_decay, bias_correction=False
        ),
        optim.AdamW(t.adam_lr, betas=[0.9, 0.95], weight_decay=0.0, bias_correction=False),
    ]
    opt = optim.MultiOptimizer(
        groups,
        [lambda name, _: partition(name) == "muon", lambda name, _: partition(name) == "embedding"],
    )
    opt.init(model.trainable_parameters())
    validate_optimizer(model.config, opt, 0)
    return opt


def validate_optimizer(config, opt, update):
    expected = config.model.optimizer_inventory()
    actual = {
        k: (t.shape, "U64" if t.dtype == mx.uint64 else "F32" if t.dtype == mx.float32 else "?")
        for k, t in tree_flatten(opt.state)
    }
    if actual != expected or [o.step.item() for o in opt.optimizers] != [update] * 3:
        raise ValueError("unexpected III optimizer state or step counters")
    return tuple(o.learning_rate.item() for o in opt.optimizers)


def next_work(config, corpus, engine, progress):
    if not progress.qualified:
        batch = opening_batch(config, corpus.tokenizer, engine)
        return event_work(batch, config.training.event_microbatch)
    cursor = progress.cursor
    stream, index, depth = cursor.next(config)
    t = config.training
    if stream == "text":
        start = cursor.text_steps * t.text_targets
        return text_work(*corpus.batch(start, t.text_targets, t.context), depth)
    data = event_batch(config, corpus.tokenizer, engine, cursor.stage, index)
    return event_work(data, t.event_microbatch)


def component(name, spec):
    parts = name.split(".")
    if parts[0] == "blocks":
        return "shared" if spec.shared_start <= int(parts[1]) < spec.shared_start + 2 else "outer"
    return parts[0]


def gradient_summary(gradients, spec):
    squared = {}
    for k, g in tree_flatten(gradients):
        squared.setdefault(component(k, spec), []).append(mx.sum(mx.square(g.astype(mx.float32))))
    sums = mx.stack([mx.sum(mx.stack(terms)) for terms in squared.values()])
    return mx.sqrt(mx.sum(sums)), dict(zip(squared, mx.sqrt(sums), strict=True))


def finite_state(model, opt):
    return mx.all(
        mx.stack(
            [
                mx.all(mx.isfinite(t))
                for _, t in tree_flatten([model.trainable_parameters(), opt.state])
                if t.dtype != mx.uint64
            ]
        )
    )


class Stepper:
    def __init__(self, model, opt, *, dtype=mx.bfloat16, compile=True, recompute=False):
        self.model = model
        self.opt = opt
        self.dtype = dtype
        self.recompute = recompute
        self.compile = compile
        self.kernels = {}
        state = [model.state, opt.state]
        self.bound_groups = tuple(state[1]["states"])
        config = model.config

        def apply(gradients, fraction, norm):
            multiplier = mx.minimum(1.0, config.training.clip_norm / mx.maximum(norm, 1e-12))
            for group, rate in zip(opt.optimizers, rates(config), strict=True):
                group.learning_rate = fraction * rate
            opt.update(model, tree_map(lambda g: g * multiplier, gradients))
            return finite_state(model, opt)

        self.apply = mx.compile(apply, inputs=state, outputs=state) if compile else apply

    def kernel(self, stream, depth):
        key = (stream, depth)
        if key not in self.kernels:
            fn = objective(self.model, stream, depth, dtype=self.dtype, recompute=self.recompute)
            grad = nn.value_and_grad(self.model, fn)
            if self.compile:
                grad = mx.compile(grad, inputs=self.model.state, outputs=self.model.state)
            self.kernels[key] = grad
        return self.kernels[key]

    def gradients(self, work, *, profile=False, guard=None):
        start = time.monotonic()
        first = (work.stream, work.depth) not in self.kernels
        trace = [] if profile else None
        gradient = self.kernel(work.stream, work.depth)
        grads = loss = stats = None
        for batch in work.batches:
            if guard is not None:
                guard()
            if profile:
                mx.eval(batch)
                begin = time.monotonic()
            (value, terms), part = gradient(*batch)
            if profile:
                mx.eval(value, terms, part)
                ready = time.monotonic()
            if grads is None:
                grads, loss, stats = part, value, terms
            else:
                grads = tree_map(mx.add, grads, part)
                loss = loss + value
                stats = stats + terms
            mx.eval(grads, loss, stats)
            if profile:
                trace.append(
                    dict(
                        gradient=ready - begin,
                        accumulate=time.monotonic() - ready,
                        rows=batch[0].shape[0],
                        length=batch[0].shape[1],
                    )
                )
        done = time.monotonic()
        norm, groups = gradient_summary(grads, self.model.config.model)
        mx.eval(norm, groups)
        metrics = measurements(work, stats)
        if not (
            math.isfinite(loss.item())
            and math.isfinite(norm.item())
            and norm.item() > 0
            and all(math.isfinite(row["nll"]) for row in metrics.values())
        ):
            raise ArithmeticError("invalid loss or gradient")
        receipt = dict(
            loss=loss.item(),
            losses=metrics,
            gradient_norm=norm.item(),
            gradient_groups={k: v.item() for k, v in groups.items()},
            clip_multiplier=min(1.0, self.model.config.training.clip_norm / norm.item()),
            forward_backward_seconds=done - start,
            reduction_seconds=time.monotonic() - done,
        )
        if profile:
            receipt["microbatches"] = dict(
                compiled=self.compile,
                new_kernel=first,
                stream=work.stream,
                depth=work.depth,
                times=trace,
            )
        return grads, norm, receipt

    def evaluate(self, work):
        """No-gradient loss for restart parity and the bounded overfit check."""
        fn = objective(
            self.model, work.stream, work.depth, dtype=self.dtype, recompute=self.recompute
        )
        loss = sum(fn(*args)[0] for args in work.batches).item()
        if not math.isfinite(loss):
            raise ArithmeticError("nonfinite reference loss")
        return loss

    def step(self, work, fraction, update):
        if any(
            bound is not group.state
            for bound, group in zip(self.bound_groups, self.opt.optimizers, strict=True)
        ):
            raise ValueError("optimizer state replaced after stepper binding")
        if not 0 < fraction <= 1 or update < 1:
            raise ValueError("invalid learning rate fraction or step")
        begin = time.monotonic()
        gradients, norm, report = self.gradients(work)
        backward = time.monotonic()
        valid = self.apply(gradients, mx.array(fraction, mx.float32), norm)
        mx.eval(valid, self.model.state, self.opt.state)
        if not valid.item() or any(o.step.item() != update for o in self.opt.optimizers):
            raise ArithmeticError("unusable model or optimizer boundary")
        end = time.monotonic()
        return dict(
            report,
            work=work.identity,
            stream=work.stream,
            depth=work.depth,
            exposure=work.counts,
            update=update,
            lr_fraction=fraction,
            optimizer_seconds=end - backward,
            synchronized_seconds=end - begin,
        )

    def probe(self, corpus, engine, progress, total):
        schedule = progress.scheduled(self.model.config, total)
        if schedule is None:
            return None
        work = next_work(self.model.config, corpus, engine, progress)
        return dict(
            work=work.identity,
            schedule=list(schedule),
            fraction=progress.fraction(self.model.config, total),
            loss=self.evaluate(work),
        )

    def advance(self, corpus, engine, progress, total):
        config = self.model.config
        if progress.scheduled(config, total) is None:
            raise ValueError("stage review required")
        start = time.monotonic()
        work = next_work(config, corpus, engine, progress)
        preparation = time.monotonic() - start
        result = self.step(work, progress.fraction(config, total), progress.update + 1)
        result["preparation_seconds"] = preparation
        if progress.update == 0:
            from .profile import finite

            # One isolated repeat after the first real update. The fused check
            # inside apply() remains mandatory on every step.
            result["post_update_finite_seconds"] = finite(self.model, self.opt)
        return progress.applied(config, total, result), result
