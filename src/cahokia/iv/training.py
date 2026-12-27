"""Compiled single-trajectory updates, synchronized profiling and explicit active gradients."""

from dataclasses import dataclass
from hashlib import sha256
import math
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from cahokia.iii.config import canonical
from cahokia.iii.device import activate

from .assignment import MEASURES
from .batch import TERMS, AUX, supervision, divide
from .grounding import grounded, CONTRASTS
from .campaign import GIB
from .corpus import NATURAL, work
from .material import event_batch
from .objectives import natural, structured, METRICS, prefix_data
from .optimize import active, vector_norms, CLIP, rates
from .schedule import Work


def device():
    report = activate()
    if mx.default_device() != mx.gpu or report["device"] != "Apple M3 Pro":
        raise RuntimeError(f"wrong training device {report}")
    mx.set_cache_limit(GIB)
    return report


def memory():
    return max(mx.get_active_memory(), mx.get_peak_memory())


@dataclass(frozen=True)
class Prepared:
    item: Work
    batches: tuple
    counts: dict
    identity: str


def prepare(corpus, item, *, examples=None, repair=None):
    digest = sha256(canonical([item.identity, corpus.receipt["identity"]]))
    if item.stream in ("text", "replay"):
        if item.context == 8192:
            domain, offset, depth = work(item.index)
            start = offset * NATURAL
            if start < NATURAL or item.index >= corpus.receipt["order"]["batches"]:
                raise ValueError("missing long prefix")
            x = np.array(
                corpus.pages[domain][None, start - NATURAL : start + NATURAL], dtype=np.int32
            )
            y = np.array(
                corpus.pages[domain][None, start + 1 : start + 1 + NATURAL], dtype=np.int32
            )
        else:
            x, y, depth = corpus.batch(item.index, item.context)
        if depth != item.depth:
            raise ValueError("depth mismatch")
        digest.update(x.tobytes())
        digest.update(y.tobytes())
        batches = tuple(dict(x=x[i : i + 1], y=y[i : i + 1]) for i in range(len(x)))
        counts = dict(natural=NATURAL)
    else:
        revised = item.stream == "event" and repair is not None
        if revised:
            if examples is not None:
                raise ValueError("unexpected data override")
            from .repair_material import event_rows

            examples = event_rows(item.phase, item.index)
            digest.update(canonical(repair))
        if examples is None:
            if item.stream != "event":
                raise ValueError("missing instruction material")
            examples = event_batch(item.phase, item.index)
        batch, counts = (grounded if revised else supervision)(
            examples, item.context, depth=item.depth
        )
        digest.update(canonical([r.record() for r in examples]))
        micro = min(len(examples), {128: 4, 256: 4, 512: 2, 1024: 1}[item.context])
        while len(examples) % micro:
            micro -= 1
        batches = tuple(divide(batch, micro))
    return Prepared(item, batches, dict(counts), digest.hexdigest())


def gradients_summary(grads):
    groups = vector_norms(dict(tree_flatten(grads)))
    return mx.sqrt(mx.sum(mx.square(mx.stack(list(groups.values()))))), groups


def observed(stats, names, counts):
    totals = stats.tolist()
    if not all(map(math.isfinite, totals)):
        raise ArithmeticError("nonfinite batch statistics")
    losses = {
        name: value / counts[name] for name, value in zip(names, totals) if counts.get(name, 0)
    }
    columns = (*METRICS, *MEASURES) if "named" in counts else METRICS if "route" in counts else ()
    acc = dict(zip(columns, totals[len(names) :], strict=True))
    return losses, acc


class Stepper:
    def __init__(self, model, opt, *, compile=True):
        self.model = model
        self.opt = opt
        self.compile = compile
        self.kernels = {}
        self.appliers = {}
        self.generators = {}
        self.shapes = set()
        self.state = [model.state, opt.state]
        self.reduce = mx.compile(gradients_summary) if compile else gradients_summary

    def gradient(self, item):
        event = item.stream not in ("text", "replay")
        instruction = item.stream == "instruction"
        remat = item.context >= 4096
        key = (event, instruction, item.depth, remat)
        if key not in self.kernels:

            def objective(batch, denom):
                if event:
                    return structured(self.model, batch, item.depth, denom, instruction=instruction)
                return natural(self.model, batch, item.depth, denom, recompute=remat)

            full = nn.value_and_grad(self.model, objective)

            def call(batch, denom):
                values, grads = full(batch, denom)
                return values, active(grads, event)

            self.kernels[key] = (
                mx.compile(call, inputs=self.model.state, outputs=self.model.state)
                if self.compile
                else call
            )
        return self.kernels[key]

    def apply(self, event, measure):
        key = (event, measure)
        if key not in self.appliers:

            def run(gradients, norm, lr):
                return self.opt.apply(self.model, gradients, norm, lr, event, measure)

            self.appliers[key] = (
                mx.compile(run, inputs=self.state, outputs=self.state) if self.compile else run
            )
        return self.appliers[key]

    def prefixes(self, batches, depth, tick):
        if depth not in self.generators:

            def rollout(batch):
                return prefix_data(self.model, batch, depth)

            self.generators[depth] = (
                mx.compile(rollout, inputs=self.model.state) if self.compile else rollout
            )
        counts = []
        for batch in batches:
            parts = self.generators[depth](batch)
            counts.append(
                mx.stack(
                    [
                        mx.sum(parts["extra_action"]),
                        mx.sum(parts["extra_halt"]),
                        mx.sum(parts["compat"] >= 0),
                    ]
                )
            )
            batch.update(parts)
            mx.eval(parts, counts[-1])
            tick()
        return mx.sum(mx.stack(counts), 0).tolist()

    def gradients(self, prepared, tick):
        start = time.monotonic()
        item = prepared.item
        event = item.stream not in ("text", "replay")
        names = (*TERMS, *AUX) if event else ("natural",)
        counts = prepared.counts.copy()
        batches = tree_map(mx.array, prepared.batches)
        if item.prefix:
            counts.update(zip(AUX, self.prefixes(batches, item.depth, tick), strict=True))
        denom = mx.array([max(1, counts.get(n, 0)) for n in names], mx.float32)
        gradient = self.gradient(item)
        key = (item.stream, item.depth, item.prefix, tuple(batches[0]["x"].shape))
        cold = key not in self.shapes
        self.shapes.add(key)
        loss = stats = grads = None
        times = []
        outcomes = []
        for batch in batches:
            tick()
            begin = time.monotonic()
            (value, terms), part = gradient(batch, denom)
            if "anchors" in batch:
                n = batch["x"].shape[0]
                outcomes.append(terms[-n:])
                terms = terms[:-n]
            if grads is None:
                loss, stats, grads = value, terms, part
            else:
                loss = loss + value
                stats = stats + terms
                grads = tree_map(mx.add, grads, part)
            mx.eval(loss, stats, grads)
            times.append(time.monotonic() - begin)
        norm, groups = self.reduce(grads)
        mx.eval(norm, groups)
        tick()
        value = loss.item()
        magnitude = norm.item()
        if not math.isfinite(value) or not 0 < magnitude < math.inf:
            raise ArithmeticError("invalid objective or gradients")
        losses, acc = observed(stats, names, counts)
        if outcomes:
            correct = mx.concatenate(outcomes).tolist()
            kind = np.concatenate([v["contrast"] for v in prepared.batches])
            for i in range(0, len(kind), 4):
                group = kind[i : i + 4]
                for code in set(group) - {0}:
                    pair = np.flatnonzero(group == code)
                    if len(pair) != 2:
                        raise ValueError("incomplete contrast pair")
                    name = "both_" + CONTRASTS[code - 1]
                    acc[name] = acc.get(name, 0) + int(all(correct[i + j] for j in pair))
        info = dict(
            loss=value,
            losses=losses,
            signals=acc,
            counts=counts,
            preclip=magnitude,
            gradients={k: v.item() for k, v in groups.items()},
            clip=min(1.0, CLIP / magnitude),
            cold=cold,
            backward=time.monotonic() - start,
            micro_seconds=times,
        )
        return grads, norm, info

    def step(self, prepared, cursor, target, tick, *, measure=False):
        start = time.monotonic()
        item = prepared.item
        event = item.stream not in ("text", "replay")
        lr = rates(cursor, item, target)
        gradients, norm, report = self.gradients(prepared, tick)
        begin = time.monotonic()
        valid, motion = self.apply(event, measure)(gradients, norm, mx.array(lr, mx.float32))
        mx.eval(valid, motion, self.model.state, self.opt.state)
        end = time.monotonic()
        clocks = [g.step.item() for g in self.opt.groups]
        after = cursor.advance(item)
        if not valid.item() or clocks != after.clocks:
            raise ArithmeticError("bad optimizer boundary")
        if measure:
            report["weight_delta"] = {k: v.tolist() for k, v in motion.items()}
        return dict(
            report,
            work=prepared.identity,
            stream=item.stream,
            depth=item.depth,
            phase=item.phase,
            index=item.index,
            context=item.context,
            update=after.update,
            text=after.text,
            events=after.events,
            clocks=clocks,
            domain=work(item.index)[0] if not event else None,
            rates=[g.learning_rate.item() for g in self.opt.groups],
            optimizer=end - begin,
            active=mx.get_active_memory(),
            cache=mx.get_cache_memory(),
            peak=memory(),
            synchronized=end - start,
        )
