"""Use an unmodified MLX backward pass whose native projection matches the rotated cover."""

from copy import copy
from time import monotonic
import mlx.core as mx
from mlx.utils import tree_map
from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.snapshots import digests, tensor_digest
from cahokia.iii.training import Stepper, rates
from . import custody as c
from .material import BASE


def predictor(opt, config):
    """Pure map from the fixed parameters and optimizer state to proposed bytes.

    Native MLX apply_gradients on a detached dictionary tree. Projection never calls
    update on a model and cannot write to the three live optimizers.
    """

    @mx.compile
    def predict(params, state, grads, norm, fraction):
        view = copy(opt)
        view.optimizers = [copy(group) for group in opt.optimizers]
        view.state = tree_map(lambda a: a, state)
        view.init(params)
        scale = mx.minimum(1.0, config.training.clip_norm / mx.maximum(norm, 1e-12))
        for group, rate in zip(view.optimizers, rates(config), strict=True):
            group.learning_rate = fraction * rate
        proposed = view.apply_gradients(tree_map(lambda x: x * scale, grads), params)
        return proposed, view.state

    def hashes(net, grads, norm):
        w, m = predict(
            net.trainable_parameters(), opt.state, grads, norm, mx.array(1.0, mx.float32)
        )
        mx.eval(w, m)
        return dict(model=tensor_digest(w), optimizer=tensor_digest(m))

    return hashes


class MatchedOpening(Stepper):
    """Only for the first step. All later steps use Stepper.gradients directly."""

    def __init__(self, net, opt, plan, i, row, guard):
        super().__init__(net, opt)
        self.row = row
        self.plan = plan
        self.i = i
        self.guard = guard
        self.witness = None

    def gradients(self, work, **kwargs):
        if self.witness is not None:
            return super().gradients(work, **kwargs)
        if (
            work.identity != self.row["work"]
            or self.row["update"] != BASE + 1
            or work.stream != "text"
            or digests(self.model, self.opt) != c.TENSORS
        ):
            raise ArithmeticError("unexpected first application")
        spec = self.plan["opening"]
        prior = check(read_json(c.home() / "control-cover" / "433.json"), spec["witness"])
        template = check(prior["comparison"])
        expected = check(prior["publication"])["state"]
        if expected != spec["expected"] or template["chain"] != self.row["identity"]:
            raise ValueError("unmatched original control checkpoint")
        inputs = {k: v for k, v in template.items() if k not in ("tensors", "identity")}
        predict = predictor(self.opt, self.model.config)
        observed = []
        start = monotonic()
        for _ in range(spec["maximum"]):
            self.guard(150)
            g, norm, stats = super().gradients(work, guard=self.guard)
            if any(
                stats[k] != self.row[k]
                for k in ("loss", "losses", "gradient_groups", "gradient_norm", "clip_multiplier")
            ):
                raise ArithmeticError("changed first gradient statistics")
            projected = predict(self.model, g, norm)
            state = sign(dict(inputs, tensors=projected))["identity"]
            observed.append(dict(state=state, tensors=projected, gradient=tensor_digest(g)))
            if state == expected:
                break
        if digests(self.model, self.opt) != c.TENSORS:
            raise ArithmeticError("preview changed incoming optimizer or model")
        self.witness = sign(
            dict(
                decision=self.plan["identity"],
                ledger=self.i,
                work=work.identity,
                diagnostic=spec["diagnostic"],
                seconds=monotonic() - start,
                expected=expected,
                observed=observed,
                matched=state == expected,
            )
        )
        write_json(c.home() / "opening" / f"{self.i}.json", self.witness)
        if state != expected:
            raise ArithmeticError("historical cover not reproduced in bounded projections")
        # One observed, unmodified full gradient. The inherited Stepper.step still
        # performs the only live application and the worker checks the actual bytes.
        return g, norm, stats
