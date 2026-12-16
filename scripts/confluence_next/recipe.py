"""Keep the backbone, paths and schedule. Scale the three optimizer rates together."""

from dataclasses import replace
from scripts.confluence import spec


def config():
    base = spec.config()
    if (base.training.muon_lr, base.training.adam_lr) != (0.015, 0.001):
        raise ValueError("original rate changed")
    return replace(
        base, training=replace(base.training, muon_lr=0.0075, adam_lr=0.0005)
    )
