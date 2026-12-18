"""Prospective shape, optimizer and exposure contract for the Deliberation lineage."""

from dataclasses import asdict, dataclass, replace
from math import prod

from cahokia.iii.config import SLOTS, fingerprint
from cahokia.iii.schedule import Cursor
from scripts.confluence.spec import ConfluenceSpec
from scripts.confluence_next import recipe

VERSION = "deliberation-v1"
SEED = 20261217
WIDTH = 128
OCTAVES = 12
PLANNED_CUT = 52783
BASE = 49161
TRANSITION = "65e14774a1ab1053bb1b5f008d6b0cf15d283a39007796e0b8843d077535943f"
PREFIX = "047c36fda1107b3b9a4e3431dfab94d53641309f9856bb5f83967c1e4782ca96"
TARGETS = 944656384
RECEIVED = 1797550678
DEADLINE = RECEIVED + 30 * 3600
ACTIVE = 22 * 3600
EXTENSION = 5 * 3600
BINDING = "78dfe819451a2ca2834821a19dd1e64673b2a1ba6855cf3c68be597ece330b08"
LINEAGE = "e63ec486dcd4a3539e05139e904baace31ae6f8d2b860aaad9f26b5b8f7001b9"
REVISION = "6301d70e3b98a71d5720a262a67c143e8572dc4e"


def commitment(depth):
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError("invalid recurrent depth")
    return min(depth, 2)


@dataclass(frozen=True)
class DeliberationSpec(ConfluenceSpec):
    architecture: str = VERSION

    def additions(self):
        w = self.width
        return {
            "refiner.query": (SLOTS * 2 * WIDTH, w),
            "refiner.key": (WIDTH, w),
            "refiner.anchor": (WIDTH, w),
            "refiner.context": (WIDTH, w),
            "refiner.value": (WIDTH, w),
            "refiner.word": (WIDTH, w),
            "refiner.distance": (129,),
            "refiner.gain": (SLOTS * 2,),
            "refiner.mix": (w,),
            "clock.periods": (w, 2 * OCTAVES),
        }

    def inventory(self):
        old = super().inventory()
        extra = self.additions()
        if (
            self.architecture != VERSION
            or set(old) & set(extra)
            or sum(map(prod, old.values())) != 79968063
            or sum(map(prod, extra.values())) + 79968063 > 96000000
        ):
            raise ValueError("unrecognized Deliberation specification")
        return {**old, **extra}


def config():
    base = recipe.config()
    return replace(base, model=DeliberationSpec(**asdict(base.model)))


def mapping():
    """Every old leaf keeps its exact name and shape, including scalar clocks."""
    src = recipe.config().model
    dst = config().model
    out = {}
    for name, old, new in (
        ("model", src.inventory(), dst.inventory()),
        ("optimizer", src.optimizer_inventory(), dst.optimizer_inventory()),
    ):
        if any(new.get(k) != v for k, v in old.items()):
            raise ValueError("incompatible source inventory")
        entries = {}
        for k, v in new.items():
            shape, dtype = (v, "F32") if name == "model" else v
            if k in old:
                mode = "copy"
            elif name == "optimizer":
                if not k.startswith("states.2.") or not k.endswith((".m", ".v")):
                    raise ValueError("fresh state must be auxiliary AdamW moments")
                mode = "zero"
            elif k == "clock.periods":
                mode = "multiscale"
            else:
                mode = "refinement"
            entries[k] = dict(
                shape=list(shape), dtype=dtype, source=k if mode == "copy" else None, mode=mode
            )
        out[name] = entries
    return out


def horizon(cursor, opening, total):
    """First whole text batch at or above 30 percent. No rounding of the gate."""
    cfg = config()
    if (
        cursor.stage != 1
        or cursor.update + opening != BASE
        or total != TARGETS
        or cursor.next(cfg) != ("text", 18823, 1)
        or cursor.text_steps != 44702
        or cursor.event_steps != 4443
        or cursor.text_steps * cfg.training.text_targets != 183099392
    ):
        raise ValueError("different incoming exposure")
    end = cursor
    while not end.in_band(cfg, total):
        end = end.applied(cfg)
    return end.update + opening, end


def architecture():
    cfg = config()
    return dict(
        version=VERSION,
        seed=SEED,
        commit=[commitment(i) for i in (1, 2, 3)],
        config=cfg.identity,
        inventory=cfg.model.summary(),
        retained=recipe.config().model.summary()["parameters"],
        mapping=fingerprint(mapping()),
        levels=OCTAVES,
        rank=WIDTH,
    )


START = Cursor(1, 44702, 4443, 25879, 2352)
END, FINAL = horizon(START, 16, TARGETS)
