"""Prospective storage for two new rolls while retaining both matched endpoints."""

from time import monotonic

from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import FLOOR, PROJECT_BYTES, RESERVE, sign, storage, write_json
from cahokia.iii.config import Config
from cahokia.iii.limits import LimitExceeded, Limits
from cahokia.iii.snapshots import digests, head, inspect, rotation_growth
from cahokia.iii.state import boundary, verify_boundary
from scripts.confluence_analysis.reserves import OVERHEAD
from scripts.confluence_next.recipe import config

MAXIMUM = PROJECT_BYTES + 6 * 2**30
MIB = 1 << 20


def projection(usage, growth, production, pin, serial, maximum):
    """Include the unpublished third state in addition to independent temporary room."""
    size = usage["project_allocated_bytes"]
    if (
        usage["project_cap_bytes"] != PROJECT_BYTES
        or usage["free_space_floor_bytes"] != FLOOR
        or usage["additional_peak_bytes"] != RESERVE
        or any(
            type(n) is not int or n < 0 for n in (size, growth, production, pin, serial, maximum)
        )
        or not production
        or not serial
        or not PROJECT_BYTES <= maximum <= MAXIMUM
    ):
        raise ValueError("invalid extension storage policy")
    needed = growth + production + pin + serial + OVERHEAD + RESERVE
    extra = max(0, (size + needed - PROJECT_BYTES + MIB - 1) // MIB) * MIB
    if usage["available_bytes"] < FLOOR + needed or PROJECT_BYTES + extra > maximum:
        raise LimitExceeded("insufficient space for independent extension and rollback")
    return dict(
        base=PROJECT_BYTES,
        reserved_ceiling=PROJECT_BYTES + extra,
        active_growth=growth,
        production=production,
        future_pin=pin,
        serialization=serial,
        evidence=OVERHEAD,
        physical_floor=FLOOR,
        temporary=RESERVE,
    )


def reserves(folder):
    cfg = config()
    path = folder / "checkpoints"
    pin = folder / "pins" / "endpoint"
    growth = rotation_growth(cfg, path)
    pending = rotation_growth(cfg, path, new_pin=not pin.exists()) - growth
    prod = rotation_growth(Config.load(), run_path() / "checkpoints", new_pin=True)
    return growth, prod, pending, cfg.model.summary()["state_bytes"] + MIB


def allocation(folder, maximum):
    return projection(storage(), *reserves(folder), maximum)


def room(folder, policy):
    usage = storage()
    growth, prod, pin, serial = reserves(folder)
    needed = growth + prod + pin + serial + RESERVE
    if (
        policy["base"] != PROJECT_BYTES
        or policy["physical_floor"] != FLOOR
        or policy["temporary"] != RESERVE
        or policy["serialization"] != serial
        or prod != policy["production"]
        or pin > policy["future_pin"]
        or not PROJECT_BYTES <= policy["reserved_ceiling"] <= MAXIMUM
        or usage["available_bytes"] < FLOOR + needed
        or usage["project_allocated_bytes"] + needed > policy["reserved_ceiling"]
    ):
        raise LimitExceeded("extension storage or rollback reserve")


class ExtensionLimits(Limits):
    """Use the original sustained pressure, swap and device checks with the new disk projection."""

    def __init__(self, folder, policy, deadline):
        super().__init__(deadline)
        self.folder = folder
        self.policy = policy

    def check(self, memory=0, *, margin=0):
        if self.left <= margin or memory > 11 * 2**30:
            raise LimitExceeded("extension time or memory limit")
        reading, stop = self.guard.sample(memory)
        if stop:
            raise LimitExceeded(stop)
        if reading:
            self.last_reading = reading
            if not reading["on_ac"]:
                raise LimitExceeded("AC disconnected")
        if self.clock() - self.last_storage >= 60:
            room(self.folder, self.policy)
            self.last_storage = self.clock()
        if self.left <= margin:
            raise LimitExceeded("extension time exhausted")
        return reading


def publish(folder, source, stepper, progress, previous, policy, **receipt):
    """Anchor the first publication to the matched endpoint, preserving its earlier stage transition."""
    from cahokia.training.checkpoint import save_checkpoint, prune
    from cahokia.iii.training import finite_state, validate_optimizer

    start = monotonic()
    cfg, run = source.config, source.run
    model, opt = stepper.model, stepper.opt
    rolls = folder / "checkpoints"
    prior = head(rolls)
    if prior is None:
        if previous != source.state or progress.update != source.state["update"] + 1:
            raise ValueError("missing first extension cover")
    elif inspect(prior, cfg, run, expected=previous["identity"]) != previous:
        raise ValueError("unexpected prior generation")
    prev = verify_boundary(cfg, run, previous)
    if (
        progress.update <= prev.update
        or progress.cursor.stage != 1
        or not progress.qualified
        or any(
            getattr(progress, key) != getattr(prev, key)
            for key in ("initial_loss", "calibration", "opening", "advances")
        )
        or not finite_state(model, opt).item()
    ):
        raise ValueError("invalid continuation")
    room(folder, policy)
    state = boundary(
        cfg,
        run,
        progress,
        parent=previous["identity"],
        digests=digests(model, opt),
        rates=validate_optimizer(cfg, opt, progress.update),
        **receipt,
    )
    verify_boundary(cfg, run, state)
    path = save_checkpoint(rolls, model, opt, state, retain=3)
    if path != head(rolls):
        raise ValueError("incorrect extension publication")
    state = inspect(path, cfg, run, expected=state["identity"])
    write_json(
        folder / "publications" / (path.name + ".json"),
        sign(
            dict(
                generation=path.name,
                parent=state["parent"],
                state=state["identity"],
                chain=state["chain"],
                ledger=state["ledger"],
                seconds=monotonic() - start,
            )
        ),
    )
    prune(rolls, 2, published=path)
    room(folder, policy)
    return state
