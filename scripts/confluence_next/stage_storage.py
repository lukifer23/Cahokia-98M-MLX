"""Per-ticket storage accounting for the two new rolls of the qualified successor."""

from time import monotonic

from cahokia.cli import GIB
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import (
    FLOOR,
    PROJECT_BYTES,
    RESERVE,
    sign,
    storage,
    write_json,
)
from cahokia.iii.config import Config
from cahokia.iii.limits import Limits, LimitExceeded
from cahokia.iii.snapshots import digests, head, inspect, rotation_growth
from cahokia.iii.state import boundary, verify_boundary
from scripts.confluence_analysis.reserves import ALLOWANCE, OVERHEAD


def ceiling(usage, production, future):
    """Round actual and prospective shortfalls separately, sharing one contingency."""
    current = usage["project_allocated_bytes"]
    planned = usage["additional_peak_bytes"]
    if (
        usage["project_cap_bytes"] != PROJECT_BYTES
        or usage["free_space_floor_bytes"] != FLOOR
        or any(
            type(x) is not int or x < 0 for x in (current, planned, production, future)
        )
        or not production
        or planned < RESERVE + OVERHEAD
    ):
        raise ValueError("invalid stage storage estimates")
    if usage["available_bytes"] < FLOOR + planned + production + future:
        raise RuntimeError("insufficient free disk for active work and rollback")

    def extra(n):
        unit = 1 << 20
        return (max(0, current + planned + n - PROJECT_BYTES) + unit - 1) // unit * unit

    actual = extra(0)
    forecast = extra(production + future)
    if forecast > ALLOWANCE:
        raise RuntimeError("insufficient authorized space for both rotations")
    return dict(
        base=PROJECT_BYTES,
        project_cap=PROJECT_BYTES + actual,
        temporary=RESERVE,
        physical_floor=FLOOR,
        active_growth=planned - RESERVE - OVERHEAD,
        evidence=OVERHEAD,
        production=production,
        future_pin=future,
        additional_forecast=forecast,
        reserved_ceiling=PROJECT_BYTES + forecast,
    )


def allocation(cfg, folder, *, training):
    rolls = folder / "checkpoints"
    growth = rotation_growth(cfg, rolls) if training else 0
    future = (
        rotation_growth(
            cfg, rolls, new_pin=not (folder / "pins" / "overnight").exists()
        )
        - growth
    )
    prod = rotation_growth(Config.load(), run_path() / "checkpoints", new_pin=True)
    return ceiling(storage(growth + OVERHEAD), prod, future)


def check_room(policy, *, growth=0):
    """Check actual durable writes and leave both the independent temporary room and rollback."""
    usage = storage(growth)
    peak = usage["project_allocated_bytes"] + usage["additional_peak_bytes"]
    future = policy["production"] + policy["future_pin"]
    if (
        not PROJECT_BYTES
        <= policy["project_cap"]
        <= policy["reserved_ceiling"]
        <= PROJECT_BYTES + ALLOWANCE
        or peak > policy["project_cap"]
        or peak + future > policy["reserved_ceiling"]
        or usage["available_bytes"] < FLOOR + usage["additional_peak_bytes"] + future
    ):
        raise LimitExceeded("stage storage reserve")
    return usage


class StageLimits(Limits):
    """Keep the native device, wall and pressure checks with the ticket's measured disk bound."""

    def __init__(self, deadline, policy):
        super().__init__(deadline)
        self.policy = policy

    def check(self, memory=0, *, margin=0):
        if self.left <= margin:
            raise LimitExceeded("time limit")
        if memory > 11 * GIB:
            raise LimitExceeded("MLX process allocation above 11 GiB")
        reading, stop = self.guard.sample(memory)
        if stop:
            raise LimitExceeded(stop)
        if reading:
            self.last_reading = reading
        if self.clock() - self.last_storage >= 60:
            check_room(self.policy)
            self.last_storage = self.clock()
        if self.left <= margin:
            raise LimitExceeded("time limit")
        return reading


def publish(folder, source, stepper, progress, previous, policy, **receipt):
    """Allow the initial external parent, then require the exact preceding local publication."""
    from cahokia.training.checkpoint import save_checkpoint, prune
    from cahokia.iii.training import finite_state, validate_optimizer

    start = monotonic()
    run, cfg = source.run, source.config
    model, opt = stepper.model, stepper.opt
    rolls = folder / "checkpoints"
    prior = head(rolls)
    if prior is None:
        if previous != source.state or progress.update != source.state["update"] + 1:
            raise ValueError("wrong promotion origin")
    elif inspect(prior, cfg, run, expected=previous["identity"]) != previous:
        raise ValueError("unexpected elementary parent")
    prev = verify_boundary(cfg, run, previous)
    if (
        progress.update <= prev.update
        or progress.initial_loss != prev.initial_loss
        or progress.calibration != prev.calibration
        or progress.opening != prev.opening
        or not progress.qualified
        or progress.cursor.stage != 1
        or progress.advances
        != (dict(text=25879, events=2352, review=source.review["identity"]),)
        or not finite_state(model, opt).item()
    ):
        raise ValueError("ineligible elementary publication")
    check_room(policy, growth=rotation_growth(cfg, rolls))
    state = boundary(
        cfg,
        run,
        progress,
        parent=previous["identity"],
        digests=digests(model, opt),
        rates=validate_optimizer(cfg, opt, progress.update),
        **receipt
    )
    verify_boundary(cfg, run, state)
    path = save_checkpoint(rolls, model, opt, state, retain=3)
    if path != head(rolls):
        raise ValueError("damaged elementary publication")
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
    check_room(policy)
    return state


def pin(folder, source, expected, policy):
    from cahokia.training.milestones import pin_checkpoint

    rolls = folder / "checkpoints"
    pins = folder / "pins"
    if pins.is_symlink() or (pins / "overnight").is_symlink():
        raise ValueError("redirected milestone")
    state = inspect(head(rolls), source.config, source.run, expected=expected)
    check_room(policy)
    if not (pins / "overnight").exists():
        pin_checkpoint(rolls, pins, "overnight")
    if (
        inspect(pins / "overnight", source.config, source.run, expected=expected)
        != state
    ):
        raise ValueError("milestone differs from reviewed generation")
    check_room(policy)
    return state["identity"]
