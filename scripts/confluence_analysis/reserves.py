"""Reserve the original production rolls alongside a separately retained successor."""

from cahokia.cli import GIB
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import FLOOR, PROJECT_BYTES, RESERVE, space
from cahokia.iii.config import Config
from cahokia.iii.snapshots import rotation_growth

OVERHEAD = 128 << 20
ALLOWANCE = 4 * GIB


def ceiling(usage, production, *, allow_contingency):
    """Actual writes must fit the ordinary cap. Only forecast simultaneous rollback rotation separately."""
    if (
        usage["project_cap_bytes"] != PROJECT_BYTES
        or usage["free_space_floor_bytes"] != FLOOR
        or type(production) is not int
        or production <= 0
        or type(allow_contingency) is not bool
    ):
        raise ValueError("unregistered storage policy")
    current = usage["project_allocated_bytes"]
    planned = usage["additional_peak_bytes"]
    available = usage["available_bytes"]
    if (
        not usage["fits"]
        or current < 0
        or planned < RESERVE + OVERHEAD
        or current + planned > PROJECT_BYTES
    ):
        raise RuntimeError("actual writes do not fit with temporary working room")
    if available < FLOOR + planned + production:
        raise RuntimeError("inadequate physical free space including rollback")
    shortfall = max(0, current + planned + production - PROJECT_BYTES)
    # Round only the simultaneous forecast to the next MiB for filesystem metadata.
    extra = ((shortfall + (1 << 20) - 1) >> 20) << 20
    if extra > (ALLOWANCE if allow_contingency else 0):
        raise RuntimeError("production rotation would exceed authorized project space")
    return dict(
        project_cap=PROJECT_BYTES,
        temporary=RESERVE,
        physical_floor=FLOOR,
        active_growth=planned - RESERVE - OVERHEAD,
        evidence=OVERHEAD,
        production=production,
        additional_forecast=extra,
        reserved_ceiling=PROJECT_BYTES + extra,
    )


def reserve(config=None, directory=None, *, new_pin=False, allow_contingency=False):
    """Use the signed, path-specific rotation estimate even if the next pin hardlinks a roll."""
    if (directory is None) != (config is None) or (new_pin and directory is None):
        raise ValueError("missing successor storage boundary")
    growth = (
        rotation_growth(config, directory, new_pin=new_pin)
        if directory is not None
        else 0
    )
    production = rotation_growth(
        Config.load(), run_path() / "checkpoints", new_pin=True
    )
    return ceiling(
        space(OVERHEAD + growth), production, allow_contingency=allow_contingency
    )
