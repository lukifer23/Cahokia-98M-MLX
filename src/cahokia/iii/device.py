"""Native Metal policy for separately approved III jobs."""

import platform
from cahokia.cli import GIB


def activate():
    import mlx.core as mx

    if (
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or not mx.metal.is_available()
    ):
        raise RuntimeError("campaign work requires native Apple Silicon Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    mx.set_memory_limit(11 * GIB)
    mx.reset_peak_memory()
    return dict(device=mx.device_info(mx.gpu).get("device_name", "Apple GPU"), mlx=mx.__version__)


def check_memory(limits, margin=0):
    import mlx.core as mx

    active = mx.get_active_memory()
    peak = mx.get_peak_memory()
    limits.check(max(active, peak), margin=margin)
    return dict(active=active, peak=peak, cache=mx.get_cache_memory())
