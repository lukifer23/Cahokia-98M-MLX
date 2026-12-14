"""Shared admission checks for bounded III work on the one campaign machine."""

import time

from cahokia.campaign import artifact_home, ledger_report
from cahokia.cli import GIB
from cahokia.runtime.resources import ResourceGuard

from .artifacts import space


def available(seconds):
    report = ledger_report()
    if (
        type(seconds) is not int
        or seconds <= 0
        or report["open_session"] is not None
        or seconds > report["remaining_budget_seconds"]
    ):
        raise RuntimeError("invalid window, open session or insufficient campaign time")
    return sum(row["attempts"] for row in report["phases"].values())


class LimitExceeded(RuntimeError):
    """Stop at an intact optimizer boundary or abandon an unpublished build."""


class Limits:
    def __init__(self, deadline, *, clock=time.monotonic):
        self.clock = clock
        self.deadline = deadline
        self.guard = ResourceGuard(artifact_home(), power_telemetry_only=True)
        self.last_storage = float("-inf")
        self.last_reading = None

    @property
    def left(self):
        return self.deadline - self.clock()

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
            space()
            self.last_storage = self.clock()
        if self.left <= margin:
            raise LimitExceeded("time limit")
        return reading
