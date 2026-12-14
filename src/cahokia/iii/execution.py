"""Causal timing, trusted operands and one bounded instruction dispatch."""

from dataclasses import dataclass
import math

from cahokia.compute.decimal import DecimalReturn
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import decode, INITIAL
from cahokia.data.events import Clock as CycleClock


@dataclass(frozen=True)
class Clock(CycleClock):
    def features(self):
        if any(
            v is not None and (type(v) not in (int, float) or not math.isfinite(v))
            for v in (self.utc, self.elapsed)
        ):
            raise ValueError("expected finite seconds or missing time")
        values = super().features()
        for period in (60, 4096):
            if self.elapsed is None:
                values.extend((0.0, 0.0))
            else:
                theta = math.tau * ((self.elapsed % period) / period)
                values.extend((math.cos(theta), math.sin(theta)))
        return values

    @property
    def availability(self):
        return int(self.utc is not None) * 2 + int(self.elapsed is not None)


@dataclass(frozen=True)
class Call:
    program: tuple
    result: DecimalReturn


def execute(engine, text, scores):
    try:
        inputs = strict_literals(text)
    except ValueError:
        return Call((), DecimalReturn("unavailable"))
    program = decode(scores, len(inputs))
    return Call(program, engine.run(program, inputs))


def expression(program, count):
    """Compare the result tree and all potentially overflowing register expressions."""
    registers = (
        [("literal", i) for i in range(count)]
        + [None] * (32 - count)
        + [("constant", i) for i in INITIAL]
    )
    checked = set()
    last = None
    for i, (op, a, b) in enumerate(program):
        lhs, rhs = registers[a], registers[b]
        if op in (2, 4, 6, 7) and repr(lhs) > repr(rhs):
            lhs, rhs = rhs, lhs
        last = lhs if op == 1 else (op, lhs, rhs)
        # The engine aborts on *any* overflow, even when a later write ignores it.
        if op in (2, 3, 4):
            checked.add(last)
        registers[32 + i] = last
    return last, frozenset(checked)


def support(engine, reference, proposed, inputs):
    """Call only after the two programs verifiably agree on the original inputs."""
    if not reference or not proposed:
        raise ValueError("comparison requires both programs")
    if reference == proposed:
        return "reference"
    if expression(reference, len(inputs)) == expression(proposed, len(inputs)):
        return "structural"
    compared = 0
    for i, n in enumerate(inputs):
        for candidate in (n - 1, n + 1, 0 if n != 0 else -3):
            values = (*inputs[:i], candidate, *inputs[i + 1 :])
            wanted = engine.run(reference, values)
            if wanted.status != "ok":
                continue
            compared += 1
            actual = engine.run(proposed, values)
            if actual.status != "ok" or actual.value != wanted.value:
                return "accidental"
    return "probed" if compared else "untested"
