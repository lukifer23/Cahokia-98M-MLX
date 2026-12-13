"""Lossless integer features on verified returns. The executor and wire metadata are unchanged."""

from dataclasses import dataclass
from struct import pack, unpack

from cahokia.compute import MAX_I32, MIN_I32
from cahokia.compute.program import Execution, ProgramEngine

VERSION = "ii-decimal-place-v1"


# Match the FP32 value recorded and projected on device, including for .tolist() audits.
SCALED = unpack("<10f", pack("<10f", *(i/9 for i in range(10))))


def digits(value):
    """Least significant first. Zero has one occupied decimal place."""
    if type(value) is not int or not MIN_I32 <= value <= MAX_I32:
        raise ValueError("expected a signed i32")
    magnitude = abs(value)
    d, present = [], []
    for j in range(10):
        present.append(float(j == 0 or magnitude > 0))
        magnitude, digit = divmod(magnitude, 10)
        d.append(digit)
    return [SCALED[v] for v in d] + present + [float(v % 2) for v in d] + [float(value == 0), float(value < 0)]


@dataclass(frozen=True)
class DecimalReturn(Execution):
    def features(self):
        # No payload on a failed computation. A genuine zero has an explicit zero flag.
        payload = digits(self.value) if self.value is not None else [0.] * 32
        return payload + super().features()[32:]


class DecimalEngine(ProgramEngine):
    def run(self, program, inputs):
        return DecimalReturn(**vars(super().run(program, inputs)))
