"""Cahokia II fixed instruction set. The network chooses addresses, never module bytes."""

import hashlib
import math
import re
from dataclasses import dataclass
from importlib.resources import files

import wasmtime

from cahokia.compute import MAX_I32, MIN_I32

DIGEST = "f4795cfba416c041dcceba47906e3ce4e5ac3ae68fe30e4f6781d8f6bd31a21d"
OPS = ("halt", "load", "add", "sub", "mul", "cmp", "min", "max")
INITIAL = (0, 1, -1, 2, 10, 60, 100, 3600)
STATUS = ("ok", "invalid", "overflow", "unavailable")
FUEL = 128


def literals(text):
    """Extract standalone decimal integers in reading order. Never split a decimal or range."""
    if len(text) > 65536:
        raise ValueError("excess tool input")
    values = []
    for match in re.finditer(r"[+-]?[0-9]+", text):
        left, right = text[:match.start()], text[match.end():]
        if ((left and (left[-1].isalnum() or left[-1] in "+-_/"))
                or (right and (right[0].isalnum() or right[0] in "+-_/"))
                or re.search(r"\d[.,:]$", left) or re.match(r"[.,:]\d", right)):
            raise ValueError("ambiguous numeric literal")
        value = int(match.group())
        if len(values) == 32 or not MIN_I32 <= value <= MAX_I32:
            raise ValueError("literal capacity exceeded")
        values.append(value)
    return tuple(values)


@dataclass(frozen=True)
class Execution:
    status: str
    value: int | None = None
    opcode: int = 0
    trace: tuple = ()
    fuel: int = 0

    def features(self):
        return ([float(((self.value or 0) >> i) & 1) for i in range(32)]
                + [float(self.opcode == i) for i in range(8)]
                + [float(self.status == label) for label in STATUS]
                + [float((len(self.trace) >> i) & 1) for i in range(4)])


def decode(rows, count):
    if len(rows) != 8 or not 0 <= count <= 32:
        raise ValueError("invalid program shape")
    program = []
    choices = (*range(count), *range(32, 40))
    for row in rows:
        if len(row) != 88 or not all(map(math.isfinite, row)):
            raise ValueError("invalid writer scores")
        op = max(range(8), key=row.__getitem__)
        if op == 0:
            break
        a = max(choices, key=lambda i: row[8+i])
        b = max(choices, key=lambda i: row[48+i]) if op != 1 else 32
        program.append((op, a, b))
    return tuple(program)


def validate(program, inputs):
    if not 1 <= len(program) <= 8 or len(inputs) > 32:
        return False
    if any(type(n) is not int or not MIN_I32 <= n <= MAX_I32 for n in inputs):
        return False
    for instruction in program:
        if not isinstance(instruction, tuple) or len(instruction) != 3:
            return False
        if any(type(i) is not int for i in instruction):
            return False
        op, a, b = instruction
        if op not in range(1, 8) or any(not (0 <= i < len(inputs) or 32 <= i < 40) for i in (a, b)):
            return False
    return True


class ProgramEngine:
    def __init__(self):
        source = files(__package__).joinpath("program.wat").read_bytes()
        if hashlib.sha256(source).hexdigest() != DIGEST:
            raise RuntimeError("instruction module changed")
        config = wasmtime.Config()
        config.consume_fuel = True
        self.engine = wasmtime.Engine(config)
        self.module = wasmtime.Module(self.engine, wasmtime.wat2wasm(source))
        if self.module.imports or {x.name for x in self.module.exports} != set(OPS[1:]):
            raise RuntimeError("invalid instruction interface")
        for export in self.module.exports:
            fn = export.type
            if (not isinstance(fn, wasmtime.FuncType) or list(map(str, fn.params)) != ["i64", "i64"]
                    or list(map(str, fn.results)) != ["i64"]):
                raise RuntimeError("invalid instruction type")

    def run(self, program, inputs):
        if not validate(program, inputs):
            return Execution("invalid")
        store = wasmtime.Store(self.engine)
        store.set_limits(memory_size=0, table_elements=0, instances=1, tables=0, memories=0)
        store.set_fuel(FUEL)
        exports = wasmtime.Instance(store, self.module, []).exports(store)
        memory = list(inputs) + [None] * (32 - len(inputs)) + list(INITIAL)
        trace = []
        for index, (op, lhs, rhs) in enumerate(program):
            a, b = memory[lhs], memory[rhs]
            value = exports[OPS[op]](store, a, b)
            reference = (None, a, a+b, a-b, a*b, (a > b) - (a < b), min(a, b), max(a, b))[op]
            if value != reference:
                raise ArithmeticError("WASM register verification failed")
            if not MIN_I32 <= value <= MAX_I32:
                return Execution("overflow", None, op, tuple(trace), FUEL - store.get_fuel())
            memory[32+index] = value
            trace.append(value)
        return Execution("ok", value, op, tuple(trace), FUEL - store.get_fuel())
