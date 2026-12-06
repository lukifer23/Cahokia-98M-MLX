"""Validated integer arithmetic on the bundled WebAssembly module."""

import hashlib
import json
import time
from dataclasses import dataclass
from importlib.resources import files

import wasmtime

MIN_I32 = -(1 << 31)
MAX_I32 = (1 << 31) - 1
MAX_REQUEST_BYTES = 512
MAX_ARGUMENTS = 8
MAX_CALLS = 2
MAX_CALL_TOKENS = 96
MODULE_SHA256 = "1bc5de79f0e0f179b1a22838c39a4242fd92a59661c5304a869ad38985d44ac0"
OPS = frozenset({"add", "sub", "cmp", "sum"})
FUEL = 128
TOOL_CONDITIONS = ("tokens", "hidden", "corrupt", "wrong-operand")


@dataclass(frozen=True)
class Call:
    op: str
    args: tuple[int, ...]

    def __post_init__(self):
        if type(self.op) is not str or self.op not in OPS:
            raise ValueError("unknown operation")
        if type(self.args) is not tuple:
            raise ValueError("expected integer arguments")
        if self.op == "sum":
            valid_arity = 1 <= len(self.args) <= MAX_ARGUMENTS
        else:
            valid_arity = len(self.args) == 2
        if not valid_arity or any(type(value) is not int or not MIN_I32 <= value <= MAX_I32 for value in self.args):
            raise ValueError("invalid arithmetic arguments")

    def text(self):
        return json.dumps({"op": self.op, "args": self.args}, separators=(",", ":"))


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate arithmetic field")
        result[key] = value
    return result


def parse_call(text):
    if type(text) is not str or len(text) > MAX_REQUEST_BYTES or not text.isascii():
        raise ValueError("arithmetic request exceeds input bounds")
    try:
        body = json.loads(text, object_pairs_hook=unique_pairs)
    except RecursionError as exc:
        raise ValueError("arithmetic request nesting exceeds bounds") from exc
    if type(body) is not dict or body.keys() != {"op", "args"} or type(body["args"]) is not list:
        raise ValueError("arithmetic request requires exactly op and args")
    return Call(body["op"], tuple(body["args"]))


def reference(call):
    args = call.args
    if call.op == "add":
        return args[0] + args[1]
    if call.op == "sub":
        return args[0] - args[1]
    if call.op == "cmp":
        return (args[0] > args[1]) - (args[0] < args[1])
    return sum(args)


@dataclass(frozen=True)
class Result:
    value: int | None
    error: str | None
    fuel: int
    seconds: float

    def text(self):
        contents = {"value": self.value} if self.error is None else {"error": self.error}
        return json.dumps(contents, separators=(",", ":"))


class Arithmetic:
    def __init__(self):
        config = wasmtime.Config()
        config.consume_fuel = True
        self.engine = wasmtime.Engine(config)
        payload = files(__package__).joinpath("arithmetic.wasm").read_bytes()
        if hashlib.sha256(payload).hexdigest() != MODULE_SHA256:
            raise RuntimeError("bundled arithmetic module digest differs")
        self.module = wasmtime.Module(self.engine, payload)
        if self.module.imports or {export.name for export in self.module.exports} != OPS:
            raise RuntimeError("unexpected arithmetic module interface")
        if not all(isinstance(export.type, wasmtime.FuncType) for export in self.module.exports):
            raise RuntimeError("invalid arithmetic module export")

    def execute(self, call):
        if not isinstance(call, Call):
            raise ValueError("arithmetic requires a validated call")
        start = time.monotonic()
        store = wasmtime.Store(self.engine)
        store.set_limits(memory_size=0, table_elements=0, instances=1, tables=0, memories=0)
        store.set_fuel(FUEL)
        instance = wasmtime.Instance(store, self.module, [])
        padded = call.args + (0,) * (MAX_ARGUMENTS - len(call.args)) if call.op == "sum" else call.args
        value = instance.exports(store)[call.op](store, *padded)
        if value != reference(call):
            raise RuntimeError("WebAssembly arithmetic disagrees with host verifier")
        error = None if MIN_I32 <= value <= MAX_I32 else "overflow"
        return Result(None if error else value, error, FUEL - store.get_fuel(), time.monotonic() - start)


def neighboring(value):
    return value + 1 if value < MAX_I32 else value - 1


def observed_result(arithmetic, call, condition):
    """Return supplied JSON, the actual verification result, and the executed call."""
    if condition not in TOOL_CONDITIONS:
        raise ValueError("unknown arithmetic condition")
    executed = call
    if condition == "wrong-operand":
        first, *others = call.args
        if call.op == "cmp" and first != others[0]:
            changed = others[0]
        else:
            changed = neighboring(first)
        executed = Call(call.op, (changed, *others))
    result = arithmetic.execute(executed)
    if condition == "corrupt" and result.error is None:
        changed = (-result.value or 1) if call.op == "cmp" else neighboring(result.value)
        supplied = json.dumps({"value": changed}, separators=(",", ":"))
    else:
        supplied = result.text()
    return supplied, result, executed
