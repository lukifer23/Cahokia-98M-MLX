"""Versioned, MLX-independent contract. The inventory is checked against real leaves."""

import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[3] / "configs/cahokia-iii.toml"
VERSION = "cahokia-iii-v1"
DEPTHS = (1, 2, 3)
CLOCK_SIZE = 16
RETURN_SIZE = 48
SLOTS, OPS, ADDRESSES = 8, 8, 40
FIELDS = OPS + 2 * ADDRESSES
PLACES, SIGN, END = 10, 10, 11
DOC, PAD, USER, ASSISTANT, TURN, CALL = 0, 1, 3, 4, 5, 6
# Checked against every admitted tokenizer. ID order is part of the wire version.
MINUS = 22
DIGITS = (25, 26, 27, 28, 29, 30, 31, 32, 33, 34)
MATRICES = ("q", "k", "v", "out", "positive", "up", "down")


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def validate_scalars(obj):
    for field, kind in obj.__annotations__.items():
        x = getattr(obj, field)
        if kind in (int, float):
            if type(x) is not kind or not math.isfinite(x) or x <= 0:
                raise ValueError(f"invalid positive {kind.__name__} for {field}")


@dataclass(frozen=True)
class ModelSpec:
    layout: str
    shared_start: int
    width: int
    heads: int
    kv_heads: int
    ffn: int
    shared_ffn: int
    places_rank: int
    kernel: int
    window: int
    context_limit: int
    rope_base: float
    delta_chunk: int
    vocab: int
    message_init: float

    def __post_init__(self):
        validate_scalars(self)
        i = self.shared_start
        if (
            not isinstance(self.layout, str)
            or set(self.layout) != set("CSGD")
            or self.layout[i : i + 2] != "DG"
            or i + 2 >= len(self.layout)
            or self.layout.count("D") != 1
        ):
            raise ValueError("need a hybrid stack with one shared DG pair")
        if (
            self.width % self.heads
            or self.heads % self.kv_heads
            or self.dim % 4
            or self.delta_chunk != 16
            or self.kernel < 2
            or self.window > self.context_limit
            or self.rope_base <= 1
            or self.message_init >= 1
            or self.vocab != 16384
        ):
            raise ValueError("invalid dimensions or numerical policy")

    @property
    def dim(self):
        return self.width // self.heads

    @property
    def kv(self):
        return self.dim * self.kv_heads

    def inner(self, index):
        return self.shared_ffn if self.shared_start <= index < self.shared_start + 2 else self.ffn

    def order(self, depth):
        if type(depth) is not int or depth not in DEPTHS:
            raise ValueError("depth must be 1, 2 or 3")
        i = self.shared_start
        return tuple(range(i)) + (i, i + 1) * depth + tuple(range(i + 2, len(self.layout)))

    def inventory(self):
        w, k, h = self.width, self.kv, self.places_rank
        shapes = {
            "embedding": (self.vocab, w),
            "final_norm": (w,),
            "message": (w,),
            "clock.weight": (w, CLOCK_SIZE + 3),
            "bridge.weight": (w, RETURN_SIZE),
            "writer.weight": (SLOTS * FIELDS, w),
            "reader.query.weight": (h, w),
            "reader.progress.weight": (h, 18),
            "reader.select.weight": (END + 1, h),
            "reader.value.weight": (h, 14),
            "reader.output.weight": (w, h),
        }
        for i, kind in enumerate(self.layout):
            prefix = f"blocks.{i}."
            inner = self.inner(i)
            for name in MATRICES:
                incoming = inner if name == "down" else w
                outgoing = k if name in ("k", "v") else inner if name in ("up", "positive") else w
                shapes[prefix + name + ".weight"] = (outgoing, incoming)
            shapes[prefix + "ffn_norm"] = (w,)
            if kind == "C":
                shapes[prefix + "filter"] = (self.kernel, k)
            else:
                shapes[prefix + "gate"] = (
                    (2, self.dim // 2, self.heads) if kind == "D" else (self.dim, self.heads)
                )
        return shapes

    def optimizer_inventory(self):
        result = {}
        for i in range(3):
            result[f"states.{i}.step"] = ((), "U64")
            result[f"states.{i}.learning_rate"] = ((), "F32")
        for name, shape in self.inventory().items():
            group = ("muon", "embedding", "auxiliary").index(partition(name))
            for slot in ("v",) if group == 0 else ("m", "v"):
                result[f"states.{group}.{name}.{slot}"] = (shape, "F32")
        return result

    def summary(self):
        counts = {"muon": 0, "embedding": 0, "auxiliary": 0}
        shapes = self.inventory()
        for name, shape in shapes.items():
            counts[partition(name)] += math.prod(shape)
        parameters = sum(counts.values())
        return dict(
            parameters=parameters,
            leaves=len(shapes),
            groups=counts,
            reader=sum(math.prod(s) for k, s in shapes.items() if k.startswith("reader.")),
            # FP32 weights, Muon velocity, two AdamW moments, three U64
            # step counters and three F32 learning rates, before file headers.
            state_bytes=4 * parameters
            + sum(
                math.prod(s) * (8 if kind == "U64" else 4)
                for s, kind in self.optimizer_inventory().values()
            ),
        )


def partition(name):
    parts = name.split(".")
    if len(parts) == 4 and parts[0] == "blocks" and parts[2] in MATRICES and parts[3] == "weight":
        return "muon"
    return "embedding" if name == "embedding" else "auxiliary"


@dataclass(frozen=True)
class TrainingSpec:
    context: int
    text_targets: int
    event_length: int
    event_rows: int
    event_microbatch: int
    depths: tuple
    event_intervals: tuple
    warmup: int
    decay_fraction: float
    muon_lr: float
    adam_lr: float
    weight_decay: float
    ns_steps: int
    clip_norm: float
    answer_weight: float
    field_weight: float
    place_weight: float
    save_seconds: int
    validation_seconds: int

    def __post_init__(self):
        validate_scalars(self)
        if (
            any(type(i) is not int for i in (*self.depths, *self.event_intervals))
            or sorted(self.depths) != [1, 2, 2, 3]
            or len(self.event_intervals) != 4
            or min(self.event_intervals) < 2
            or self.text_targets % self.context
            or self.event_rows % self.event_microbatch
            or self.event_rows < 16
            or self.event_rows % 4
            or self.decay_fraction >= 1
            or self.weight_decay >= 1
            or self.save_seconds > 1200
            or self.validation_seconds > 1800
        ):
            raise ValueError("invalid curriculum, optimizer or recovery schedule")


@dataclass(frozen=True)
class Config:
    version: str
    seed: int
    model: ModelSpec
    training: TrainingSpec

    def __post_init__(self):
        if (
            self.version != VERSION
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or max(self.training.context, self.training.event_length) > self.model.context_limit
        ):
            raise ValueError("incompatible III configuration")

    @property
    def identity(self):
        return fingerprint(asdict(self))

    @classmethod
    def parse(cls, raw):
        if set(raw) != {"version", "seed", "model", "training"}:
            raise ValueError("unexpected configuration fields")
        train = dict(raw["training"])
        for field in ("depths", "event_intervals"):
            train[field] = tuple(train[field])
        return cls(raw["version"], raw["seed"], ModelSpec(**raw["model"]), TrainingSpec(**train))

    @classmethod
    def load(cls, path=DEFAULT):
        with Path(path).open("rb") as f:
            return cls.parse(tomllib.load(f))
