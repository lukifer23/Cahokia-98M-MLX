"""The fresh Assembly shape contract. No historical training recipe or checkpoint is read."""

from dataclasses import dataclass

from cahokia.iii.config import ModelSpec, partition

SEED = 20261223
GROUPS = ("muon", "embedding", "auxiliary", "event")
ACTIONS = 6 * 40**2 + 40
WIDTH = 512
HEADS = 8
SLOTS = 8
VOCAB = 16384
VERSION = "assembly-v1"


def additions():
    """Specialized weight shapes in output-first order. Packed axes do not tie distinct rows."""
    d, w, heads, ff = 512, 768, 8, 1280
    new = {
        "interface.context": (d, w),
        "interface.word": (d, w),
        "interface.query": (d, w),
        "interface.number": (d, 32),
        "interface.kind": (8, d),
        "interface.periods": (w, 24),
        "interface.distance": (heads, 129),
        "interface.carry": (d,),
        "binding.identity": (128, d),
        "binding.previous": (2, 128, d),
        "binding.null": (128,),
        "binding.roles": (5, d),
        "compare.nodes": (2, 32, d),
        "compare.delta": (32, 10),
        "compare.bias": (32,),
        "compare.order": (4, 32),
        "compare.offset": (4,),
        "compare.attention": (heads, 6),
        "answer.route": (d,),
        "answer.bias": (1,),
        "answer.output": (w, d),
        "answer.gain": (w,),
        "prefix.op": (7, d),
        "prefix.start": (d,),
        "prefix.slot": (8, d),
        "prefix.register": (8, d),
        "prefix.arguments": (2, d, d),
        "prefix.write": (d, d),
        "action.op": (7, d),
        "action.query": (13, 64, d),
        "action.key": (2, 64, d),
        "action.pair": (2, 32, d),
        "action.gate": (6, 32, d),
        "action.stop": (d,),
        "action.stop_bias": (1,),
        "action.compatible": (d,),
        "action.compatible_bias": (1,),
    }
    for stack in ("memory", "decoder"):
        for index in range(2):
            layer = f"{stack}.{index}."
            for kind in ("self", "cross"):
                for item in ("q", "k", "v", "out"):
                    new[layer + kind + "." + item] = (d, d)
                new[layer + kind + ".norm"] = (d,)
            new[layer + "up"] = new[layer + "gate"] = (ff, d)
            new[layer + "down"] = (d, ff)
            new[layer + "ff_norm"] = (d,)
        new[stack + ".norm"] = (d,)
    return new


class AssemblySpec(ModelSpec):
    def inventory(self):
        base = super().inventory()
        del base["writer.weight"]
        base["reader.progress.remaining"] = (self.places_rank, 11)
        specialized = additions()
        if base.keys() & specialized.keys():
            raise ValueError("overlapping tensor names")
        return base | specialized

    def optimizer_inventory(self):
        return {k: (s, t) for k, (_, s, t) in inventory(self)[1].items()}

    def summary(self):
        from math import prod

        weights, optimizer = inventory(self)
        params = sum(prod(s) for _, s, _ in weights.values())
        return dict(
            parameters=params,
            leaves=len(weights),
            groups={
                key: sum(prod(s) for _, s, g in weights.values() if g == i)
                for i, key in enumerate(GROUPS)
            },
            state_bytes=params * 4
            + sum(prod(s) * (8 if t == "U64" else 4) for _, s, t in optimizer.values()),
        )


MODEL = AssemblySpec(
    layout="CSCGSDGSCGCG",
    shared_start=5,
    width=768,
    heads=12,
    kv_heads=3,
    ffn=1792,
    shared_ffn=1664,
    places_rank=64,
    kernel=4,
    window=256,
    context_limit=16384,
    rope_base=100000.0,
    delta_chunk=16,
    vocab=VOCAB,
    message_init=0.01,
)


@dataclass(frozen=True)
class Config:
    model: AssemblySpec = MODEL
    seed: int = SEED
    version: str = VERSION


def inventory(model=MODEL):
    """All model and optimizer leaves start in this campaign, including step counters."""
    weights, optimizer = {}, {}
    specialized = additions()
    for name, shape in model.inventory().items():
        event_only = name in specialized or name.startswith(("reader.", "bridge."))
        group = 3 if event_only else GROUPS.index(partition(name))
        weights[name] = ("initialize", shape, group)
        for moment in ("v",) if group == 0 else ("m", "v"):
            optimizer[f"states.{group}.{name}.{moment}"] = ("initialize", shape, "F32")
    for i in range(len(GROUPS)):
        for field, dtype in (("step", "U64"), ("learning_rate", "F32")):
            optimizer[f"states.{i}.{field}"] = ("initialize", (), dtype)
    return weights, optimizer
