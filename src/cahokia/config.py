from dataclasses import dataclass

WIDTH = 768
VOCAB = 16_384
QUERY_HEADS = 12
HEAD_DIM = 64
PARAMETERS = 97_536_768
DEPTHS = (1, 2, 3)


def execution_order(depth):
    if depth not in (1, 2, 3, 4):
        raise ValueError("depth must be 1–3, or 4 for out-of-distribution inference")
    return (0, 1, 2, 3, 4) + (5, 6) * depth + (7, 8, 9, 10, 11)


@dataclass(frozen=True)
class ModelConfig:
    kv_heads: int = 3
    rope_base: float = 100_000.0
    rope_scale: float = 1.0
    context_limit: int = 16_384
    seed: int = 20261206

    def __post_init__(self):
        if self.kv_heads not in (3, 6):
            raise ValueError("KV heads must be three or six")
        if not (self.rope_base > 1 and 0 < self.rope_scale <= 1):
            raise ValueError("invalid RoPE base or position scale")
        if not 1 <= self.context_limit <= 16_384:
            raise ValueError("context limit must be between 1 and 16384")

    @property
    def ffn_width(self):
        return 2432 if self.kv_heads == 3 else 2304
