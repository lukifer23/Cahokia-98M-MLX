"""Additions use the existing auxiliary AdamW partition. All sizes are explicit."""

from dataclasses import dataclass, replace, asdict
from cahokia.iii.config import ModelSpec, Config
from scripts.iii_pair.exposure import BASE, END

VERSION = "confluence-v1"
PREFIX = {"conv": (64, 5, 64), "bias": (64,), "role": (64, 3), "rel": (127,), "end": (64, 2)}


@dataclass(frozen=True)
class ConfluenceSpec(ModelSpec):
    release: str = VERSION

    def inventory(self):
        if self.release != VERSION or self.width != 768:
            raise ValueError("unregistered extension")
        return {
            **super().inventory(),
            **{"selector." + k: v for k, v in PREFIX.items()},
            "blend": (2, 64),
            "reader.progress.remaining": (self.places_rank, 11),
        }


def config():
    base = Config.load()
    return replace(base, model=ConfluenceSpec(**asdict(base.model)))
