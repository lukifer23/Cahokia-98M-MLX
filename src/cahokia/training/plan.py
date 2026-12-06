import tomllib
from dataclasses import dataclass


@dataclass(frozen=True)
class PretrainPlan:
    dataset_name: str
    recipe: str
    context: int
    accumulation: int
    ns_steps: int
    warmup_updates: int
    standard_updates: int
    checkpoint_seconds: int
    validation_documents: int
    validation_seconds: int

    def __post_init__(self):
        if self.dataset_name != "broad-v1" or self.recipe != "hybrid":
            raise ValueError("the broad pretraining plan requires the verified mixture and hybrid Muon")
        if self.context not in (512, 1024, 2048, 4096, 8192) or not 1 <= self.accumulation <= 8:
            raise ValueError("unsupported microbatch shape")
        if self.ns_steps not in (3, 5) or min(self.warmup_updates, self.standard_updates) < 1:
            raise ValueError("invalid optimizer or depth schedule")
        if min(self.checkpoint_seconds, self.validation_seconds) < 60 or not 3 <= self.validation_documents <= 72:
            raise ValueError("invalid validation or recovery interval")

    @classmethod
    def read(cls, path):
        with path.open("rb") as handle:
            return cls(**tomllib.load(handle))
