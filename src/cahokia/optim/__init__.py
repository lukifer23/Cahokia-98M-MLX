import mlx.optimizers as optim
from mlx.utils import tree_flatten

MATRICES = {"q", "k", "v", "out", "up", "positive", "down"}


class DecoupledMuon(optim.Muon):
    def __init__(self, learning_rate, *, weight_decay, ns_steps):
        super().__init__(learning_rate, weight_decay=0, ns_steps=ns_steps)
        self.decoupled_decay = weight_decay

    def apply_single(self, gradient, parameter, state):
        decayed = parameter * (1 - self.learning_rate * self.decoupled_decay)
        return super().apply_single(gradient, decayed, state)


def is_internal_matrix(name, value):
    fields = name.split(".")
    return len(fields) == 4 and fields[0] == "blocks" and fields[2] in MATRICES and fields[3] == "weight"


def optimizer_for(model, recipe, ns_steps=5):
    parameters = model.trainable_parameters()
    matrices = [(name, weight) for name, weight in tree_flatten(parameters) if is_internal_matrix(name, weight)]
    if len(matrices) != 84 or any(weight.ndim != 2 for _, weight in matrices):
        raise ValueError("unexpected logical matrix inventory")
    if recipe == "hybrid":
        internal = DecoupledMuon(0.015, weight_decay=0.01, ns_steps=ns_steps)
    elif recipe == "adamw":
        internal = optim.AdamW(0.001, betas=[0.9, 0.95], weight_decay=0.01, bias_correction=False)
    else:
        raise ValueError(f"unknown optimizer recipe: {recipe}")
    embedding = optim.AdamW(0.001, betas=[0.9, 0.95], weight_decay=0.01, bias_correction=False)
    auxiliary = optim.AdamW(0.001, betas=[0.9, 0.95], weight_decay=0, bias_correction=False)
    optimizer = optim.MultiOptimizer(
        [internal, embedding, auxiliary],
        [is_internal_matrix, lambda name, _: name == "embedding"],
    )
    optimizer.init(parameters)
    return optimizer
