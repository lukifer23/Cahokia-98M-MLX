"""Read-only scale and selectivity check on the first amended event batches."""

from collections import defaultdict
import numpy as np

import mlx.core as mx
from mlx.utils import tree_map
from cahokia.iv.grounding import grounded
from cahokia.iv.repair_material import event_rows, start
from cahokia.iv.schedule import bucket, event_depth


def probe(model, tick):
    heads = defaultdict(list)
    pointers = []
    cosines = []
    rms = defaultdict(list)
    for index in range(start(1), start(1) + 16):
        rows = event_rows(1, index)
        depth = event_depth(1, index)
        b, _ = grounded(rows, bucket(1, index), depth=depth)
        event = model.event(
            mx.array(b["x"]), depth, prompt=tree_map(mx.array, b["prompt"]), observe="audit"
        )
        active = np.asarray(event["memory"]["live"])
        final = np.asarray(event["memory"]["slots"], dtype=float)
        for tag, limit in (
            ("input0", 1),
            ("middle0", 2),
            ("projected0", 3),
            ("output0", 4),
            ("output1", 7),
        ):
            values = np.asarray(event["history"][0][tag], dtype=float)
            norms = np.sqrt(np.mean(values**2, -1))
            if norms[:, :32].max() > limit + 1e-4:
                raise ValueError("unbounded occurrence residual")
            rms[tag].extend(norms[active].tolist())
        for j, row in enumerate(rows):
            slots = final[j, :32][active[j, :32]]
            if len(slots) > 1:
                unit = slots / np.linalg.norm(slots, axis=-1, keepdims=True)
                cosines.extend((unit @ unit.T)[np.triu_indices(len(unit), k=1)].tolist())

            if row.direct >= 0:
                x = np.asarray(event["history"][-1]["lookup"][j], dtype=float)
                pointers.append(
                    [
                        x.argmax() == row.direct,
                        x.argmax() >= 32,
                        np.logaddexp.reduce(x) - x[row.direct],
                    ]
                )
        for step, aux in enumerate(event["history"]):
            for layer in (0, 1):
                x = np.asarray(aux["cross" + str(layer)], dtype=float)
                for i, j in zip(*np.nonzero(b["anchors"][..., 0] >= 0), strict=True):
                    a, e = b["anchors"][i, j]
                    n = int(b["prompt"]["end"][i]) + 1
                    logits = x[i, :, j, :n]
                    top = logits.argmax(-1)
                    z = logits - np.logaddexp.reduce(logits, axis=-1)[:, None]
                    gap = -z[:, a:e].mean(-1)
                    value = np.stack(
                        [
                            logits.std(-1),
                            gap,
                            np.exp(z).max(-1),
                            np.logical_and(top >= a, top < e),
                            (top == 0),
                            (top == n - 1),
                            top == b["prompt"]["at"][i, j],
                            (np.exp(z).max(-1) > 0.9999),
                            np.abs(top - b["prompt"]["at"][i, j]) <= 6,
                        ],
                        -1,
                    )
                    heads[(step, layer)].append(value)
        tick()
    results = {}
    fields = "spread nll top_probability name_hit user assistant literal saturated nearby".split()
    for (step, layer), values in heads.items():
        raw = np.stack(values)
        numbers = raw.mean(axis=0)
        if np.any(numbers[:, 7] >= 0.98):
            raise ArithmeticError("persistent prompt attention saturation")
        label = f"{step + 1}/{layer}"
        results[label] = dict(
            names=len(values),
            heads=[dict(zip(fields, row.tolist(), strict=True)) for row in numbers],
        )

    direct = np.asarray(pointers).mean(0).tolist()
    print("Median cosine", float(np.median(cosines)), "direct attention", direct, flush=True)
    return dict(
        groups=results,
        first_event=start(1),
        events=16,
        direct=len(pointers),
        direct_correct=direct[0],
        nonliteral=direct[1],
        direct_nll=direct[2],
        median_cosine=float(np.median(cosines)),
        median_rms={k: float(np.median(x)) for k, x in rms.items()},
    )
