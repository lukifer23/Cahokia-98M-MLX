"""Audit the complete fresh IV tensor tree and planning envelope without loading weights."""

import argparse
import json
from math import prod, sqrt
from pathlib import Path

from cahokia.iii.artifacts import check, read_json
from cahokia.iv.spec import GROUPS, inventory

DEL = "8e05fecb96dbf39194da2ce69ca296fcad8f747e15796d18743662718791bc7a"
FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"


def summary():
    weights, optimizer = inventory()
    by_module = {}
    for name, (action, shape, _) in weights.items():
        module = name.split(".")[0]
        row = by_module.setdefault(module, {"action": action, "leaves": 0, "parameters": 0})
        row["leaves"] += 1
        row["parameters"] += prod(shape)
    projected = dict(
        weights=len(weights),
        optimizer=len(optimizer),
        parameters=sum(prod(s) for _, s, _ in weights.values()),
        bytes=4 * sum(prod(s) for _, s, _ in weights.values())
        + sum(prod(s) * (8 if kind == "U64" else 4) for _, s, kind in optimizer.values()),
    )
    groups = {
        key: dict(
            parameters=sum(prod(s) for _, s, g in weights.values() if g == i),
            tensors=sum(g == i for _, _, g in weights.values()),
            step=0,
        )
        for i, key in enumerate(GROUPS)
    }
    return dict(modules=by_module, groups=groups, projected=projected, donor_parameters=0)


def envelope():
    """Exact payload sizes for the stated representation, excluding transient workspaces."""
    candidate = summary()["projected"]
    actions = 6 * 40 * 40 + 40
    return dict(
        training_state_bytes=candidate["bytes"],
        gradient_bytes=4 * candidate["parameters"],
        five_states_bytes=5 * candidate["bytes"],
        fp32_action_scores_bytes=4 * 4 * 8 * actions,
        fp32_comparison_hidden_bytes=4 * 4 * 35 * 35 * 32,
        fp32_prompt_attention_bytes=4 * 4 * 8 * 36 * 128,
        fp32_register_banks_bytes=4 * 4 * 8 * 8 * 512,
    )


def costs():
    """Sensitivity to per-stream slowdowns. Multipliers are assumptions, not benchmarks."""
    iii = check(read_json(FIGURES / "iii-deliberation-training.json"), DEL)
    seconds = {}
    for stream in ("text", "event"):
        cells = [row["warm"] for key, row in iii["timing"].items() if key.startswith(stream + "/")]
        seconds[stream] = sum(x["synchronized_seconds"] for x in cells) / sum(x["n"] for x in cells)
    projections = []
    for event_share in (0.125, 0.20, 0.25):
        for text, event, overhead in ((1.0, 1.5, 1.05), (1.05, 2.5, 1.10), (1.15, 4.0, 1.20)):
            cycle = (
                text * seconds["text"] + event_share / (1 - event_share) * event * seconds["event"]
            )
            rate = 4096 / (cycle * overhead)
            projections.append(
                dict(
                    text=text,
                    event=event,
                    event_share=event_share,
                    overhead=overhead,
                    targets_per_second=rate,
                    targets_120h=int(rate * 120 * 3600),
                )
            )
    saves = [s for job in iii["attempts"] for _, s in job["saves"]]
    # A 6 s save is a planning input. It includes verification, not only publication.
    return dict(
        iii2_warm_seconds=seconds,
        iii2_saves=dict(count=len(saves), total_seconds=sum(saves)),
        one_billion_120h_required=1e9 / (120 * 3600),
        projections=projections,
        cadence_seconds_at_six_second_save={
            str(hours): sqrt(2 * 6 * hours * 3600) for hours in (1, 4, 12, 24)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", action="store_true", help="list every model and optimizer leaf"
    )
    args = parser.parse_args()
    if args.inventory:
        weights, optimizer = inventory()
        report = dict(weights=weights, optimizer=optimizer)
    else:
        report = {**summary(), **costs(), "payloads": envelope()}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
