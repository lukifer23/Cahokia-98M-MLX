"""Reproduce the Assembly design arithmetic. Reads only public III specifications and data."""

import argparse
import json
from math import prod, sqrt
from pathlib import Path

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import partition
from scripts.confluence_next.recipe import config

DEL = "8e05fecb96dbf39194da2ce69ca296fcad8f747e15796d18743662718791bc7a"
FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"


def additions():
    """Proposed weight shapes in output-first order. Packed axes do not tie distinct rows."""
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


def inventory():
    """Map complete weight and optimizer names to their proposed disposition and shape."""
    base = config().model
    if base.summary()["parameters"] != 79_968_063:
        raise ValueError("unexpected revised parent inventory")
    removed = {"writer", "selector", "blend"}
    donor = base.inventory()
    fresh = additions()
    if donor.keys() & fresh.keys():
        raise ValueError("overlapping tensor names")
    weights, optimizer = {}, {}
    for name, shape in (donor | fresh).items():
        if name in donor:
            status = "archive" if name.split(".")[0] in removed else "copy"
            group = ("muon", "embedding", "auxiliary").index(partition(name))
        else:
            status, group = "initialize", 3
        weights[name] = (status, shape, group)
        for moment in ("v",) if group == 0 else ("m", "v"):
            optimizer[f"states.{group}.{name}.{moment}"] = (status, shape, "F32")
    for i in range(4):
        for field, dtype in (("step", "U64"), ("learning_rate", "F32")):
            optimizer[f"states.{i}.{field}"] = ("copy" if i < 3 else "initialize", (), dtype)
    source = {k: (s, t) for k, (action, s, t) in optimizer.items() if action != "initialize"}
    if source != base.optimizer_inventory():
        raise ValueError("donor optimizer mismatch")
    return weights, optimizer


def summary():
    weights, optimizer = inventory()
    by_module = {}
    for name, (action, shape, _) in weights.items():
        module = name.split(".")[0]
        row = by_module.setdefault(module, {"action": action, "leaves": 0, "parameters": 0})
        row["leaves"] += 1
        row["parameters"] += prod(shape)
    actions = {}
    for action in ("copy", "archive", "initialize"):
        params = [prod(s) for a, s, _ in weights.values() if a == action]
        state = [
            prod(s) * (8 if kind == "U64" else 4)
            for a, s, kind in optimizer.values()
            if a == action
        ]
        actions[action] = dict(
            weights=len(params),
            optimizer=len(state),
            parameters=sum(params),
            bytes=4 * sum(params) + sum(state),
        )
    projected = {k: actions["copy"][k] + actions["initialize"][k] for k in actions["copy"]}
    return dict(modules=by_module, actions=actions, projected=projected)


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
    scenarios = []
    for text, event, overhead in ((1.00, 1.5, 1.05), (1.05, 2.5, 1.10), (1.15, 4.0, 1.20)):
        cycle = 3 * text * seconds["text"] + event * seconds["event"]
        scenarios.append(
            dict(
                text=text,
                event=event,
                overhead=overhead,
                targets_per_second=3 * 4096 / (cycle * overhead),
                hours=8192 * cycle * overhead / 3600,
            )
        )
    saves = [s for job in iii["attempts"] for _, s in job["saves"]]
    # A 6 s save is a planning input. It includes verification, not only publication.
    return dict(
        iii2_warm_seconds=seconds,
        iii2_saves=dict(count=len(saves), total_seconds=sum(saves)),
        qualification=dict(text=768, event=256, targets=768 * 4096, presentations=256 * 16),
        exposure=dict(text=24576, event=8192, targets=24576 * 4096, presentations=8192 * 16),
        projections=scenarios,
        cadence_seconds_at_six_second_save={
            str(hours): sqrt(2 * 6 * hours * 3600) for hours in (1, 4, 12, 24)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true", help="list every proposed leaf")
    args = parser.parse_args()
    if args.inventory:
        weights, optimizer = inventory()
        report = dict(weights=weights, optimizer=optimizer)
    else:
        report = {**summary(), **costs(), "payloads": envelope()}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
