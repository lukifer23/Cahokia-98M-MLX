"""Read-only Standard comparisons of adjacent FP32 checkpoints and their weight midpoint."""

import argparse
import json
import math
import time
import uuid
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.eval.confirmation import CONFIRMATION, frozen_panel, paired
from cahokia.eval.depth_review import INDEPENDENT_LOSS_TOLERANCE, PROTOCOL, STANDARD_TOLERANCE, file_digest, freeze_panel
from cahokia.eval.language import language_documents, mixture_nll, score_documents, summarize_language
from cahokia.model.inference import load_checkpoint
from cahokia.runtime.resources import GIB, ResourceGuard


def interpolate(model, paths):
    shapes = model.parameter_inventory()
    a, b = [mx.load(str(path / "model.safetensors")) for path in paths]
    for weights in (a, b):
        if ({k: v.shape for k, v in weights.items()} != shapes or
                any(v.dtype != mx.float32 for v in weights.values())):
            raise ValueError("expected aligned FP32 master weights")
    model.load_weights([(k, ((a[k] + b[k]) * .5).astype(mx.bfloat16)) for k in shapes])
    mx.eval(model.parameters())
    if model.parameter_inventory() != shapes:
        raise ValueError("model structure changed")


def measure(model, panels, guard, deadline):
    result = {}
    for key, (root, docs, ids) in panels.items():
        rows = []
        scores = score_documents(model, root, context=1024, depth=2, documents=docs, check_loss=True)
        for identity, row in zip(ids, scores, strict=True):
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() >= deadline:
                raise RuntimeError(reason or "midpoint resource limit")
            difference = (row["loss_nats"] - row.pop("reference_loss_nats")) / row["targets"]
            if not math.isfinite(difference) or abs(difference) > INDEPENDENT_LOSS_TOLERANCE:
                raise ValueError("independent language loss mismatch")
            rows.append(dict(row, document_id=identity))
        result[key] = rows
    return result


def differences(a, b):
    return {k: paired(a[k], b[k], confirmation=k == "confirmation") for k in a}


def summarize(rows):
    full = summarize_language(rows["full"])
    return dict(pooled=full["bits_per_original_byte"], mixture_nll=mixture_nll(full),
                confirmation=summarize_language(rows["confirmation"])["bits_per_original_byte"],
                **{k: v["bits_per_original_byte"] for k, v in full["by_domain"].items()})


def analyze(first, last, midpoint):
    mean = {k: [dict(a, loss_nats=(a["loss_nats"] + b["loss_nats"]) / 2)
                for a, b in zip(first[k], last[k], strict=True)] for k in first}
    arms = {"first": first, "last": last, "mean_loss": mean}
    return dict(scores={k: summarize(v) for k, v in dict(arms, midpoint=midpoint).items()},
                last_minus_first=differences(first, last),
                midpoint_minus={k: differences(v, midpoint) for k, v in arms.items()})


def verify_reproduction(current, baseline):
    maximum = 0.
    for name, group in current.items():
        for a, b in zip(group, baseline[name]["2"], strict=True):
            if any(a[k] != b[k] for k in ("domain", "document_id", "targets", "utf8_bytes")):
                raise ValueError("different reference documents")
            delta = abs(a["loss_nats"] - b["loss_nats"]) / a["targets"]
            if not math.isfinite(delta) or delta > STANDARD_TOLERANCE:
                raise ValueError("reference endpoint differs")
            maximum = max(maximum, delta)
    return maximum


def run(args, allowance):
    began = time.monotonic()
    home = artifact_home()
    guard = ResourceGuard(home)
    base = home / "data/broad-v1"
    info, documents = freeze_panel(base, home / f"private/language-depth/{PROTOCOL}.json")
    confirm, metadata = frozen_panel()
    docs = language_documents(confirm)
    panels = {"full": (base, [documents[i] for i in info["full"]], info["full"]),
              "confirmation": (confirm, docs, [d.source_cursor for d in docs])}
    reference = json.loads(args.comparison.read_text())
    result = dict(protocol="checkpoint-midpoint-v1", panel=info["fingerprint"], confirmation=CONFIRMATION,
                  evaluator=file_digest(Path(__file__)), reference=file_digest(args.comparison), pairs=[])
    raw = []
    previous = 0
    for paths in args.pair:
        endpoints = []
        ids = []
        for path in paths:
            model, _, state = load_checkpoint(path, base / "tokenizer.json")
            if (state["update"] <= previous or state["phase"] != "broad-pretraining" or state["run"] != "broad-first"
                    or state["tokenizer_sha256"] != metadata["tokenizer_sha256"] or state["context"] != 1024):
                raise ValueError("incompatible or unordered checkpoints")
            if ids and any(state[k] != prior[k] for k in ("model", "schedule", "recipe", "dataset_prefix_sha256")):
                raise ValueError("different training configuration within pair")
            prior = state
            previous = state["update"]
            ids.append(dict(update=previous, checkpoint=file_digest(path / "complete.json")))
            endpoints.append(measure(model, panels, guard, began + allowance - 10))
        interpolate(model, paths)
        midpoint = measure(model, panels, guard, began + allowance - 10)
        del model
        raw.append(dict(endpoints=endpoints, midpoint=midpoint))
        result["pairs"].append(dict(endpoints=ids, **analyze(*endpoints, midpoint)))
    baseline = reference[str(previous)]
    if baseline["checkpoint"] != ids[-1]["checkpoint"]:
        raise ValueError("reference must include final endpoint")
    result["max_document_delta"] = verify_reproduction(endpoints[-1], baseline)
    result.update(elapsed_seconds=time.monotonic() - began, peak_bytes=mx.get_peak_memory())
    with (home / "private" / f"midpoint-{uuid.uuid4().hex}.json").open("x") as stream:
        json.dump(dict(result, observations=raw), stream, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="private three-depth comparison receipt")
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    args = parser.parse_args()
    with compute_session("checkpoint-midpoint") as remaining:
        run(args, min(360, remaining))
