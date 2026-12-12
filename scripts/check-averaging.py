"""Independently rebuild averaged MLX weights and test norm and temperature controls."""

import argparse
import json
import math
import struct
import time
import uuid
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import ModelConfig
from cahokia.eval.confirmation import CONFIRMATION, frozen_panel, paired
from cahokia.eval.depth_review import INDEPENDENT_LOSS_TOLERANCE, PROTOCOL, file_digest, freeze_panel
from cahokia.eval.language import language_documents, mixture_nll, summarize_language
from cahokia.model import Cahokia
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.training.checkpoint import verify_generation

ARMS = ("raw", "mean", "norm_only", "direction_only", "all_four")


def rebuild(config, weights, arm):
    model = Cahokia(ModelConfig(**config))
    inventory = model.parameter_inventory()
    for tensors in weights:
        if inventory != {k: v.shape for k, v in tensors.items()} or any(v.dtype != mx.float32 for v in tensors.values()):
            raise ValueError("incompatible master weights")
    params = []
    for name in inventory:
        last = weights[-1][name]
        if arm == "raw":
            value = last
        else:
            members = weights if arm == "all_four" else weights[-2:]
            center = mx.mean(mx.stack([w[name] for w in members]), axis=0)
            if arm in ("norm_only", "direction_only"):
                ratio = mx.sqrt(mx.sum(center * center) / mx.sum(last * last))
                value = last * ratio if arm == "norm_only" else center / ratio
            else:
                value = center
        params.append((name, value))
    model.update(tree_unflatten(params))
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    if model.parameter_inventory() != inventory:
        raise ValueError("inventory changed")
    return model


def score(model, documents, payload, check, calibrate):
    scales = [k / 20 for k in range(16, 25)] if calibrate else [1.]
    rows = {k: [] for k in scales}
    for identity, doc in documents:
        totals = {k: 0. for k in scales}
        for offset in range(0, doc.length - 1, 1024):
            check()
            count = min(1024, doc.length - 1 - offset)
            tokens = struct.unpack_from(f"<{count + 1}H", payload, 2 * (doc.start + offset))
            logits = model(mx.array([tokens[:-1]]), 2)[0].astype(mx.float32)
            target = logits[mx.arange(count), mx.array(tokens[1:])]
            losses = [mx.sum(mx.logsumexp(logits * k, axis=-1) - target * k) for k in scales]
            mx.eval(losses)
            for k, loss in zip(scales, losses, strict=True):
                totals[k] += loss.item()
        for k, nll in totals.items():
            if not math.isfinite(nll):
                raise ValueError("nonfinite language loss")
            rows[k].append(dict(document_id=identity, domain=doc.domain, targets=doc.length - 1,
                                utf8_bytes=doc.utf8_bytes, loss_nats=nll))
    return rows


def summary(groups):
    full = summarize_language(groups["full"])
    return dict(pooled=full["bits_per_original_byte"], mixture_nll=mixture_nll(full),
                confirmation=summarize_language(groups["confirmation"])["bits_per_original_byte"],
                **{k: v["bits_per_original_byte"] for k, v in full["by_domain"].items()})


def reproduce(groups, expected):
    maximum = 0.
    for key, rows in groups.items():
        for a, b in zip(rows, expected[key], strict=True):
            if any(a[k] != b[k] for k in ("domain", "document_id", "targets", "utf8_bytes")):
                raise ValueError("unmatched document")
            error = abs(a["loss_nats"] - b["loss_nats"]) / a["targets"]
            if not math.isfinite(error) or error > INDEPENDENT_LOSS_TOLERANCE:
                raise ValueError("independent replication mismatch")
            maximum = max(maximum, error)
    return maximum


def run(args, allowance):
    home = artifact_home()
    guard = ResourceGuard(home)
    began = time.monotonic()

    def check():
        _, reason = guard.sample(mx.get_active_memory())
        if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() - began > min(allowance, 360) - 8:
            raise RuntimeError(reason or "control resource limit")

    if not mx.metal.is_available():
        raise RuntimeError("requires Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    base = home / "data/broad-v1"
    panel, docs = freeze_panel(base, home / f"private/language-depth/{PROTOCOL}.json")
    code, meta = frozen_panel()
    panels = {"full": ([(i, docs[i]) for i in panel["full"]], (base / "validation.uint16").read_bytes()),
              "confirmation": ([(d.source_cursor, d) for d in language_documents(code)],
                               (code / "validation.uint16").read_bytes())}
    prior = json.loads(args.receipt.read_text())
    if panel["fingerprint"] != prior["panel"] or prior["confirmation"] != CONFIRMATION:
        raise ValueError("panel changed")
    checkpoints = [item for pair in prior["pairs"] for item in pair["endpoints"]]
    states = [verify_generation(path) for path in args.pins]
    for state, path, item in zip(states, args.pins, checkpoints, strict=True):
        if (state["update"] != item["update"] or item["checkpoint"] != file_digest(path / "complete.json")
                or state["model"] != states[0]["model"] or state["tokenizer_sha256"] != meta["tokenizer_sha256"]):
            raise ValueError("checkpoint identity mismatch")
    weights = [mx.load(str(p / "model.safetensors")) for p in args.pins]
    result = dict(checkpoints=checkpoints, evaluator=file_digest(Path(__file__)), reference=file_digest(args.receipt),
                  panel=panel["fingerprint"], confirmation=CONFIRMATION, scores={}, max_document_errors={})
    controls = prior["observations"][-1]
    measured = {}
    for arm in ARMS:
        check()
        model = rebuild(states[0]["model"], weights, arm)
        scores = {k: score(model, *data, check, arm == "raw") for k, data in panels.items()}
        del model
        measured[arm] = {k: values[1.] for k, values in scores.items()}
        if arm == "raw":
            result["calibration"] = {k: summary({name: values[k] for name, values in scores.items()})
                                     for k in scores["full"]}
        if arm in ("raw", "mean"):
            reference = controls["endpoints"][-1] if arm == "raw" else controls["midpoint"]
            result["max_document_errors"][arm] = reproduce(measured[arm], reference)
        result["scores"][arm] = summary(measured[arm])
    result["minus_mean"] = {arm: {k: paired(measured["mean"][k], group, confirmation=k == "confirmation")
                                   for k, group in rows.items()} for arm, rows in measured.items() if arm != "mean"}
    result.update(seconds=time.monotonic() - began, peak_bytes=mx.get_peak_memory())
    with (home / "private" / f"controls-{uuid.uuid4().hex}.json").open("x") as stream:
        json.dump(dict(result, observations=measured), stream, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("pins", type=Path, nargs=4)
    args = parser.parse_args()
    with compute_session("averaging-controls") as remaining:
        run(args, remaining)
