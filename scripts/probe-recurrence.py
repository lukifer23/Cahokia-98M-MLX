"""Read-only factorial test of third-pass direction and RMS, with frozen endpoint checks."""
import argparse
import json
import math
import struct
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.eval.depth_review import DOMAINS, PROTOCOL, STANDARD_TOLERANCE, file_digest, freeze_panel, stratified_delta
from cahokia.eval.language import summarize_language
from cahokia.model import EPSILON
from cahokia.model.inference import load_checkpoint
from cahokia.runtime.resources import GIB, ResourceGuard

ARMS = ("standard", "deep", "direction", "radius", "midpoint")
PANEL = "88cc2a3684c8fc8f0b4570656c24319ca84bd4bdcf90c72b9ecd2febd4568914"


def rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True))


def branch(second, third):
    a, b = second.astype(mx.float32), third.astype(mx.float32)
    ratio = rms(b) / mx.maximum(rms(a), 1e-12)
    return {"standard": second, "deep": third, "direction": (b / mx.maximum(ratio, 1e-12)).astype(second.dtype),
            "radius": (a * ratio).astype(second.dtype), "midpoint": ((a + b) * .5).astype(second.dtype)}


def window(model, ids):
    x = model.input_embeddings(mx.array([ids[:-1]])).astype(mx.bfloat16)
    targets = mx.array([ids[1:]])
    for block in model.blocks[:5]:
        x, _ = block(x, 0)
    states = []
    for _ in range(3):
        for block in model.blocks[5:7]:
            x, _ = block(x, 0)
        states.append(x)
    a, b, c = (value.astype(mx.float32) for value in states)
    u, v = b - a, c - b
    cosine = mx.mean(u * v, axis=-1, keepdims=True) / mx.maximum(rms(u) * rms(v), 1e-12)
    diagnostics = {"step_cosine": mx.sum(cosine), "step2_rms": mx.sum(rms(u)), "step3_rms": mx.sum(rms(v)),
                   "rms_ratio": mx.sum(rms(c) / mx.maximum(rms(b), 1e-12))}
    mx.eval(states, diagnostics)
    loss = {}
    for name, hidden in branch(states[1], states[2]).items():
        for block in model.blocks[7:]:
            hidden, _ = block(hidden, 0)
        norm = mx.fast.rms_norm(hidden, model.final_norm.astype(hidden.dtype), EPSILON)
        loss[name] = mx.sum(mx.fast.cross_entropy(model.logits(norm), targets)).item()
    values = {**loss, **{k: v.item() for k, v in diagnostics.items()}}
    if not all(map(math.isfinite, values.values())):
        raise ArithmeticError("nonfinite probe")
    return values


def controls(receipt, checkpoint):
    with receipt.open() as f:
        header = json.loads(next(f))
        expected = dict(protocol=PROTOCOL, checkpoint_sha256=checkpoint, panel="full", panel_fingerprint=PANEL,
                        context=1024, precision="bfloat16", document_count=72)
        if any(header[k] != v for k, v in expected.items()):
            raise ValueError("control provenance mismatch")
        records = [json.loads(line) for line in f]
    if records[-1]["record"] != "summary" or not records[-1]["standard_verification"]:
        raise ValueError("control receipt lacks Standard verification")
    rows = {(r["document_id"], r["depth"]): r for r in records[:-1]}
    if len(rows) != 216 or len(records) != 217:
        raise ValueError("incomplete control panel")
    return rows


def summarize(rows):
    scores = {arm: summarize_language([dict(r, loss_nats=r[arm]) for r in rows]) for arm in ARMS}
    effects = {}
    for arm, base in (("deep", "standard"), ("direction", "standard"), ("radius", "standard"),
                      ("midpoint", "standard"), ("midpoint", "deep"), ("direction", "deep")):
        groups = [[(r[arm] - r[base], r["utf8_bytes"]) for r in rows if r["domain"] == domain]
                  for domain in DOMAINS]
        effects[arm + "_minus_" + base] = stratified_delta(groups)
    geometry = {key: math.fsum(r[key] for r in rows) / scores["standard"]["targets"]
                for key in ("step_cosine", "step2_rms", "step3_rms", "rms_ratio")}
    return {"scores": scores, "effects": effects, "geometry": geometry}


def run(generation, receipt, allowance):
    began = time.monotonic()
    home = artifact_home()
    dataset = home / "data/broad-v1"
    guard = ResourceGuard(home)
    panel, documents = freeze_panel(dataset, home / f"private/language-depth/{PROTOCOL}.json")
    checkpoint = file_digest(generation / "complete.json")
    if panel["fingerprint"] != PANEL:
        raise ValueError("unexpected language panel")
    baseline = controls(receipt, checkpoint)
    model, _, state = load_checkpoint(generation, dataset / "tokenizer.json")
    mx.set_cache_limit(2 * GIB)
    mx.reset_peak_memory()
    payload = (dataset / "validation.uint16").read_bytes()
    rows = []
    maximum = 0.
    for identity in panel["full"]:
        doc = documents[identity]
        totals = Counter()
        for start in range(0, doc.length - 1, 1024):
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() - began >= allowance - 10:
                raise RuntimeError(reason or "probe resource or time limit")
            length = min(1024, doc.length - 1 - start)
            ids = struct.unpack_from(f"<{length + 1}H", payload, 2 * (doc.start + start))
            totals.update(window(model, ids))
        for depth, arm in ((2, "standard"), (3, "deep")):
            row = baseline[identity, depth]
            if (row["targets"], row["utf8_bytes"], row["domain"]) != (doc.length - 1, doc.utf8_bytes, doc.domain):
                raise ValueError("endpoint counts differ")
            delta = abs(totals[arm] - row["loss_nats"]) / row["targets"]
            if not math.isfinite(delta) or delta > STANDARD_TOLERANCE:
                raise ValueError("endpoint loss mismatch")
            maximum = max(maximum, delta)
        rows.append(dict(document_id=identity, domain=doc.domain, targets=doc.length - 1,
                         utf8_bytes=doc.utf8_bytes, **totals))
    result = dict(protocol="third-pass-factorial-v1", checkpoint_sha256=checkpoint, panel=PANEL,
                  update=state["update"], control_sha256=file_digest(receipt), mlx=mx.__version__,
                  probe_sha256=file_digest(Path(__file__)), max_endpoint_delta=maximum,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  **summarize(rows), elapsed_seconds=time.monotonic() - began, peak_bytes=mx.get_peak_memory())
    output = home / "private" / f"factorial-{state['update']}-{uuid.uuid4().hex}.json"
    with output.open("x") as f:
        json.dump(dict(result, documents=rows), f, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", type=Path)
    parser.add_argument("verified_full_receipt", type=Path)
    args = parser.parse_args()
    with compute_session("recurrent-diagnostics") as remaining:
        run(args.generation, args.verified_full_receipt, min(remaining, 300))
