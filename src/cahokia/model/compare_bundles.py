"""Sequential BF16 and packed inference comparison on frozen development cases."""

import hashlib
import json
import statistics

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.config import DEPTHS, execution_order
from cahokia.data.chat import user_prompt_ids
from cahokia.eval.panel import ANSWER_RESERVE, audit_panel
from cahokia.eval.records import parse_answer, score
from cahokia.model.bundle import AFFINE_FORMAT, FORMAT, digest, load_bundle, read_manifest
from cahokia.model.diagnostics import inspect_prefix
from cahokia.model.inference import generate


def cache_probe(model, tokenizer, prompt, depth):
    ids = user_prompt_ids(tokenizer, prompt)[:64]
    tokens = mx.array([ids], dtype=mx.int32)
    direct = model(tokens, depth).astype(mx.float32)
    cache = model.new_cache(depth, capacity=len(ids))
    output = []
    split = min(16, len(ids) - 1)
    for start, end in ((0, split), (split, len(ids) - 1), (len(ids) - 1, len(ids))):
        if end > start:
            result = model(tokens[:, start:end], depth, cache=cache, last_only=False)
            mx.eval(result, cache.slots)
            output.append(result.astype(mx.float32))
    cached = mx.concatenate(output, axis=1)
    diff = mx.abs(direct - cached)
    scale = mx.maximum(mx.sqrt(mx.mean(direct ** 2)), 1e-6)
    rms = mx.sqrt(mx.mean(diff ** 2)) / scale
    agreement = mx.mean(mx.argmax(direct, axis=-1) == mx.argmax(cached, axis=-1))
    plan = execution_order(depth)
    by_occurrence = [id(model.blocks[index]) for index in plan]
    mx.eval(rms, agreement)
    return {
        "cache_relative_rms": rms.item(), "cache_argmax_agreement": agreement.item(),
        "cache_occurrences": len(cache.slots), "unique_blocks": len(set(by_occurrence)),
        "core_objects_repeated": sum(item == by_occurrence[5] for item in by_occurrence) == depth
        and sum(item == by_occurrence[6] for item in by_occurrence) == depth,
    }


def collect(bundle, rows, answers, answer_budget):
    model, tokenizer, manifest = load_bundle(bundle)
    gate_digest = hashlib.sha256()
    for name, tensor in tree_flatten(model.parameters()):
        if name.endswith(".gate"):
            gate_digest.update(bytes(tensor.astype(mx.float32).view(mx.uint8).flatten().tolist()))
    sample = rows[0]["prompt"]
    packed = manifest["format"] == AFFINE_FORMAT
    names = [name for name, _ in tree_flatten(model.parameters())]
    expected_embedding = {"embedding.weight", "embedding.scales", "embedding.biases"} if packed else {"embedding"}
    tied_embedding = {name for name in names if name.startswith("embedding")} == expected_embedding
    if not tied_embedding or any("lm_head" in name for name in names):
        raise RuntimeError("bundle did not preserve a single shared embedding representation")
    result = {"observations": {}, "diagnostics": {}, "gates_sha256": gate_digest.hexdigest(),
              "tied_embedding_inventory": sorted(expected_embedding)}
    for depth in DEPTHS:
        diagnostics = cache_probe(model, tokenizer, sample, depth)
        tokens = mx.array([user_prompt_ids(tokenizer, sample)[:64]], dtype=mx.int32)
        diagnostics["gates"] = [row for row in inspect_prefix(model, tokens, depth) if row["block"] in (6, 7)]
        result["diagnostics"][str(depth)] = diagnostics
    for row in rows:
        for depth in DEPTHS:
            observation = generate(model, tokenizer, row["prompt"], depth=depth, max_new_tokens=answer_budget,
                                   context_limit=row["context"] or 1024)
            observation["scores"] = score(observation["response"], answers[row["case"]])
            result["observations"][row["case"], depth] = observation
    return result


def compare(reference, packed, panel, destination, *, context, limit, answer_budget):
    ref, new = read_manifest(reference), read_manifest(packed)
    if (ref["format"] != FORMAT or new["format"] != AFFINE_FORMAT
            or new["reference_bundle_sha256"] != digest(reference / "manifest.json")):
        raise ValueError("bundles must be a BF16 reference and its affine derivative")
    if ref["tokenizer_sha256"] != new["tokenizer_sha256"] or ref["model"] != new["model"]:
        raise ValueError("bundle vocabulary or model config differs")
    if not 1 <= answer_budget <= ANSWER_RESERVE - 3:
        raise ValueError("invalid comparison answer allowance")
    audit_panel(panel, reference / "tokenizer.json")
    with (panel / "development-prompts.jsonl").open() as handle:
        rows = [row for row in map(json.loads, handle) if row["context"] == context][:limit]
    if not rows:
        raise ValueError("no development rows at requested context")
    with (panel / "development-answers.jsonl").open() as handle:
        answers = {row["case"]: parse_answer(json.dumps(row["gold"])) for row in map(json.loads, handle)}

    original = collect(reference, rows, answers, answer_budget)
    mx.clear_cache()
    compact = collect(packed, rows, answers, answer_budget)
    summary = {
        "reference_update": ref["source_update"], "quantization": new["quantization"], "context": context,
        "reference_weight_bytes": (reference / "weights.safetensors").stat().st_size,
        "packed_weight_bytes": (packed / "weights.safetensors").stat().st_size,
        "gate_weights_equal": original["gates_sha256"] == compact["gates_sha256"],
        "reference_tied_embedding": original["tied_embedding_inventory"],
        "packed_tied_embedding": compact["tied_embedding_inventory"],
        "reference_diagnostics": original["diagnostics"], "packed_diagnostics": compact["diagnostics"],
        "by_depth": {},
    }
    for depth in DEPTHS:
        pairs = [(original["observations"][row["case"], depth], compact["observations"][row["case"], depth]) for row in rows]
        summary["by_depth"][str(depth)] = {
            "cases": len(pairs),
            "changed_answers": sum(old["response"] != new["response"] for old, new in pairs),
            "reference_exact": sum(old["scores"]["exact"] for old, _ in pairs),
            "packed_exact": sum(new["scores"]["exact"] for _, new in pairs),
            "reference_median_latency_s": statistics.median(old["latency_seconds"] for old, _ in pairs),
            "packed_median_latency_s": statistics.median(new["latency_seconds"] for _, new in pairs),
            "reference_median_prefill_s": statistics.median(old["prefill_seconds"] for old, _ in pairs),
            "packed_median_prefill_s": statistics.median(new["prefill_seconds"] for _, new in pairs),
            "reference_median_decode_s": statistics.median(old["decode_seconds"] for old, _ in pairs),
            "packed_median_decode_s": statistics.median(new["decode_seconds"] for _, new in pairs),
        }
    for side in (original, compact):
        for check in side["diagnostics"].values():
            if (not check["core_objects_repeated"] or check["unique_blocks"] != 12
                    or check["cache_relative_rms"] > 0.06):
                raise RuntimeError("bundle failed recurrence or cached inference parity")
    if not summary["gate_weights_equal"]:
        raise RuntimeError("affine packing changed BF16 gate weights")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as output:
        print(json.dumps(summary), file=output)
        for key, base in original["observations"].items():
            print(json.dumps({"case": key[0], "depth": key[1], "reference": base,
                              "packed": compact["observations"][key]}), file=output)
    return summary
