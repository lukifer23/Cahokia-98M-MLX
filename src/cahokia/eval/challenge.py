"""A separate development set for relevant and irrelevant record edits."""

import json
import random
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from cahokia.config import DEPTHS
from cahokia.data.chat import CHAT_TEMPLATE_SHA256, control_ids, user_prompt_ids
from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import encode_text, load_tokenizer
from cahokia.eval.panel import FORMAT
from cahokia.eval.records import Answer, parse_answer, score

PROTOCOL = "record-edit-development-v1"
SEED = 813992
V2_PROTOCOL = "record-edit-development-v2"
V2_SEED = 819271
CONTEXT = 1024
ANSWER_BUDGET = 128
VARIANTS = ("original", "relevant_edit", "irrelevant_edit")
V2_VARIANTS = (*VARIANTS, "entity_swap")


def cases(tokenizer):
    rng = random.Random(SEED)
    for domain, field, sense in (("auction", "offer", "at most"), ("inventory", "stock", "at least")):
        for index in range(12):
            limit = rng.randrange(120, 820)
            values = (limit - 1, limit + 1)
            if index % 2:
                values = values[::-1]
            key = f"{domain}-{index:02d}"
            entity = f"{domain}-{rng.randrange(100000, 999999)}"
            position = (2, 11, 20)[index % 3]
            records = [(f"edit-{index:02d}-{row:02d}", f"{domain}-{rng.randrange(1000, 9999)}", rng.randrange(30, 950))
                       for row in range(23)]
            evidence = records[position][0]
            records[position] = (evidence, entity, values[0])
            distractor = (position + 7) % len(records)
            prefix = (
                f'Evaluate {entity}. Rule "threshold": accept when {field} is {sense} {limit}; otherwise reject. '
                f'Set computed to the selected {field}.\n{FORMAT}\nRECORDS\n'
            )
            for variant in VARIANTS:
                rows = list(records)
                changed = position if variant == "relevant_edit" else distractor
                if variant != "original":
                    record_id, item, amount = rows[changed]
                    rows[changed] = (record_id, item, values[1] if variant == "relevant_edit" else amount + 1)
                amount = rows[position][2]
                accepted = amount <= limit if sense == "at most" else amount >= limit
                prompt = prefix + "\n".join(f"{record_id} | {item} | {field}={value}" for record_id, item, value in rows)
                if len(user_prompt_ids(tokenizer, prompt)) + ANSWER_BUDGET > CONTEXT:
                    raise ValueError("record edit exceeds its frozen context budget")
                gold = Answer({field: amount}, [evidence], [], amount, "threshold", "accept" if accepted else "reject")
                yield {"pair": key, "domain": domain, "evidence_position": position, "variant": variant,
                       "prompt": prompt, "gold": asdict(gold)}


def cases_v2(tokenizer):
    rng = random.Random(V2_SEED)
    for domain, field, sense in (("auction", "offer", "at most"), ("inventory", "stock", "at least")):
        for index in range(12):
            limit = rng.randrange(150, 850)
            margin = rng.randrange(1, 6)
            delta = margin if index % 2 else -margin
            initial, changed = limit + delta, limit - delta
            selected, alternate, distractor = rng.sample(range(23), 3)
            entities = rng.sample(range(100_000, 1_000_000), 23)
            records = [(f"case-{index:02d}-{row:02d}", f"{domain}-{entity:06d}", limit + rng.randint(-12, 12))
                       for row, entity in enumerate(entities)]
            for position, value in ((selected, initial), (alternate, changed), (distractor, initial)):
                record, entity, _ = records[position]
                records[position] = (record, entity, value)
            for variant in V2_VARIANTS:
                rows = records.copy()
                target = alternate if variant == "entity_swap" else selected
                edited = {"relevant_edit": selected, "irrelevant_edit": distractor}.get(variant)
                if edited is not None:
                    record, entity, _ = rows[edited]
                    rows[edited] = (record, entity, changed)
                evidence, entity, amount = rows[target]
                accepted = amount <= limit if sense == "at most" else amount >= limit
                prefix = (
                    f'Evaluate {entity}. Rule "threshold": accept when {field} is {sense} {limit}; otherwise reject. '
                    f'Set computed to the selected {field}.\n{FORMAT}\nRECORDS\n'
                )
                prompt = prefix + "\n".join(f"{record} | {item} | {field}={value}" for record, item, value in rows)
                gold = asdict(Answer({field: amount}, [evidence], [], amount, "threshold",
                                     "accept" if accepted else "reject"))
                if len(user_prompt_ids(tokenizer, prompt)) + ANSWER_BUDGET > CONTEXT:
                    raise ValueError("record edit exceeds its frozen context budget")
                yield {"pair": f"{domain}-{index:02d}", "domain": domain, "evidence_position": target,
                       "variant": variant, "prompt": prompt, "gold": gold}


def freeze(destination, tokenizer_path, *, protocol=PROTOCOL):
    if protocol not in (PROTOCOL, V2_PROTOCOL):
        raise ValueError("unknown development challenge protocol")
    v2 = protocol == V2_PROTOCOL
    tokenizer = load_tokenizer(tokenizer_path)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".record-edit-") as scratch:
        stage = Path(scratch) / "deck"
        stage.mkdir(mode=0o700)
        items = list(cases_v2(tokenizer) if v2 else cases(tokenizer))
        gold_tokens = [len(encode_text(tokenizer, json.dumps(item["gold"], separators=(",", ":")))) + 1
                       for item in items]
        if max(gold_tokens) > ANSWER_BUDGET:
            raise ValueError("development challenge gold exceeds the generation budget including termination")
        with (stage / "cases.jsonl").open("x", encoding="utf-8") as output:
            for item in items:
                print(json.dumps(item, sort_keys=True), file=output)
        manifest = {"protocol": protocol, "seed": V2_SEED if v2 else SEED,
                    "context": CONTEXT, "max_new_tokens": ANSWER_BUDGET,
                    "pairs": len(items) // len(V2_VARIANTS if v2 else VARIANTS), "rows": len(items),
                    "tokenizer_sha256": sha256_file(tokenizer_path), "chat_template_sha256": CHAT_TEMPLATE_SHA256,
                    "cases_sha256": sha256_file(stage / "cases.jsonl")}
        if v2:
            manifest["max_gold_tokens_with_termination"] = max(gold_tokens)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    return manifest


def paired_scores(original, alternative, *, expect_change):
    scores = [item["scores"] for item in (original, alternative)]
    decisions = original["decision"], alternative["decision"]
    valid = all(decision is not None for decision in decisions)
    return {"pairs": 1, "both_exact": int(all(item["exact"] for item in scores)),
            "both_decisions_correct": int(all(item["decision"] for item in scores)),
            "both_evidence_correct": int(all(item["evidence"] for item in scores)),
            "decision_relation_correct": int(valid and ((decisions[0] != decisions[1]) == expect_change))}


def evaluate(destination, tokenizer_path, generation, output, *, protocol=PROTOCOL, allowance=None):
    import mlx.core as mx

    from cahokia.campaign import artifact_home
    from cahokia.runtime.resources import GIB, ResourceGuard
    from cahokia.model.inference import generate, load_checkpoint, score_document_reference

    guard = ResourceGuard(artifact_home())
    began = time.monotonic()
    manifest = json.loads((destination / "manifest.json").read_text())
    stream = destination / "cases.jsonl"
    if protocol not in (PROTOCOL, V2_PROTOCOL):
        raise ValueError("unknown development challenge protocol")
    variants = V2_VARIANTS if protocol == V2_PROTOCOL else VARIANTS
    if (manifest["protocol"] != protocol or manifest["cases_sha256"] != sha256_file(stream)
            or manifest["tokenizer_sha256"] != sha256_file(tokenizer_path)
            or manifest["chat_template_sha256"] != CHAT_TEMPLATE_SHA256):
        raise ValueError("development challenge provenance differs")
    with stream.open() as source:
        items = [json.loads(line) for line in source]
    by_pair = defaultdict(dict)
    for item in items:
        group = by_pair[item["pair"]]
        if item["variant"] not in variants or item["variant"] in group:
            raise ValueError("invalid development challenge variants")
        group[item["variant"]] = item
    if (len(items) != manifest["rows"] or len(by_pair) != manifest["pairs"]
            or any(set(group) != set(variants) for group in by_pair.values())):
        raise ValueError("incomplete development challenge")
    model, tokenizer, state = load_checkpoint(generation, tokenizer_path)
    expected = cases_v2(tokenizer) if protocol == V2_PROTOCOL else cases(tokenizer)
    if items != list(expected) or manifest["context"] != CONTEXT or manifest["max_new_tokens"] != ANSWER_BUDGET:
        raise ValueError("development challenge differs from the frozen generator or budget")
    metrics = defaultdict(Counter)
    likelihood = defaultdict(Counter)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x", buffering=1) as receipt:
        print(json.dumps({"record": "header", "protocol": protocol, "checkpoint_update": state["update"],
                          "checkpoint_sha256": sha256_file(generation / "complete.json"),
                          "manifest_sha256": sha256_file(destination / "manifest.json"),
                          "candidate_protocol": "canonical-complete-answer-logprob-v1"}), file=receipt)
        for depth in DEPTHS:
            for pair, group in by_pair.items():
                _, reason = guard.sample(mx.get_active_memory())
                if reason or mx.get_peak_memory() > 11 * GIB or (
                    allowance is not None and time.monotonic() - began > allowance - 30
                ):
                    raise RuntimeError(reason or "challenge resource or time limit")
                responses = {}
                candidates = {}
                for label in ("original", "relevant_edit"):
                    answer = json.dumps(asdict(Answer(**group[label]["gold"])), separators=(",", ":"))
                    candidates[label] = [*encode_text(tokenizer, answer), control_ids(tokenizer)["end_turn"]]
                margins = {}
                for variant in variants:
                    row = group[variant]
                    if variant in VARIANTS:
                        prefix = user_prompt_ids(tokenizer, row["prompt"])
                        results = {label: score_document_reference(model, prefix, tokens, depth=depth)
                                   for label, tokens in candidates.items()}
                        # Positive log odds favor the edited answer, including on the original prompt.
                        margin = results["original"]["loss_nats"] - results["relevant_edit"]["loss_nats"]
                        margins[variant] = margin
                        oriented = margin if variant == "relevant_edit" else -margin
                        counts = likelihood[f"{row['domain']}/depth{depth}/{variant}"]
                        counts.update(prompts=1, correct_preference=int(oriented > 0),
                                      ties=int(margin == 0), gold_log_odds_sum=oriented)
                        print(json.dumps({"record": "candidate", "pair": pair, "variant": variant,
                                          "depth": depth, "nll": results, "edited_log_odds": margin}), file=receipt)
                    generated = generate(model, tokenizer, row["prompt"], depth=depth,
                                         max_new_tokens=ANSWER_BUDGET, context_limit=CONTEXT)
                    gold = parse_answer(json.dumps(row["gold"]))
                    result = score(generated["response"], gold)
                    decision = parse_answer(generated["response"]).decision if result["format"] else None
                    responses[variant] = {"scores": result, "decision": decision}
                    print(json.dumps({"record": "answer", "pair": pair, "variant": variant, "depth": depth,
                                      "scores": result, **generated}), file=receipt)
                for variant in variants[1:]:
                    original = group["original"]
                    changed = variant != "irrelevant_edit"
                    key = f"{original['domain']}/depth{depth}/{variant}"
                    metrics[key].update(paired_scores(responses["original"], responses[variant], expect_change=changed))
                    if variant in margins:
                        difference = margins[variant] - margins["original"]
                        correct = margins[variant] > 0 if changed else margins[variant] < 0
                        likelihood[key].update(edited_log_odds_change_sum=difference,
                                               both_preferences_correct=int(margins["original"] < 0 and correct))
        summary = {"metrics": metrics, "candidate_likelihood": likelihood}
        print(json.dumps({"record": "summary", **summary}, sort_keys=True), file=receipt)
    return {"receipt": str(output), "protocol": protocol, **summary}
