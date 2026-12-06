"""A separate development set for relevant and irrelevant record edits."""

import json
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from cahokia.config import DEPTHS
from cahokia.data.chat import CHAT_TEMPLATE_SHA256, user_prompt_ids
from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.panel import FORMAT
from cahokia.eval.records import Answer, parse_answer, score

PROTOCOL = "record-edit-development-v1"
SEED = 813992
CONTEXT = 1024
ANSWER_BUDGET = 128
VARIANTS = ("original", "relevant_edit", "irrelevant_edit")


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


def freeze(destination, tokenizer_path):
    tokenizer = load_tokenizer(tokenizer_path)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".record-edit-") as scratch:
        stage = Path(scratch) / "deck"
        stage.mkdir(mode=0o700)
        items = list(cases(tokenizer))
        with (stage / "cases.jsonl").open("x", encoding="utf-8") as output:
            for item in items:
                print(json.dumps(item, sort_keys=True), file=output)
        manifest = {"protocol": PROTOCOL, "seed": SEED, "context": CONTEXT, "max_new_tokens": ANSWER_BUDGET,
                    "pairs": len(items) // len(VARIANTS), "rows": len(items),
                    "tokenizer_sha256": sha256_file(tokenizer_path), "chat_template_sha256": CHAT_TEMPLATE_SHA256,
                    "cases_sha256": sha256_file(stage / "cases.jsonl")}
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


def evaluate(destination, tokenizer_path, generation, output):
    from cahokia.model.inference import generate, load_checkpoint

    manifest = json.loads((destination / "manifest.json").read_text())
    stream = destination / "cases.jsonl"
    if (manifest["protocol"] != PROTOCOL or manifest["cases_sha256"] != sha256_file(stream)
            or manifest["tokenizer_sha256"] != sha256_file(tokenizer_path)
            or manifest["chat_template_sha256"] != CHAT_TEMPLATE_SHA256):
        raise ValueError("development challenge provenance differs")
    with stream.open() as source:
        items = [json.loads(line) for line in source]
    by_pair = defaultdict(dict)
    for item in items:
        group = by_pair[item["pair"]]
        if item["variant"] not in VARIANTS or item["variant"] in group:
            raise ValueError("invalid development challenge variants")
        group[item["variant"]] = item
    if (len(items) != manifest["rows"] or len(by_pair) != manifest["pairs"]
            or any(set(group) != set(VARIANTS) for group in by_pair.values())):
        raise ValueError("incomplete development challenge")
    model, tokenizer, state = load_checkpoint(generation, tokenizer_path)
    metrics = defaultdict(Counter)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x", buffering=1) as receipt:
        print(json.dumps({"record": "header", "protocol": PROTOCOL, "checkpoint_update": state["update"],
                          "checkpoint_sha256": sha256_file(generation / "complete.json"),
                          "manifest_sha256": sha256_file(destination / "manifest.json")}), file=receipt)
        for depth in DEPTHS:
            for pair, group in by_pair.items():
                responses = {}
                for variant in VARIANTS:
                    row = group[variant]
                    generated = generate(model, tokenizer, row["prompt"], depth=depth,
                                         max_new_tokens=ANSWER_BUDGET, context_limit=CONTEXT)
                    gold = parse_answer(json.dumps(row["gold"]))
                    result = score(generated["response"], gold)
                    decision = parse_answer(generated["response"]).decision if result["format"] else None
                    responses[variant] = {"scores": result, "decision": decision}
                    print(json.dumps({"record": "answer", "pair": pair, "variant": variant, "depth": depth,
                                      "scores": result, **generated}), file=receipt)
                for variant in VARIANTS[1:]:
                    original = group["original"]
                    changed = variant == "relevant_edit"
                    key = f"{original['domain']}/depth{depth}/{variant}"
                    metrics[key].update(paired_scores(responses["original"], responses[variant], expect_change=changed))
        print(json.dumps({"record": "summary", "metrics": metrics}, sort_keys=True), file=receipt)
    return {"receipt": str(output), "protocol": PROTOCOL, "metrics": metrics}
