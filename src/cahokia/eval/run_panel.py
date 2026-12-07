"""Evaluate one frozen checkpoint on paired depths and context lengths."""

import json
from collections import defaultdict

from cahokia.data.fineweb import sha256_file
from cahokia.eval.panel import ANSWER_GENERATION_BUDGET, SIZES, audit_panel
from cahokia.eval.records import parse_answer, score
from cahokia.data.chat import CHAT_TEMPLATE_SHA256
from cahokia.model.inference import generate, load_checkpoint

DEPTHS = (1, 2, 3)


def evaluate(panel, tokenizer_path, generation, output, *, split, context, cases, max_new_tokens,
             tool=False, tool_condition="tokens"):
    if not 1 <= max_new_tokens <= ANSWER_GENERATION_BUDGET:
        raise ValueError("maximum answer length exceeds the panel reserve")
    if split == "final" and (cases is not None or context is not None):
        raise ValueError("final evaluation requires the entire frozen panel")
    if tool_condition != "tokens" and (not tool or split != "development"):
        raise ValueError("tool interventions require an assisted development evaluation")
    validated = audit_panel(panel, tokenizer_path)
    if context is not None and context not in (0, *SIZES):
        raise ValueError("invalid panel context")
    model, tokenizer, state = load_checkpoint(generation, tokenizer_path)
    arithmetic = None
    tool_module = None
    if tool:
        from cahokia.compute import MODULE_SHA256, Arithmetic

        arithmetic = Arithmetic()
        tool_module = MODULE_SHA256
    with (panel / f"{split}-answers.jsonl").open() as handle:
        answers = {row["case"]: parse_answer(json.dumps(row["gold"])) for row in map(json.loads, handle)}

    expected_prompts = None
    if cases is None:
        counts = validated["counts"][split]
        expected_prompts = sum(counts.values()) if context is None else counts[str(context)]
    profile = defaultdict(lambda: defaultdict(int))
    paired = defaultdict(lambda: defaultdict(int))
    total = 0
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (panel / f"{split}-prompts.jsonl").open() as source, output.open("x", buffering=1) as result:
        print(json.dumps({
            "phase": state["phase"], "checkpoint_update": state["update"],
            "checkpoint_sha256": sha256_file(generation / "complete.json"),
            "panel_sha256": sha256_file(panel / "manifest.json"), "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "split": split, "context_filter": context, "case_limit": cases, "decoding": "greedy",
            "max_new_tokens": max_new_tokens, "tool_module_sha256": tool_module, "expected_prompts": expected_prompts,
            "tool_condition": tool_condition if tool else "off",
        }), file=result)
        selected = set()
        for row in map(json.loads, source):
            if context is not None and row["context"] != context:
                continue
            key = row["case"]
            if cases is not None and key not in selected and len(selected) >= cases:
                continue
            selected.add(key)
            family = f"{row['family']}/{row['context'] or 'short'}"
            correct = []
            for depth in DEPTHS:
                observation = generate(
                    model, tokenizer, row["prompt"], depth=depth, max_new_tokens=max_new_tokens,
                    arithmetic=arithmetic, context_limit=row["context"] or 1024, tool_condition=tool_condition,
                )
                scores = score(observation["response"], answers[key])
                print(json.dumps({"case": key, "family": row["family"], "context": row["context"],
                                  "scores": scores, **observation}), file=result)
                count = profile[f"{family}/depth{depth}"]
                count["n"] += 1
                for component, value in scores.items():
                    count[component] += int(value)
                correct.append(scores["exact"])
            pattern = "".join("1" if value else "0" for value in correct)
            paired[family][pattern] += 1
            total += 1
    if expected_prompts is not None and total != expected_prompts:
        raise ValueError("evaluation did not cover the expected panel")
    return {"evaluated_prompts": total, "by_family_and_depth": profile, "paired_exact_patterns": paired}
