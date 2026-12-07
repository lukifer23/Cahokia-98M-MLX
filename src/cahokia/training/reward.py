"""Train-only exact-verifier signal probes before committing a policy update."""

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from cahokia.compute import Arithmetic
from cahokia.data.fineweb import sha256_file
from cahokia.data.instructions import synthetic
from cahokia.data.tokenizer import encode_text
from cahokia.eval.records import parse_answer, score
from cahokia.model.inference import generate, load_checkpoint

PROBE_PROMPTS = 24
GROUP_SIZE = 4
PROBE_TEMPERATURE = 0.7
MIN_MIXED_FRACTION = 0.20
MIN_MIXED_GROUPS = 5
MIN_UPDATES = 20
RL_ACTIVE_SECONDS = 6 * 3600
RESPONSE_BUDGETS = {"full": 96, "short-answer": 16}
INTEGER = re.compile(r"-?(?:0|[1-9][0-9]{0,9})")


@dataclass(frozen=True)
class Task:
    identifier: int
    family: str
    prompt: str
    answer: str


def tasks(count=PROBE_PROMPTS, difficulty="full"):
    if difficulty not in {"full", "short-answer"} or count < 1:
        raise ValueError("invalid training reward task selection")
    runtime = Arithmetic()
    accepted = 0
    # Generate from the separate instruction-training families, never the reserved evaluation files.
    for identifier, (family, messages) in enumerate(synthetic(max(512, count * 10), runtime)):
        prompt, answer = messages[0].text, messages[-1].text
        if difficulty == "short-answer":
            if family not in {"yard_net_transfer", "stock_free_units"}:
                continue
            prompt = prompt.replace(
                "Reply with facts, evidence, missing, computed, rule, decision as one JSON object.",
                "Reply with exactly one decision word: accept, reject, or abstain.",
            )
            answer = parse_answer(answer).decision
            family = "decision_only"
        elif len(prompt) > 1800:
            continue
        yield Task(identifier, family, prompt, answer)
        accepted += 1
        if accepted == count:
            return
    raise ValueError("insufficient independent training reward prompts")


def verify_gold_budget(tokenizer, prompt_set, difficulty):
    maximum = max(len(encode_text(tokenizer, task.answer)) + 1 for task in prompt_set)
    if maximum > RESPONSE_BUDGETS[difficulty]:
        raise ValueError("reward gold response exceeds the rollout budget including termination")
    return maximum


def reward(task, response, terminated=True):
    if not terminated:
        return False, False
    if task.family == "local_arithmetic":
        answer = response.strip()
        if task.answer == "overflow":
            return answer == "overflow", answer == "overflow"
        valid = INTEGER.fullmatch(answer) is not None
        return valid and int(answer) == int(task.answer), valid
    if task.family == "deterministic_text":
        valid = "\n" not in response and 1 <= len(response) <= 96
        return valid and response == task.answer, valid
    if task.family == "decision_only":
        answer = response.strip()
        valid = answer in {"accept", "reject", "abstain"}
        return valid and answer == task.answer, valid
    components = score(response, parse_answer(task.answer))
    return components["exact"], components["format"]


def depth_stats(groups, elapsed):
    rows = [sample for group in groups for sample in group]
    mixed = sum(0 < sum(sample["reward"] for sample in group) < len(group) for group in groups)
    wins = sum(sample["reward"] for sample in rows)
    elapsed = max(elapsed, 1e-6)
    return {
        "samples": len(rows), "groups": len(groups), "exact_success_rate": wins / len(rows),
        "mixed_groups": mixed, "mixed_group_fraction": mixed / len(groups),
        "invalid_output_rate": sum(not sample["valid"] for sample in rows) / len(rows),
        "mean_response_ids": sum(len(sample["sampled_ids"]) for sample in rows) / len(rows),
        "rollout_seconds": sum(sample["latency_seconds"] for sample in rows),
        "grading_seconds": sum(sample["grading_seconds"] for sample in rows),
        "active_seconds": elapsed, "informative_groups_per_minute": mixed * 60 / elapsed,
        "meets_signal": mixed >= MIN_MIXED_GROUPS and mixed >= len(groups) * MIN_MIXED_FRACTION
        and mixed * RL_ACTIVE_SECONDS * 0.5 / elapsed >= MIN_UPDATES,
    }


def probe(base, tokenizer_path, destination):
    model, tokenizer, state = load_checkpoint(base, tokenizer_path)
    if state["phase"] != "common-sft":
        raise ValueError("reward probing requires the selected common instruction checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    settings = {
        "base_sha256": sha256_file(base / "complete.json"), "base_update": state["update"],
        "tokenizer_sha256": state["tokenizer_sha256"], "protocol_sha256": sha256_file(Path(__file__)),
        "prompts": PROBE_PROMPTS, "group_size": GROUP_SIZE, "sampling_temperature": PROBE_TEMPERATURE,
        "minimum_mixed_fraction": MIN_MIXED_FRACTION, "minimum_mixed_groups": MIN_MIXED_GROUPS,
        "minimum_updates": MIN_UPDATES, "active_budget_seconds": RL_ACTIVE_SECONDS,
    }
    summary = {"phase": "reward-probe", "settings": settings, "trials": {}}
    selected = None
    with destination.open("x", buffering=1) as handle:
        print(json.dumps({"settings": settings}), file=handle)
        for difficulty in ("full", "short-answer"):
            prompt_set = list(tasks(difficulty=difficulty))
            verify_gold_budget(tokenizer, prompt_set, difficulty)
            trials = {}
            for depth in (1, 2):
                started = time.monotonic()
                observed = []
                for task in prompt_set:
                    group = []
                    for sample_index in range(GROUP_SIZE):
                        result = generate(
                            model, tokenizer, task.prompt, depth=depth,
                            max_new_tokens=RESPONSE_BUDGETS[difficulty],
                            temperature=PROBE_TEMPERATURE, seed=20_260 + task.identifier * GROUP_SIZE + sample_index,
                        )
                        began = time.monotonic()
                        exact, valid = reward(task, result["response"], result["terminated"])
                        row = {**result, "reward": int(exact), "valid": valid, "task": task.identifier,
                               "family": task.family, "difficulty": difficulty, "sample": sample_index,
                               "grading_seconds": time.monotonic() - began}
                        group.append(row)
                        print(json.dumps(row), file=handle)
                    observed.append(group)
                trials[str(depth)] = depth_stats(observed, time.monotonic() - started)
            summary["trials"][difficulty] = trials
            admissible = [(stats["informative_groups_per_minute"], -int(depth))
                          for depth, stats in trials.items() if stats["meets_signal"]]
            if admissible:
                selected = {"difficulty": difficulty, "depth": -max(admissible)[1]}
                break
        summary["selected"] = selected
        summary["decision"] = "qualified_reward_signal" if selected else "supervised_control_only"
        print(json.dumps({"summary": summary}), file=handle)
    return summary


def read_probe(path, base):
    with path.open() as handle:
        settings = json.loads(handle.readline())["settings"]
        end = None
        for line in handle:
            record = json.loads(line)
            if "summary" in record:
                end = record["summary"]
    if end is None or end["settings"] != settings or settings["base_sha256"] != sha256_file(base / "complete.json"):
        raise ValueError("reward probe is incomplete or refers to a different common checkpoint")
    if settings["protocol_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("reward probe uses a different verifier protocol")
    return end


def build_control(probe_path, base, tokenizer_path, destination, *, count):
    import tempfile
    from collections import Counter

    import pyarrow as pa

    from cahokia.data.chat import CHAT_TEMPLATE_SHA256, Message, instruction_tokens
    from cahokia.data.instructions import SCHEMA
    from cahokia.data.tokenizer import load_tokenizer

    if destination.exists():
        raise FileExistsError(destination)
    if not 24 <= count <= 4096:
        raise ValueError("reward-control corpus size must be 24–4096")
    probe_result = read_probe(probe_path, base)
    tokenizer_digest = sha256_file(tokenizer_path)
    if tokenizer_digest != probe_result["settings"]["tokenizer_sha256"]:
        raise ValueError("control tokenizer differs from probe")
    difficulty = (probe_result["selected"] or {"difficulty": "short-answer"})["difficulty"]
    tokenizer = load_tokenizer(tokenizer_path)
    family_counts, token_counts, target_counts = Counter(), Counter(), Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".reward-control-") as scratch:
        stage = Path(scratch) / "dataset"
        stage.mkdir()
        file = stage / "train.arrow"
        with pa.OSFile(str(file), "wb") as handle, pa.ipc.new_file(handle, SCHEMA) as writer:
            batch = []
            seen = set()
            for task in tasks(count, difficulty):
                if task.prompt in seen:
                    continue
                seen.add(task.prompt)
                row = instruction_tokens(tokenizer, [Message("user", task.prompt), Message("assistant", task.answer)])
                if len(row.tokens) > 4097:
                    raise ValueError("reward-control task exceeds instruction context")
                family_counts[task.family] += 1
                token_counts[task.family] += len(row.tokens)
                target_counts[task.family] += sum(row.train_token)
                batch.append({"family": task.family, "ids": row.tokens, "assistant": row.train_token})
                if len(batch) == 128:
                    writer.write_batch(pa.RecordBatch.from_pylist(batch, schema=SCHEMA))
                    batch.clear()
            if batch:
                writer.write_batch(pa.RecordBatch.from_pylist(batch, schema=SCHEMA))
        manifest = {
            "format": 1, "source": "independently generated training reward tasks",
            "probe_sha256": sha256_file(probe_path), "base_generation_sha256": probe_result["settings"]["base_sha256"],
            "tokenizer_sha256": tokenizer_digest, "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "examples": dict(family_counts), "stored_ids": dict(token_counts), "assistant_targets": dict(target_counts),
            "difficulty": difficulty, "gold_supervision": "fully verified gold response",
            "sha256": sha256_file(file),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    return manifest
