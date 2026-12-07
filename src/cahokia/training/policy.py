"""Depth-matched group-relative policy updates from fresh local rollouts."""

import json
import math
import os
import statistics
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from cahokia.config import ModelConfig, VOCAB
from cahokia.data.chat import control_ids
from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import load_tokenizer
from cahokia.model import Cahokia
from cahokia.model.inference import generate
from cahokia.optim import optimizer_for
from cahokia.training.checkpoint import cumulative_targets, restore_checkpoint, save_checkpoint, verify_generation
from cahokia.training.reward import (
    GROUP_SIZE, MIN_UPDATES, PROBE_TEMPERATURE, RESPONSE_BUDGETS, read_probe, reward, tasks, verify_gold_budget,
)

CLIP = 0.2
KL_COEFFICIENT = 0.02
MAX_REFERENCE_KL = 0.2
RATES = (2e-5, 2e-5, 2e-5)


def advantages(rewards):
    average = statistics.mean(rewards)
    scale = statistics.pstdev(rewards)
    if scale == 0:
        return None
    return [(value - average) / scale for value in rewards]


def policy_terms(current, behavior, reference, advantage):
    ratio = mx.exp(mx.clip(current - behavior, -30.0, 30.0))
    clipped = mx.clip(ratio, 1.0 - CLIP, 1.0 + CLIP)
    gain = mx.minimum(ratio * advantage, clipped * advantage)
    offset = mx.clip(reference - current, -30.0, 30.0)
    kl = mx.exp(offset) - offset - 1
    return -gain + KL_COEFFICIENT * kl, kl, mx.abs(ratio - 1.0) > CLIP


def make_scorer(model, tokenizer, depth, temperature):
    ids = control_ids(tokenizer)
    vocabulary = mx.arange(VOCAB)
    permitted = ((vocabulary >= len(ids)) | (vocabulary == ids["end_turn"])
                 | (vocabulary == ids["end_document"]))

    def selected(tokens, target):
        logits = model(tokens, depth).astype(mx.float32) / temperature
        normalizer = mx.logsumexp(mx.where(permitted, logits, -mx.inf), axis=-1)
        chosen = mx.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
        return chosen - normalizer

    return selected


def prepare_sequence(observation):
    prefix = observation["prompt_ids"]
    emitted = observation["sampled_ids"]
    behavior = observation["behavior_logprobs"]
    if not emitted or len(emitted) != len(behavior) or not all(math.isfinite(x) for x in behavior):
        raise ValueError("invalid sampled policy receipt")
    joined = prefix + emitted
    offset = len(prefix) - 1
    # Only sampled assistant tokens contribute, including a sampled end marker.
    return mx.array([joined[:-1]], dtype=mx.int32), mx.array([joined[1:]], dtype=mx.int32), offset, mx.array(behavior)


def make_update(model, tokenizer, depth, temperature, max_new_tokens):
    score = make_scorer(model, tokenizer, depth, temperature)

    def objective(tokens, targets, offset, behavior, reference, advantage):
        current = score(tokens, targets)[0, offset:]
        per_token, _, _ = policy_terms(current, behavior, reference, advantage)
        return mx.sum(per_token) / (GROUP_SIZE * max_new_tokens)

    return score, nn.value_and_grad(model, objective)


def fit(
    base, probe_path, tokenizer_path, output, checkpoints, *, accepted_updates, prompt_budget,
    time_budget, control, guard, checkpoint_interval, admit_checkpoint, resume, session=None,
):
    if not mx.metal.is_available():
        raise RuntimeError("policy fitting requires Metal")
    if accepted_updates < MIN_UPDATES or prompt_budget < accepted_updates:
        raise ValueError("insufficient planned policy updates")
    decision = read_probe(probe_path, base)
    selected = decision["selected"]
    if selected is None:
        raise ValueError("probe did not qualify an exact reward signal")
    base_state = verify_generation(base)
    if base_state["phase"] != "common-sft" or base_state["tokenizer_sha256"] != sha256_file(tokenizer_path):
        raise ValueError("policy base and vocabulary must match common instruction tuning")
    _, reason = guard.sample()
    if reason:
        raise RuntimeError(f"resource admission: {reason}")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * 1024**3)
    depth, difficulty = selected["depth"], selected["difficulty"]
    max_new_tokens = RESPONSE_BUDGETS[difficulty]
    tokenizer = load_tokenizer(tokenizer_path)
    model = Cahokia(ModelConfig(**base_state["model"]))
    optimizer = optimizer_for(model, "adamw")
    identity = {
        "phase": "verifiable-reward", "model": asdict(model.config), "mlx": mx.__version__,
        "base_generation_sha256": sha256_file(base / "complete.json"), "base_update": base_state["update"],
        "tokenizer_sha256": base_state["tokenizer_sha256"], "probe_sha256": sha256_file(probe_path),
        "rollout_depth": depth, "difficulty": difficulty, "temperature": PROBE_TEMPERATURE,
        "group_size": GROUP_SIZE, "maximum_response_ids": max_new_tokens, "clip": CLIP, "kl_coefficient": KL_COEFFICIENT,
        "planned_updates": accepted_updates, "prompt_budget": prompt_budget, "base_rates": list(RATES),
    }
    lineage = {"base_cumulative_targets_seen": cumulative_targets(base_state)}
    update = cursor = total_targets = 0
    reference_weights = mx.load(str(base / "model.safetensors"))
    if resume:
        _, metadata = restore_checkpoint(checkpoints, model, optimizer, identity)
        update, cursor = metadata["update"], metadata["next_task"]
        total_targets = metadata["targets_seen"]
    else:
        model.load_weights(list(reference_weights.items()))
    for group, rate in zip(optimizer.optimizers, RATES, strict=True):
        group.learning_rate = rate
    score, gradient = make_update(model, tokenizer, depth, PROBE_TEMPERATURE, max_new_tokens)
    prompt_set = list(tasks(prompt_budget, difficulty))
    verify_gold_budget(tokenizer, prompt_set, difficulty)
    if not 0 <= cursor <= len(prompt_set) or not 0 <= update <= accepted_updates:
        raise ValueError("invalid policy resume boundary")
    mx.eval(model.state, optimizer.state)
    mx.reset_peak_memory()
    start = last_save = time.monotonic()
    last_saved = update
    first_update = update
    invalid_streak = 0
    outcome = "completed"
    report = output / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}-adamw.jsonl"
    with report.open("x", buffering=1) as log:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        print(json.dumps({**identity, **lineage, **(session or {}), "start_update": first_update, "start_task": cursor,
                          "source_commit": source_commit}), file=log)

        def checkpoint():
            nonlocal last_save, last_saved
            if update == last_saved:
                return
            admit_checkpoint()
            began = time.monotonic()
            output_path = save_checkpoint(checkpoints, model, optimizer, {
                **identity, **lineage, **(session or {}), "update": update, "next_task": cursor, "targets_seen": total_targets,
                "source_commit": source_commit, "ledger_path": "campaign.sqlite3",
            })
            event = {"checkpoint": str(output_path), "seconds": time.monotonic() - began,
                     "bytes": sum(path.stat().st_size for path in output_path.iterdir())}
            print(json.dumps(event), file=log)
            last_saved = update
            last_save = time.monotonic()

        while cursor < len(prompt_set) and update < accepted_updates:
            action = control(None)
            if action or time.monotonic() - start >= time_budget:
                outcome = "stopped" if action == "stop" else "paused"
                break
            task = prompt_set[cursor]
            began = time.monotonic()
            samples = []
            grading = 0.0
            for sample_index in range(GROUP_SIZE):
                sample = generate(model, tokenizer, task.prompt, depth=depth, max_new_tokens=max_new_tokens,
                                  temperature=PROBE_TEMPERATURE, seed=900_000 + cursor * GROUP_SIZE + sample_index)
                tick = time.monotonic()
                exact, valid = reward(task, sample["response"], sample["terminated"])
                grading += time.monotonic() - tick
                sample.update(reward=int(exact), valid=valid)
                samples.append(sample)
            cursor += 1
            elapsed_rollout = time.monotonic() - began
            adv = advantages([sample["reward"] for sample in samples])
            invalid_streak = invalid_streak + 1 if not any(sample["valid"] for sample in samples) else 0
            print(json.dumps({"task": task.identifier, "rollout_receipt": samples, "mixed": adv is not None,
                              "phase_cursor": cursor, "grading_seconds": grading}), file=log)
            if invalid_streak >= 8:
                outcome = "paused"
                print(json.dumps({"reason": "eight groups without a valid response", "cursor": cursor}), file=log)
                break
            if adv is None:
                continue
            sequences = [prepare_sequence(sample) for sample in samples]
            tick = time.monotonic()
            actor = tree_flatten(model.parameters())
            try:
                model.load_weights(list(reference_weights.items()))
                reference = [score(tokens, labels)[0, offset:] for tokens, labels, offset, _ in sequences]
                mx.eval(reference)
            finally:
                model.load_weights(actor)
            reference_seconds = time.monotonic() - tick
            tick = time.monotonic()
            combined = None
            losses = []
            kl = []
            clipping = []
            mismatch = []
            for (tokens, labels, offset, old), frozen, signal in zip(sequences, reference, adv, strict=True):
                current = score(tokens, labels)[0, offset:]
                _, divergence, outside = policy_terms(current, old, frozen, signal)
                mismatch.append(mx.mean(mx.abs(current - old)).item())
                kl.append(mx.mean(divergence).item())
                clipping.append(mx.mean(outside).item())
                loss, grads = gradient(tokens, labels, offset, old, frozen, signal)
                combined = grads if combined is None else tree_map(mx.add, combined, grads)
                mx.eval(loss, combined)
                losses.append(loss.item())
            if (not all(math.isfinite(x) for x in [*losses, *kl, *mismatch]) or max(mismatch) > 0.12
                    or statistics.mean(kl) > MAX_REFERENCE_KL):
                outcome = "paused"
                print(json.dumps({"reason": "policy replay or reference drift exceeded bounds",
                                  "behavior_logp_delta": mismatch, "reference_kl": kl}), file=log)
                break
            norm = mx.sqrt(mx.sum(mx.stack([mx.sum(leaf.astype(mx.float32) ** 2)
                                          for _, leaf in tree_flatten(combined)]))).item()
            if not math.isfinite(norm) or norm <= 0:
                raise ArithmeticError("invalid policy gradient norm")
            optimizer.update(model, tree_map(lambda leaf: leaf * min(1.0, 1.0 / norm), combined))
            mx.eval(model.state, optimizer.state)
            update += 1
            useful = sum(len(row["sampled_ids"]) for row in samples)
            total_targets += useful
            event = {
                "update": update, "cursor": cursor, "depth": depth, "useful_targets": useful,
                "loss": sum(losses), "gradient_norm": norm, "approx_reference_kl": statistics.mean(kl),
                "sampled_entropy_proxy": statistics.mean([-value for sample in samples for value in sample["behavior_logprobs"]]),
                "clip_fraction": statistics.mean(clipping), "rollout_seconds": elapsed_rollout,
                "grading_seconds": grading, "reference_seconds": reference_seconds,
                "update_seconds": time.monotonic() - tick,
                "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
            }
            system, reason = guard.sample(event["active_bytes"])
            if system is not None:
                event["system"] = system
            print(json.dumps(event), file=log)
            print(json.dumps(event), flush=True)
            action = control(event)
            if action or reason:
                outcome = "stopped" if action == "stop" else "paused"
                break
            if time.monotonic() - last_save >= checkpoint_interval:
                checkpoint()
        if update < accepted_updates and outcome == "completed":
            outcome = "insufficient-reward"
        checkpoint()
    return report, outcome
