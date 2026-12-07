"""Deterministic length-bucketed instruction batches for the shared trainer."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass

import mlx.core as mx
import pyarrow as pa

from cahokia.config import VOCAB
from cahokia.data.chat import CHAT_TEMPLATE_SHA256
from cahokia.data.fineweb import sha256_file

BUCKETS = (256, 512, 1024, 2048, 4096, 8192)


@dataclass(frozen=True)
class Encoded:
    family: str
    ids: list[int]
    assistant: list[bool]

    @property
    def bucket(self):
        return next(size for size in BUCKETS if len(self.ids) - 1 <= size)


def open_instructions(path, tokenizer_path):
    manifest = json.loads((path / "manifest.json").read_text())
    format_version = manifest["format"]
    limit = 4096 if format_version == 1 else 8192
    if (format_version not in (1, 2, 3) or (format_version >= 2 and manifest.get("max_context") != limit)
            or manifest["chat_template_sha256"] != CHAT_TEMPLATE_SHA256
            or manifest["tokenizer_sha256"] != sha256_file(tokenizer_path)):
        raise ValueError("instruction provenance differs")
    file = path / "train.arrow"
    if manifest["sha256"] != sha256_file(file):
        raise ValueError("instruction shard checksum mismatch")
    counts, tokens, targets = Counter(), Counter(), Counter()
    examples = []
    with pa.memory_map(str(file), "r") as source:
        reader = pa.ipc.open_file(source)
        for index in range(reader.num_record_batches):
            for row in reader.get_batch(index).to_pylist():
                example = Encoded(row["family"], row["ids"], row["assistant"])
                if (not 2 <= len(example.ids) <= limit + 1 or len(example.ids) != len(example.assistant)
                        or min(example.ids) < 0 or max(example.ids) >= VOCAB
                        or example.assistant[0] or not example.assistant[-1] or example.ids[-1] != 5):
                    raise ValueError("malformed encoded instruction")
                counts[example.family] += 1
                tokens[example.family] += len(example.ids)
                targets[example.family] += sum(example.assistant)
                examples.append(example)
    if counts != manifest["examples"] or tokens != manifest["stored_ids"] or targets != manifest["assistant_targets"]:
        raise ValueError("instruction metrics disagree with the manifest")
    if not examples:
        raise ValueError("instruction shard is empty")
    return examples, manifest


def epoch_batches(examples, accumulation, *, seed, epoch):
    buckets = {size: [] for size in BUCKETS}
    for example in examples:
        buckets[example.bucket].append(example)
    updates = []
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{epoch}".encode()).digest()[:8], "little"))
    for size, group in buckets.items():
        rng.shuffle(group)
        updates.extend((size, group[index:index + accumulation]) for index in range(0, len(group), accumulation))
    rng.shuffle(updates)
    return updates


def microbatch(example, size):
    x = example.ids[:-1]
    y = example.ids[1:]
    mask = example.assistant[1:]
    pad = size - len(x)
    if pad < 0:
        raise ValueError("transcript exceeds instruction bucket")
    return (mx.array([x + [0] * pad], dtype=mx.int32),
            mx.array([y + [0] * pad], dtype=mx.int32),
            mx.array([mask + [False] * pad], dtype=mx.bool_), sum(mask))


def supervised_fit(
    dataset, tokenizer_path, base, output, checkpoint_root, *, epochs, accumulation, time_budget,
    resume, control, guard, checkpoint_interval, admit_checkpoint, phase="common-sft", session=None,
):
    import os
    import subprocess
    import time
    from dataclasses import asdict
    from datetime import UTC, datetime

    from cahokia.config import ModelConfig
    from cahokia.model import Cahokia
    from cahokia.optim import optimizer_for
    from cahokia.training import build_update, scheduled_depth
    from cahokia.training.checkpoint import cumulative_targets, restore_checkpoint, save_checkpoint, verify_generation

    if not mx.metal.is_available():
        raise RuntimeError("supervised training requires Metal")
    mx.set_default_device(mx.gpu)
    _, reason = guard.sample()
    if reason:
        raise RuntimeError(f"resource admission: {reason}")
    mx.set_cache_limit(2 * 1024**3)
    examples, manifest = open_instructions(dataset, tokenizer_path)
    base_state = verify_generation(base)
    if base_state["tokenizer_sha256"] != manifest["tokenizer_sha256"]:
        raise ValueError("instruction vocabulary differs from the base checkpoint")
    if phase == "common-sft" and base_state["phase"] not in {"broad-pretraining", "context-continuation"}:
        raise ValueError("common instruction tuning requires a base checkpoint")
    if phase == "supervised-control" and (
        base_state["phase"] != "common-sft" or manifest.get("base_generation_sha256") != sha256_file(base / "complete.json")
    ):
        raise ValueError("the supervised control must start from the common checkpoint named in the probe")
    model = Cahokia(ModelConfig(**base_state["model"]))
    optimizer = optimizer_for(model, "adamw")
    rates = (0.0001,) * len(optimizer.optimizers)
    epoch_seed = 217
    warmup = 20
    standard = 20
    updates_per_epoch = len(epoch_batches(examples, accumulation, seed=epoch_seed, epoch=0))
    total_updates = updates_per_epoch * epochs
    identity = {
        "phase": phase, "model": asdict(model.config), "mlx": mx.__version__,
        "tokenizer_sha256": manifest["tokenizer_sha256"], "chat_template_sha256": CHAT_TEMPLATE_SHA256,
        "instruction_dataset_sha256": sha256_file(dataset / "manifest.json"),
        "base_generation_sha256": sha256_file(base / "complete.json"), "base_update": base_state["update"],
        "base_targets_seen": base_state["targets_seen"], "recipe": "adamw", "accumulation": accumulation,
        "epochs": epochs, "epoch_seed": epoch_seed, "base_rates": list(rates),
        "warmup_updates": warmup, "standard_updates": standard,
    }
    lineage = {"base_cumulative_targets_seen": cumulative_targets(base_state)}
    completed = targets = 0
    if resume:
        _, state = restore_checkpoint(checkpoint_root, model, optimizer, identity)
        completed, targets = state["update"], state["targets_seen"]
    else:
        model.load_weights(str(base / "model.safetensors"))
    if not 0 <= completed <= total_updates:
        raise ValueError("invalid supervised update cursor")
    mx.eval(model.state, optimizer.state)
    mx.reset_peak_memory()
    report = output / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}-adamw.jsonl"
    started = last_checkpoint_at = time.monotonic()
    first = last_saved = completed
    outcome = "completed"
    updates = {}
    with report.open("x", buffering=1) as log:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        source_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
        print(json.dumps({**identity, **lineage, **(session or {}), "start_update": first, "end_update": total_updates,
                          "source_commit": source_commit, "source_dirty": source_dirty}), file=log)

        def checkpoint():
            nonlocal last_checkpoint_at, last_saved
            if completed == last_saved:
                return
            admit_checkpoint()
            began = time.monotonic()
            generation = save_checkpoint(checkpoint_root, model, optimizer, {
                **identity, **lineage, **(session or {}), "update": completed, "targets_seen": targets, "source_commit": source_commit,
                "source_dirty": source_dirty, "ledger_path": "campaign.sqlite3",
            })
            event = {"checkpoint": str(generation), "seconds": time.monotonic() - began,
                     "bytes": sum(file.stat().st_size for file in generation.iterdir())}
            print(json.dumps(event), file=log)
            last_saved = completed
            last_checkpoint_at = time.monotonic()

        for epoch in range(first // updates_per_epoch, epochs):
            entries = epoch_batches(examples, accumulation, seed=epoch_seed, epoch=epoch)
            if len(entries) != updates_per_epoch:
                raise ValueError("instruction update count changed between epochs")
            for slot in range(max(0, first - epoch * updates_per_epoch), updates_per_epoch):
                action = control(None)
                if action or time.monotonic() - started >= time_budget:
                    outcome = "stopped" if action == "stop" else "paused"
                    break
                depth = scheduled_depth(completed, True, standard)
                if depth not in updates:
                    updates[depth] = build_update(model, optimizer, depth, rates, supervised=True)
                context, group = entries[slot]
                load_started = time.monotonic()
                batches = [microbatch(example, context) for example in group]
                data_seconds = time.monotonic() - load_started
                useful = sum(batch[3] for batch in batches)
                fraction = min(1.0, (completed + 1) / warmup)
                loss, norm, seconds, profile = updates[depth](batches, fraction)
                completed += 1
                targets += useful
                event = {
                    "update": completed, "cursor": completed - 1, "useful_targets": useful,
                    "context": context, "depth": depth, "loss": loss, "gradient_norm": norm,
                    "update_seconds": seconds, "data_seconds": data_seconds, **profile, "lr_fraction": fraction,
                    "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
                    "cache_bytes": mx.get_cache_memory(), "families": dict(Counter(x.family for x in group)),
                }
                sample, reason = guard.sample(event["active_bytes"])
                if sample is not None:
                    event["system"] = sample
                print(json.dumps(event), file=log)
                print(json.dumps(event), flush=True)
                action = control(event)
                if reason or action:
                    print(json.dumps({"boundary": completed, "reason": reason or action}), file=log)
                    outcome = "stopped" if action == "stop" else "paused"
                    break
                if time.monotonic() - last_checkpoint_at >= checkpoint_interval:
                    checkpoint()
            if outcome != "completed":
                break
        checkpoint()
    return report, outcome
