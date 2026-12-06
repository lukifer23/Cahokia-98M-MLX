"""Write a verified, standalone BF16 inference bundle from local recovery state."""

import importlib.metadata
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.config import DEPTHS, PARAMETERS
from cahokia.data.chat import CHAT_TEMPLATE, CHAT_TEMPLATE_SHA256
from cahokia.model.bundle import FORMAT, PAYLOAD, RUNTIME_FILES, digest, read_manifest
from cahokia.model.inference import load_checkpoint
from cahokia.training.checkpoint import fsync_path, write_json


def package_versions():
    return {name: importlib.metadata.version(name) for name in ("mlx", "tokenizers", "wasmtime")}


def observed_training_depths(generation, state, runs):
    if state["phase"] not in {"broad-pretraining", "context-continuation", "common-sft", "qualification"}:
        return []
    # Require exact checkpoint receipts before accepting report-derived exposure.
    ending = set()
    expected = digest(generation / "complete.json")
    for report in sorted(runs.glob("*/20*.jsonl")):
        with report.open() as handle:
            first = next(handle, None)
            if first is None:
                continue
            header = json.loads(first)
            if header.get("phase") != state["phase"] or header.get("tokenizer_sha256") != state["tokenizer_sha256"]:
                continue
            counts = set()
            for line in handle:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if "depth" in row and row["update"] <= state["update"]:
                    counts.add(row["depth"])
                if "checkpoint" in row:
                    marker = Path(row["checkpoint"]) / "complete.json"
                    if marker.is_file() and digest(marker) == expected:
                        ending.update(counts)
                        break
    return sorted(ending.intersection(DEPTHS))


def export_bundle(generation, tokenizer_path, destination, *, runs):
    if destination.exists():
        raise FileExistsError(destination)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", destination.name):
        raise ValueError("invalid export name")
    model, _, state = load_checkpoint(generation, tokenizer_path)
    weights = dict(tree_flatten(model.parameters()))
    if sum(weight.size for weight in weights.values()) != PARAMETERS:
        raise ValueError("incorrect export parameter inventory")
    root = Path(__file__).resolve().parents[2]
    versions = package_versions()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".export-") as scratch:
        stage = Path(scratch) / destination.name
        stage.mkdir()
        mx.save_safetensors(str(stage / "weights.safetensors"), weights)
        shutil.copyfile(tokenizer_path, stage / "tokenizer.json")
        (stage / "chat-template.txt").write_text(CHAT_TEMPLATE)
        (stage / "requirements.txt").write_text("".join(f"{name}=={version}\n" for name, version in versions.items()))
        for name in sorted(RUNTIME_FILES):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        manifest = {
            "format": FORMAT, "dtype": "bfloat16", "trainable_parameters": PARAMETERS,
            "model": state["model"], "depth_options": list(DEPTHS), "default_depth": 2,
            "source_phase": state["phase"], "source_update": state["update"], "source_targets_seen": state["targets_seen"],
            "source_generation_sha256": digest(generation / "complete.json"),
            "training_source_commit": state.get("source_commit"),
            "observed_training_depths": observed_training_depths(generation, state, runs),
            "runtime_source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "runtime_source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
            "tokenizer_sha256": state["tokenizer_sha256"], "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "runtime_versions": versions,
            "files": {name: digest(stage / name) for name in sorted(PAYLOAD)},
        }
        for name in PAYLOAD:
            fsync_path(stage / name)
        write_json(stage / "manifest.json", manifest)
        read_manifest(stage)
        for directory in sorted({(stage / name).parent for name in PAYLOAD}, key=lambda path: -len(path.parts)):
            fsync_path(directory)
        fsync_path(stage)
        stage.rename(destination)
        fsync_path(destination.parent)
    return manifest
