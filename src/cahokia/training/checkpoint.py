"""Durable, checksummed full optimizer-boundary recovery generations."""

import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from cahokia.data.fineweb import sha256_file

FORMAT = 1
GENERATION = re.compile(r"u[0-9]{12}-[0-9a-f]{32}")
FILES = ("model.safetensors", "optimizer.safetensors", "state.json")


def fsync_path(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    fsync_path(path)


def cumulative_targets(state):
    local = state.get("targets_seen")
    if local is None:
        return None
    if state["phase"] in ("broad-pretraining", "ii-broad", "ii-context"):
        return local
    base = state.get("base_cumulative_targets_seen")
    if base is None and state["phase"] == "context-continuation":
        base = state.get("base_targets_seen")
    return base + local if base is not None else None


def verify_generation(path):
    marker = json.loads((path / "complete.json").read_text())
    if marker["format"] != FORMAT or set(marker["files"]) != set(FILES):
        raise ValueError(f"invalid checkpoint manifest: {path.name}")
    for name in FILES:
        member = path / name
        if member.is_symlink() or sha256_file(member) != marker["files"][name]:
            raise ValueError(f"invalid checkpoint checksum for {path.name}/{name}")
    return json.loads((path / "state.json").read_text())


def save_checkpoint(root, model, optimizer, metadata, *, retain=2):
    if retain < 2 or not 0 <= metadata["update"] < 10**12:
        raise ValueError("invalid checkpoint update or retention")
    root.mkdir(parents=True, exist_ok=True)
    name = f"u{metadata['update']:012d}-{uuid.uuid4().hex}"
    generation = root / name
    with tempfile.TemporaryDirectory(dir=root, prefix=".writing-") as directory:
        temporary = Path(directory)
        model_tensors = dict(tree_flatten(model.trainable_parameters()))
        if set(model.parameter_inventory()) != set(model_tensors):
            raise ValueError("checkpoint model names differ from inventory")
        mx.save_safetensors(str(temporary / FILES[0]), model_tensors)
        mx.save_safetensors(str(temporary / FILES[1]), dict(tree_flatten(optimizer.state)))
        for member in FILES[:2]:
            fsync_path(temporary / member)
        write_json(temporary / FILES[2], metadata)
        write_json(temporary / "complete.json", {
            "format": FORMAT,
            "files": {member: sha256_file(temporary / member) for member in FILES},
        })
        verify_generation(temporary)
        fsync_path(temporary)
        temporary.rename(generation)
        fsync_path(root)

    pointer = root / f".latest-{uuid.uuid4().hex}"
    try:
        pointer.write_text(name + "\n")
        fsync_path(pointer)
        pointer.replace(root / "latest")
        fsync_path(root)
    finally:
        pointer.unlink(missing_ok=True)
    prune(root, retain, published=generation)
    return generation


def generations(root):
    return sorted(
        (p for p in root.iterdir() if GENERATION.fullmatch(p.name) and p.is_dir() and not p.is_symlink()),
        key=lambda p: (p.name[:13], p.stat().st_mtime_ns, p.name),
        reverse=True,
    )


def prune(root, retain, *, published):
    verified = 0
    for path in generations(root):
        try:
            metadata = verify_generation(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if metadata.get("pin"):
            continue
        verified += 1
        if verified > retain and path != published:
            shutil.rmtree(path)
    fsync_path(root)


def restore_checkpoint(root, model, optimizer, expected, *, validate=None):
    failures = []
    for path in generations(root):
        append = None
        verified = False
        try:
            metadata = verify_generation(path)
            verified = True
            differences = {k for k, v in expected.items() if k not in metadata or metadata[k] != v}
            if differences:
                if (differences != {"dataset_prefix_sha256"} or expected.get("phase") != "ii-broad"
                        or validate is None):
                    raise ValueError("checkpoint configuration or provenance differs")
                from cahokia.campaign import artifact_home
                from cahokia.data.stream import read_parts, verify_ii_append
                # Only on extension. Re-authenticate every file and the chain independently.
                parts = read_parts(artifact_home() / "data/broad-v1")
                append = verify_ii_append(metadata, expected, parts)
            if validate is not None:
                validate(metadata)
            weights = mx.load(str(path / FILES[0]))
            state = mx.load(str(path / FILES[1]))
            for actual, template in (
                (weights, model.trainable_parameters()), (state, optimizer.state),
            ):
                shapes = {key: (array.shape, array.dtype) for key, array in tree_flatten(template)}
                if {key: (array.shape, array.dtype) for key, array in actual.items()} != shapes:
                    raise ValueError("checkpoint tensor schema differs")
            model.load_weights(list(weights.items()))
            optimizer.state = tree_unflatten(list(state.items()))
            mx.eval(model.state, optimizer.state)
            if append:
                print(json.dumps({"generation": path.name, "verified_ii_append": append}), flush=True)
            return path, metadata
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            if verified and expected.get("phase") == "ii-broad":
                # A valid newer generation with incompatible provenance must not
                # silently roll back to an older, shorter registration.
                raise ValueError(f"{path.name}: verified II generation incompatible: {exc}") from exc
            failures.append(f"{path.name}: {exc}")
    raise ValueError("no compatible verified generation; " + ", ".join(failures))
