"""Immutable private inference bundles. Copy checked model bytes and the exact executable."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from cahokia.compute.program import DIGEST
from .campaign import ROOT, home, file_hash, sync, read
from .checkpoint import safe_dir, publish
from .corpus import directory
from .serve import FORMAT, verify
from .spec import Config, MODEL


def pin(owner, store, state, name):
    """Preserve the two phase endpoints with verified same-device hard links."""
    from .checkpoint import FILES, checked

    if name not in ("pretrained", "supervised") or store.refs()[0] != state["identity"]:
        raise ValueError("invalid endpoint pin")
    root = safe_dir(store.root / "pins")
    path = root / name
    if not path.exists():
        stage = safe_dir(root / (".stage-" + uuid4().hex))
        for f in (*FILES, "state.json"):
            src = store.generation(state["identity"]) / f
            if src.resolve() != src:
                raise ValueError("unsafe pin source")
            os.link(src, stage / f)
        sync(stage)
        os.rename(stage, path)
        sync(root)
    if checked(path / "state.json") != state or any(
        file_hash(path / f, owner.tick) != state["files"][f] for f in FILES
    ):
        raise ValueError("endpoint pin verification")


def assemble(owner, store, state, name, policy):
    if name not in ("pretrained", "supervised", "engineering"):
        raise ValueError("unknown export purpose")
    root = safe_dir(store.root / "exports")
    path = root / name
    if path.exists():
        meta = verify(path)
        if meta["generation"] != state["identity"] or meta["policy"] != policy:
            raise ValueError("existing export differs")
        return meta
    owner.tick(growth=4 * MODEL.summary()["parameters"] + (32 << 20))
    stage = safe_dir(root / (".assembly-" + uuid4().hex))
    files = {}

    def copy(source, rel):
        target = stage / rel
        if (
            source.resolve() != source
            or target.resolve() != target
            or not target.is_relative_to(stage)
        ):
            raise ValueError("unsafe component")
        safe_dir(target.parent)
        shutil.copyfile(source, target)
        sync(target)
        h = file_hash(target, owner.tick)
        if h != file_hash(source, owner.tick):
            raise ValueError("copy verification failed")
        files[str(rel)] = h

    copy(store.generation(state["identity"]) / "model.safetensors", "model.safetensors")
    if files["model.safetensors"] != state["files"]["model.safetensors"]:
        raise ValueError("changed model bytes")
    copy(directory() / "tokenizer.json", "tokenizer.json")
    # Bundle versioned package resources only. No private source metadata or checkouts.
    tracked = (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "ls-files",
                "-z",
                "src/cahokia",
                "pyproject.toml",
                "uv.lock",
                "LICENSE",
            ]
        )
        .decode()
        .split("\0")
    )
    for name_in_git in tracked:
        if not name_in_git:
            continue
        rel = Path(name_in_git)
        if rel.suffix in {".py", ".wat", ".wasm", ".toml", ".lock"} or rel.name == "LICENSE":
            copy(ROOT / rel, rel)
    for folder, _, _ in os.walk(stage, topdown=False):
        sync(Path(folder))
    body = dict(
        format=FORMAT,
        purpose=name,
        lineage=state["lineage"],
        generation=state["identity"],
        update=state["update"],
        revision=owner.rev,
        wasm=DIGEST,
        config=asdict(Config()),
        policy=policy,
        files=files,
    )
    result = publish(stage / "export.json", body)
    if result != verify(stage):
        raise ValueError("staged export mismatch")
    os.rename(stage, path)
    sync(root)
    if verify(path) != result:
        raise ValueError("export publication")
    return result


def clean_process(owner, path, *, max_new=24, prompts=None):
    """Sequential child under this owner's locks. Validate traces on a reserved request."""
    if prompts is None:
        examples = read(home() / "practical.json")["examples"]
        indices = [
            next(i for i, r in enumerate(examples) if r["task"] == task)
            for task in ("retrieval", "sales", "roles")
        ]
        prompts = [examples[i]["text"] for i in indices]
    else:
        indices = list(range(len(prompts)))
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ}
    env.update(PYTHONPATH=str(path / "src"), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    check = subprocess.run(
        [sys.executable, "-m", "cahokia.iv", "--interactive", "--trace", "--max-new", str(max_new)],
        cwd=path,
        env=env,
        check=True,
        timeout=min(120, owner.left - 30),
        input="\n".join(prompts) + "\n/quit\n",
        text=True,
        capture_output=True,
    )
    traces = [json.loads(row) for row in check.stderr.splitlines()]
    if len(traces) != len(indices) or any(
        r["source"] != "auto" or not r["tokens"] or r["called"] != bool(r["program"])
        for r in traces
    ):
        raise ValueError("private exported inference mismatch")
    owner.tick()
    return dict(requests=indices, traces=traces)
