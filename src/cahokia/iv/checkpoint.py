"""Durable generations are authoritative. An uncommitted stage never moves the cursor."""

from dataclasses import asdict
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from cahokia.iii.config import fingerprint

from .campaign import AUTHORITY, home, read, put, sync, file_hash
from .optimize import validate
from .schedule import Cursor
from .spec import MODEL, SEED
from .training import memory

FILES = ("model.safetensors", "optimizer.safetensors")
PATTERN = re.compile("[a-f0-9]{64}")
FORMAT = "assembly-checkpoint-1"


def exact(actual, expected):
    """Re-opened safetensors must preserve the bit pattern, including signed zero."""
    if actual.keys() != expected.keys() or not actual:
        raise ValueError("missing or extra state tensors")
    checks = []
    for name, a in actual.items():
        b = expected[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("tensor type or shape")
        if a.dtype == mx.float32:
            checks.extend(
                [mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)), mx.all(mx.isfinite(a))]
            )
        elif a.dtype == mx.uint64:
            checks.append(mx.array_equal(a, b))
        else:
            raise ValueError("unexpected state dtype")
    if not mx.all(mx.stack(checks)).item():
        raise ValueError("stored tensor integrity")


def checked(path):
    record = read(path)
    if not isinstance(record, dict) or "identity" not in record:
        raise ValueError("incomplete checkpoint record")
    sig = record.pop("identity")
    if sig != fingerprint(record):
        raise ValueError("invalid checkpoint receipt")
    return dict(record, identity=sig)


def publish(path, data):
    put(path, dict(data, identity=fingerprint(data)))
    return checked(path)


def safe_dir(folder):
    if folder.resolve() != folder:
        raise ValueError("redirected checkpoint path")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


class Store:
    def __init__(self, owner, lineage, root=None):
        self.owner = owner
        self.lineage = lineage
        self.root = safe_dir(home() if root is None else Path(root))
        self.rolls = safe_dir(self.root / "rolls")
        self.head = self.root / "head.json"

    def refs(self):
        if not self.head.exists():
            return None, None
        d = checked(self.head)
        if d["lineage"] != self.lineage or d["current"] == d["previous"]:
            raise ValueError("lineage or rollback mismatch")
        return d["current"], d["previous"]

    def generation(self, key):
        if not isinstance(key, str) or not PATTERN.fullmatch(key):
            raise ValueError("unsafe generation")
        path = self.rolls / key
        if path.resolve() != path:
            raise ValueError("unsafe custody")
        return path

    def inspect(self, key, *, deep=True):
        folder = self.generation(key)
        state = checked(folder / "state.json")
        cursor = Cursor(**state["cursor"])
        if (
            state["identity"] != key
            or state["lineage"] != self.lineage
            or state["format"] != FORMAT
            or state["authority"] != fingerprint(AUTHORITY)
            or state["update"] != cursor.update
            or state["clocks"] != cursor.clocks
            or state["seed"] != SEED
            or set(state["files"]) != set(FILES)
        ):
            raise ValueError("invalid IV generation")
        if deep:
            for name, digest in state["files"].items():
                file = folder / name
                if file.resolve() != file or file_hash(file, self.owner.tick) != digest:
                    raise ValueError("bad payload digest")
        return state

    def pair(self):
        current, old = self.refs()
        if not current:
            raise ValueError("no committed state")
        state = self.inspect(current)
        if state["parent"] != old:
            raise ValueError("broken rollback link")
        if old:
            prior = self.inspect(old)
            if prior["update"] > state["update"]:
                raise ValueError("rewound pair")
        return state

    def restore(self, model, opt):
        state = self.recover()
        folder = self.generation(state["identity"])
        weights, optimizer = [mx.load(str(folder / name)) for name in FILES]
        mx.eval(weights, optimizer)
        model.update(tree_unflatten(weights))
        model.parameter_inventory()
        opt.restore(optimizer, state["clocks"])
        exact(weights, dict(tree_flatten(model.trainable_parameters())))
        exact(optimizer, dict(tree_flatten(opt.state)))
        self.owner.tick(memory())
        return state

    def save(self, model, opt, journal, cursor, run, next_identity, reason, *, hook=None):
        start = time.monotonic()
        current, old = self.refs()
        if current:
            before = self.inspect(current, deep=False)
            if before["parent"] != old or before["update"] > cursor.update:
                raise ValueError("invalid transition")
        if cursor.update != journal.position:
            raise ValueError("missing applied work")
        validate(opt, cursor.clocks)
        model.parameter_inventory()
        self.owner.tick(memory(), growth=MODEL.summary()["state_bytes"] + (4 << 20), margin=10)
        stage = safe_dir(self.rolls / (".incoming-" + uuid4().hex))
        payloads = [dict(tree_flatten(model.trainable_parameters())), dict(tree_flatten(opt.state))]
        digests = {}
        for name, payload in zip(FILES, payloads, strict=True):
            dst = stage / name
            mx.eval(payload)
            mx.save_safetensors(str(dst), payload)
            sync(dst)
            if hook:
                hook(name)
            digests[name] = file_hash(dst)
            actual = mx.load(str(dst))
            exact(actual, payload)
            del actual
            self.owner.tick(memory(), margin=5)
        data = dict(
            format=FORMAT,
            authority=fingerprint(AUTHORITY),
            lineage=self.lineage,
            job=self.owner.id,
            revision=self.owner.rev,
            parent=current,
            cursor=asdict(cursor),
            update=cursor.update,
            clocks=cursor.clocks,
            seed=SEED,
            randomness="keyed-by-phase-and-logical-index",
            linked_offset=0,
            run=run,
            journal=list(journal.last),
            files=digests,
            next=next_identity,
        )
        state = publish(stage / "state.json", data)
        sync(stage)
        key = state["identity"]
        dst = self.generation(key)
        if dst.exists():
            raise ValueError("duplicate generation identity")
        os.rename(stage, dst)
        sync(self.rolls)
        if hook:
            hook("before-head")
        if self.refs() != (current, old) or self.inspect(key, deep=False) != state:
            raise ValueError("racing publication")
        publish(self.head, dict(lineage=self.lineage, current=key, previous=current))
        if hook:
            hook("after-head")
        if self.refs() != (key, current):
            raise ValueError("commit mismatch")
        if old:
            self.discard(old)
        journal.save(key, time.monotonic() - start, reason)
        return state

    def discard(self, key):
        if key in self.refs():
            raise ValueError("retained generation")
        d = self.generation(key)
        self.inspect(key, deep=False)
        if {p.name for p in d.iterdir()} != {*FILES, "state.json"}:
            raise ValueError("unexpected checkpoint files")
        for name in (*FILES, "state.json"):
            if (d / name).is_symlink():
                raise ValueError("redirected checkpoint file")
        for name in (*FILES, "state.json"):
            (d / name).unlink()
        d.rmdir()
        sync(self.rolls)

    def quarantine(self):
        """Isolate uncommitted stages and stale generations without deleting evidence."""
        live = self.refs()
        for path in self.rolls.iterdir():
            if path.name in live:
                continue
            if path.resolve() != path or not path.is_dir():
                raise ValueError("unsafe unreferenced generation")
            if not (
                PATTERN.fullmatch(path.name) or re.fullmatch(r"\.incoming-[a-f0-9]{32}", path.name)
            ):
                raise ValueError("unknown generation")
            destination = safe_dir(self.root / "quarantine")
            os.rename(path, destination / (str(self.owner.id) + "-" + path.name))
            sync(destination)
            sync(self.rolls)

    def recover(self):
        """Check a damaged current generation against its stored parent before rollback."""
        key, old = self.refs()
        try:
            current = self.inspect(key)
        except (ValueError, FileNotFoundError) as exc:
            if not old:
                raise
            prior = self.inspect(old)
            self.owner.tick(memory(), growth=MODEL.summary()["state_bytes"] + (4 << 20))
            # A damaged roll remains available for diagnosis. Re-establish two verified
            # copies before any new work, using the exact prior payload as the committed state.
            issue = dict(job=self.owner.id, failed=key, rollback=old, error=type(exc).__name__)
            put(self.root / "rollback" / f"{self.owner.id}.json", issue)
            mirror = self.rolls / (".incoming-" + uuid4().hex)
            safe_dir(mirror)
            for name in FILES:
                src = self.generation(old) / name
                target = mirror / name
                shutil.copyfile(src, target)
                sync(target)
                if file_hash(target) != prior["files"][name]:
                    raise ValueError("rollback copy")
            data = {k: v for k, v in prior.items() if k != "identity"}
            data.update(parent=old, job=self.owner.id, rollback=key)
            replacement = publish(mirror / "state.json", data)
            sync(mirror)
            os.rename(mirror, self.generation(replacement["identity"]))
            sync(self.rolls)
            publish(
                self.head, dict(lineage=self.lineage, current=replacement["identity"], previous=old)
            )
            current = self.pair()
        else:
            if current["parent"] != old:
                raise ValueError("broken committed link")
            if old and self.inspect(old)["update"] > current["update"]:
                raise ValueError("rewound pair")
        self.quarantine()
        return current
