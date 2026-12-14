"""Checksummed, source-bound rolls. Never fall back silently to an older generation."""

import hashlib
import json
import math
import mmap
import re
import struct
from time import monotonic

from .artifacts import read_json, sha, space, sign, write_json
from .config import canonical
from .state import boundary, verify_boundary

GENERATION = re.compile("u[0-9]{12}-[a-f0-9]{32}")
FILES = ("model.safetensors", "optimizer.safetensors", "state.json")
TYPES = {"F32": 4, "U64": 8}


def rotation_growth(config, directory, *, pin_head=False, new_pin=False):
    """Additional durable bytes for two fully rotated rolls and any new milestone.

    space() accounts for all existing files by inode and keeps the independent
    2 GiB temporary reserve. A pinned roll will not free its bytes at rotation.
    """
    if pin_head and new_pin:
        raise ValueError("one milestone at a time")
    current = head(directory)
    if pin_head and current is None:
        raise ValueError("missing milestone source")
    reclaimable = 0
    if current is not None:
        for path in sorted(
            (p for p in directory.iterdir() if GENERATION.fullmatch(p.name)), reverse=True
        )[:2]:
            if path == current and pin_head:
                continue
            if path.is_symlink():
                raise ValueError("redirected rolling generation")
            members = [path / name for name in FILES[:2]]
            if any(f.is_symlink() or not f.is_file() for f in members):
                raise ValueError("missing rolling tensors")
            if all(f.stat().st_nlink == 1 for f in members):
                reclaimable += 1
    unit = config.model.summary()["state_bytes"] + 2**20
    return (2 - reclaimable + int(new_pin)) * unit


def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate tensor key")
        out[key] = value
    return out


def inspect_tensors(file, inventory, *, scalars=()):
    """Validate offsets and types, and hash logical tensor order independently of storage order."""
    if file.is_symlink() or not file.is_file():
        raise ValueError("irregular tensor file")
    digest = hashlib.sha256()
    values = {}
    with file.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 1024**2:
            raise ValueError("invalid tensor header")
        entries = json.loads(f.read(size), object_pairs_hook=unique)
        entries.pop("__metadata__", None)
        if set(entries) != set(inventory):
            raise ValueError("tensor keys differ")
        ranges = []
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            for name, (shape, kind) in sorted(inventory.items()):
                row = entries[name]
                a, b = row["data_offsets"]
                if (
                    type(a) is not int
                    or type(b) is not int
                    or not 0 <= a < b
                    or kind != row["dtype"]
                    or tuple(row["shape"]) != shape
                    or b - a != math.prod(shape) * TYPES[kind]
                    or 8 + size + b > len(raw)
                ):
                    raise ValueError(f"invalid tensor record {name}")
                ranges.append((a, b))
                digest.update(canonical([name, shape, kind]))
                offset = 8 + size + a
                digest.update(memoryview(raw)[offset : 8 + size + b])
                if name in scalars:
                    if shape:
                        raise ValueError("expected scalar")
                    values[name] = struct.unpack_from("<Q" if kind == "U64" else "<f", raw, offset)[
                        0
                    ]
            stop = 0
            for a, b in sorted(ranges):
                if a != stop:
                    raise ValueError("tensor gap or alias")
                stop = b
            if stop + 8 + size != len(raw) or set(scalars) != set(values):
                raise ValueError("unaccounted tensor bytes or scalar")
    return digest.hexdigest(), values


def weights(spec):
    return {k: (s, "F32") for k, s in spec.inventory().items()}


def tensor_digest(tree):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    h = hashlib.sha256()
    for name, v in sorted(tree_flatten(tree)):
        kind = {mx.float32: "F32", mx.uint64: "U64"}[v.dtype]
        h.update(canonical([name, v.shape, kind]))
        h.update(memoryview(mx.contiguous(v)).cast("B"))
    return h.hexdigest()


def digests(model, opt):
    return dict(
        model=tensor_digest(model.trainable_parameters()), optimizer=tensor_digest(opt.state)
    )


def head(directory):
    pointer = directory / "latest"
    if directory.is_symlink() or pointer.is_symlink():
        raise ValueError("redirected recovery storage")
    if not pointer.exists():
        if directory.exists() and any(GENERATION.fullmatch(f.name) for f in directory.iterdir()):
            raise ValueError("missing recovery pointer")
        return None
    name = pointer.read_text().strip()
    if not GENERATION.fullmatch(name) or (directory / name).is_symlink():
        raise ValueError("unsafe recovery pointer")
    if not (directory / name).is_dir() or any(
        p.name != name and p.name[:13] >= name[:13]
        for p in directory.iterdir()
        if GENERATION.fullmatch(p.name)
    ):
        raise ValueError(
            "missing, ambiguous or unpublished generation, explicit inspection required"
        )
    return directory / name


def inspect(path, config, run, *, expected=None):
    if path.is_symlink() or {f.name for f in path.iterdir()} != set(FILES) | {"complete.json"}:
        raise ValueError("invalid generation inventory")
    manifest = read_json(path / "complete.json")
    if manifest != {"format": 1, "files": {name: sha(path / name) for name in FILES}}:
        raise ValueError("unverified III generation")
    state = read_json(path / "state.json")
    progress = verify_boundary(config, run, state)
    if expected is not None and state["identity"] != expected:
        raise ValueError("unexpected recovery parent")
    if GENERATION.fullmatch(path.name) and int(path.name[1:13]) != progress.update:
        raise ValueError("generation name differs from optimizer step")
    model, _ = inspect_tensors(path / FILES[0], weights(config.model))
    schema = config.model.optimizer_inventory()
    optimizer, observed = inspect_tensors(
        path / FILES[1], schema, scalars=[k for k, (s, _) in schema.items() if not s]
    )
    if state["tensors"] != dict(model=model, optimizer=optimizer):
        raise ValueError("tensor digest mismatch")
    for i, rate in enumerate(state["rates"]):
        if (
            observed[f"states.{i}.step"] != progress.update
            or observed[f"states.{i}.learning_rate"] != rate
        ):
            raise ValueError("optimizer step or rate mismatch")
    return state


def restore(path, config, run, model, opt, expected):
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from .training import finite_state, validate_optimizer

    from .provenance import validate_run

    validate_run(config, run)
    state = inspect(path, config, run, expected=expected)
    model.load_weights(str(path / FILES[0]), strict=True)
    opt.state = tree_unflatten(list(mx.load(str(path / FILES[1])).items()))
    # MLX resets each group's initialization flag on state assignment. Resolve
    # the optimizer tree before graph capture, then verify every restored byte.
    opt.init(model.trainable_parameters())
    mx.eval(model.state, opt.state)
    rates = validate_optimizer(config, opt, state["update"])
    if (
        tuple(state["rates"]) != rates
        or digests(model, opt) != state["tensors"]
        or not finite_state(model, opt).item()
    ):
        raise ArithmeticError("model and optimizer restore failed")
    return state


def publish(directory, run, model, opt, progress, **receipt):
    from cahokia.training.checkpoint import save_checkpoint, prune
    from .training import finite_state, validate_optimizer

    started = monotonic()
    config = model.config
    rates = validate_optimizer(config, opt, progress.update)
    if not finite_state(model, opt).item():
        raise ArithmeticError("refuse nonfinite checkpoint")
    space()
    state = boundary(config, run, progress, digests=digests(model, opt), rates=rates, **receipt)
    # A bad probe or damaged active parent must fail before latest can move.
    verify_boundary(config, run, state)
    prior = head(directory)
    if prior is not None:
        parent = inspect(prior, config, run)
        if (
            parent["identity"] != state["parent"]
            or state["update"] <= parent["update"]
            or parent["progress"]["calibration"] != state["progress"]["calibration"]
            or parent["progress"]["initial_loss"] != state["progress"]["initial_loss"]
            or (parent["progress"]["qualified"] and not progress.qualified)
        ):
            raise ValueError("checkpoint publication must advance the authenticated head")
    elif state["parent"] is not None:
        raise ValueError("missing recovery history")
    # Keep both previous rolls until the new logical digests and counters have passed too.
    path = save_checkpoint(directory, model, opt, state, retain=3)
    if path != head(directory):
        raise ValueError("incorrect recovery publication")
    verified = inspect(path, config, run, expected=state["identity"])
    write_json(
        directory.parent / "publications" / (path.name + ".json"),
        sign(
            dict(
                generation=path.name,
                parent=verified["parent"],
                state=verified["identity"],
                chain=verified["chain"],
                ledger=verified["ledger"],
                seconds=monotonic() - started,
            )
        ),
    )
    prune(directory, 2, published=path)
    return path, verified


def pin(run_path, name, config, run, expected):
    from cahokia.training.milestones import pin_checkpoint

    directory = run_path / "checkpoints"
    prior = head(directory)
    state = inspect(prior, config, run, expected=expected)
    destination = run_path / "pins"
    if destination.is_symlink() or not re.fullmatch("[a-z][a-z0-9-]{0,62}", name):
        raise ValueError("invalid milestone")
    if not (destination / name).exists():
        # The roll may rotate, leaving one extra durable generation.
        space(rotation_growth(config, directory, pin_head=True))
        pin_checkpoint(directory, destination, name)
    if inspect(destination / name, config, run, expected=expected) != state:
        raise ValueError("milestone does not preserve current parent")
    return state["identity"]
