"""Read-only CPU verification and small weight-space summaries for retained II generations."""

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from array import array
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.data.events import BATCH, stream_at
from cahokia.runtime import ii22
from cahokia.runtime.report import GENERATION

FILES = ("model.safetensors", "optimizer.safetensors", "state.json")
TYPES = {"F32": ("mlx.core.float32", 4), "U64": ("mlx.core.uint64", 8)}
TRACK = ("message", "clock.weight", "reader.weight", "writer.weight", "blocks.5.gate", "blocks.6.gate",
         "blocks.5.q.weight", "blocks.6.q.weight")


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate(path):
    marker = json.loads((path / "complete.json").read_bytes())
    if marker["format"] != 1 or set(marker["files"]) != set(FILES) or path.is_symlink():
        raise ValueError("invalid generation manifest")
    for name in FILES:
        if (path / name).is_symlink() or checksum(path / name) != marker["files"][name]:
            raise ValueError(f"invalid {name}")
    state = json.loads((path / "state.json").read_bytes())
    if state["phase"] != "ii-broad" or state["run"] != "cahokia-ii" or not state["mastered"]:
        raise ValueError("expected a mastered broad checkpoint")
    root = Path(__file__).resolve().parents[1] / "src/cahokia"
    ii22.check_sources(path, state, root)
    if checksum(root / "compute/program.wat") != state["module_sha256"]:
        raise ValueError("module mismatch")
    base = artifact_home() / "data/broad-v1"
    if checksum(base / "tokenizer.json") != state["tokenizer_sha256"]:
        raise ValueError("tokenizer mismatch")
    for i, digest in enumerate(state["dataset_prefix_sha256"]):
        part = base.with_name(f"broad-v1-{i:06d}") if i else base
        if checksum(part / "manifest.json") != digest:
            raise ValueError("corpus manifest mismatch")
    if state["events"] == ii22.VERSION:
        return state  # ii22.check_sources also authenticated both stream positions.
    n = state["update"] - state["mastery_updates"]
    blocks, tail = divmod(n, 20)
    calls = blocks + sum(stream_at(20*blocks + i)[0] for i in range(tail))
    if (n < 0 or state["next_source_cursor"] != (n-calls)*4096
            or state["next_event_cursor"] != calls*BATCH
            or state["targets_seen"] != state["next_source_cursor"] + state["event_targets_seen"]):
        raise ValueError("inconsistent event or text cursor")
    return state


def inspect(path, reference, *, components=False):
    state = validate(path)
    h = hashlib.sha256()
    tracked, steps, counts = {}, [], []
    for name in FILES[:2]:
        with (path / name).open("rb") as handle:
            size = int.from_bytes(handle.read(8), "little")
            if not 0 < size < 2**20:
                raise ValueError("unexpected tensor header size")
            header = json.loads(handle.read(size))
            header.pop("__metadata__", None)
            counts.append(len(header))
            for key, entry in sorted(header.items()):
                kind, width = TYPES[entry["dtype"]]
                shape = tuple(entry["shape"])
                start, stop = entry["data_offsets"]
                if not 0 <= start < stop or stop-start != math.prod(shape)*width:
                    raise ValueError("invalid tensor offsets")
                h.update(repr((key, shape, kind)).encode())
                handle.seek(8 + size + start)
                for offset in range(start, stop, 2**20):
                    chunk = handle.read(min(stop-offset, 2**20))
                    h.update(chunk)
                    if name == FILES[0] and (key in TRACK or (components and key.startswith(("blocks.5.", "blocks.6.")))):
                        tracked.setdefault(key, array("f")).frombytes(chunk)
                    if name == FILES[1] and key.endswith(".step"):
                        steps.append(int.from_bytes(chunk, "little"))
    if (h.hexdigest() != state["state_digest"] or steps != [state["update"]]*3
            or counts != [114, 150] or not set(TRACK).issubset(tracked)):
        raise ValueError("invalid II leaf counts, digest or optimizer steps")
    if components and any(sum(k.startswith(f"blocks.{i}.") for k in tracked) != 9 for i in (5, 6)):
        raise ValueError("incomplete shared blocks")
    gates = [abs(math.tanh(x)) for x in tracked["message"]]
    quantiles = statistics.quantiles(gates, n=100, method="inclusive")
    receipt = {k: state[k] for k in ("update", "targets_seen", "next_source_cursor", "next_event_cursor",
                                     "event_fields_seen", "state_digest", "source_commit")}
    if state["events"] == ii22.VERSION:
        following = ii22.stream(state["update"]) if state["update"] < ii22.BASE+800 else None
    else:
        following = stream_at(state["update"]-state["mastery_updates"])
    receipt.update(manifest=checksum(path / "complete.json"), next_stream=following, tensor_counts=counts,
        mean_absolute_gate=statistics.mean(gates), gate_percentiles=[quantiles[i] for i in (4, 49, 94)],
        abs_gate_below_0_01=sum(x < .01 for x in gates), abs_gate_above_0_95=sum(x > .95 for x in gates))
    receipt["l2"] = {k: math.sqrt(sum(x*x for x in v)) for k, v in tracked.items()}
    if reference is not None:
        receipt["difference_l2"] = {
            k: math.sqrt(sum((x-y)**2 for x, y in zip(v, reference[k], strict=True))) for k, v in tracked.items()}
    return receipt, tracked


def movement(paths):
    """Actual FP32 model displacement between verified endpoints. No optimizer reconstruction."""
    if sys.byteorder != "little":
        raise ValueError("expected little-endian tensor storage")
    previous = None
    result = []
    for path in paths:
        receipt, current = inspect(path, None, components=True)
        if previous is not None:
            if previous.keys() != current.keys() or prior["update"] >= receipt["update"]:
                raise ValueError("expected ordered checkpoints with matching tensors")
            groups = {}
            for key in current:
                group = "shared" if key.startswith("blocks.") else key.split(".")[0]
                totals = groups.setdefault(group, [0, 0., 0.])
                totals[0] += len(current[key])
                totals[1] += math.fsum(v*v for v in previous[key])
                totals[2] += math.fsum((x-y)**2 for x, y in zip(current[key], previous[key], strict=True))
            result.append(dict(start=prior["update"], end=receipt["update"],
                               start_digest=prior["state_digest"], end_digest=receipt["state_digest"],
                               text_steps=(receipt["next_source_cursor"]-prior["next_source_cursor"])//4096,
                               event_steps=(receipt["next_event_cursor"]-prior["next_event_cursor"])//BATCH,
                               groups={k: dict(elements=n, initial_l2=math.sqrt(a), displacement_l2=math.sqrt(b),
                                               relative=math.sqrt(b/a) if a else None)
                                       for k, (n, a, b) in groups.items()}))
        prior, previous = receipt, current
    return result


def rolling_snapshot(root, tensors):
    """A pointer can advance before pruning finishes. Retry only on observed rotation."""
    def listing():
        latest = (root / "latest").read_text().strip()
        if not GENERATION.fullmatch(latest):
            raise ValueError("invalid generation pointer")
        return latest, sorted(p for p in root.iterdir() if GENERATION.fullmatch(p.name))

    for attempt in range(2):
        latest, directories = listing()
        rolling = []
        try:
            for directory in directories:
                data, _ = inspect(directory, tensors)
                if data["update"] != int(directory.name[1:13]):
                    raise ValueError("generation name mismatch")
                rolling.append(data)
        except FileNotFoundError:
            if not attempt and not directory.exists() and directory.name != listing()[0]:
                continue
            raise
        if listing() == (latest, directories) and directories and directories[-1].name == latest:
            return rolling
    raise ValueError("generation list changed during verification, inspect and retry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", default="first-2m")
    parser.add_argument("--movement", action="store_true", help="compare pin and both rolling generations")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.pin):
        parser.error("invalid milestone name")
    root = artifact_home() / "checkpoints/managed-cahokia-ii"
    if args.movement:
        latest = (root / "latest").read_text().strip()
        paths = sorted(p for p in root.iterdir() if GENERATION.fullmatch(p.name))
        if len(paths) != 2 or paths[-1].name != latest:
            raise ValueError("wait for checkpoint rotation to finish")
        result = movement([artifact_home() / "milestones/cahokia-ii" / args.pin, *paths])
        if latest != (root / "latest").read_text().strip():
            raise ValueError("checkpoint rotated, retry")
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    first, tensors = inspect(artifact_home() / "milestones/cahokia-ii" / args.pin, None)
    rolling = rolling_snapshot(root, tensors)
    print(json.dumps(dict(reference=first, rolling=rolling), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
