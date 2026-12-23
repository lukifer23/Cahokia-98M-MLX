"""Local export loader and bounded CLI. No training data, optimizer or historical weights."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import mlx.core as mx
from mlx.utils import tree_unflatten

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.program import DIGEST
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import Clock
from cahokia.iii.device import activate
from cahokia.runtime.resources import ResourceGuard
from .inference import Options, Runtime
from .model import Assembly
from .spec import Config
from .tokenizer import load

FORMAT = "assembly-local-1"


def digest(path):
    with path.open("rb") as f:
        return sha256_stream(f)


def sha256_stream(stream):
    h = sha256()
    while chunk := stream.read(4 << 20):
        h.update(chunk)
    return h.hexdigest()


def verify(folder):
    root = folder.expanduser().absolute()
    if root.resolve() != root or (root / "export.json").is_symlink():
        raise ValueError("unsafe model folder")
    meta = json.loads((root / "export.json").read_bytes())
    identity = meta.pop("identity")
    if (
        identity != fingerprint(meta)
        or meta["format"] != FORMAT
        or meta["wasm"] != DIGEST
        or fingerprint(meta["config"]) != fingerprint(asdict(Config()))
        or not {"model.safetensors", "tokenizer.json", "src/cahokia/compute/program.wat"}
        <= meta["files"].keys()
    ):
        raise ValueError("incompatible export")
    for filename, h in meta["files"].items():
        path = root / filename
        if not path.is_relative_to(root) or path.resolve() != path or digest(path) != h:
            raise ValueError("damaged export component")
    return dict(meta, identity=identity)


def runtime(folder, tick):
    meta = verify(folder)
    model = Assembly()
    values = mx.load(str(folder / "model.safetensors"))
    if (
        {name: x.shape for name, x in values.items()} != model.config.model.inventory()
        or not all(x.dtype == mx.float32 for x in values.values())
        or not mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in values.values()])).item()
    ):
        raise ValueError("invalid exported weights")
    model.update(tree_unflatten(values))
    model.parameter_inventory()
    model.eval()
    mx.eval(model.state)
    tick()
    return Runtime(model, load(folder / "tokenizer.json"), DecimalEngine(), tick), meta


def main(argv=None):
    cli = argparse.ArgumentParser(description="Cahokia IV · Assembly on native Metal")
    cli.add_argument("prompt", nargs="?")
    cli.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="verified private export directory",
    )
    cli.add_argument("--interactive", action="store_true", help="one independent request per line")
    cli.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    cli.add_argument("--utc", type=float, help="explicit Unix seconds, missing if omitted")
    cli.add_argument("--elapsed", type=float, help="explicit elapsed seconds, missing if omitted")
    cli.add_argument("--max-new", type=int, default=96)
    cli.add_argument("--trace", action="store_true", help="write a JSON diagnostic to stderr")
    cli.add_argument(
        "--complete", action="store_true", help="natural continuation, bypass chat and calls"
    )
    args = cli.parse_args(argv)
    if bool(args.prompt is not None) == args.interactive:
        cli.error("give a prompt or select --interactive")
    if args.complete and (args.utc is not None or args.elapsed is not None):
        cli.error("temporal inputs are for chat requests")
    clock = Clock(args.utc, args.elapsed)
    clock.features()
    folder = args.model.expanduser().absolute()
    guard = ResourceGuard(folder)

    def tick():
        memory = max(mx.get_peak_memory(), mx.get_active_memory())
        if memory > 11 << 30:
            raise RuntimeError("MLX allocation limit")
        _, reason = guard.sample(memory)
        if reason:
            raise RuntimeError(reason)

    activate()
    tick()
    engine, meta = runtime(folder, tick)
    policy = meta["policy"]
    options = Options(
        depth=args.depth,
        threshold=policy["threshold"],
        temperature=policy["temperature"],
        max_new=args.max_new,
    )

    def reply(prompt):
        tick()
        if args.complete:
            print(engine.complete(prompt, options), flush=True)
        else:
            result = engine.answer(prompt, clock, options)
            print(result.text, flush=True)
            if args.trace:
                print(
                    json.dumps(asdict(result), ensure_ascii=False, allow_nan=False),
                    file=sys.stderr,
                    flush=True,
                )
        tick()

    if args.interactive:
        while True:
            try:
                prompt = input("You › ")
            except EOFError:
                break
            if prompt in ("/exit", "/quit"):
                break
            if prompt.strip():
                reply(prompt)
    else:
        reply(args.prompt)


if __name__ == "__main__":
    main()
