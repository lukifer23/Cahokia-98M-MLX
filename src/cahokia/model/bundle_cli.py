"""Standalone terminal runner shipped inside a Cahokia model bundle."""

import argparse
import json
from pathlib import Path

from cahokia.config import DEPTHS
from cahokia.model.bundle import load_bundle
from cahokia.model.inference import generate


def main():
    parser = argparse.ArgumentParser(description="Decode an exported Cahokia model locally")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--depth", type=int, choices=DEPTHS, action="append")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--tool", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 1024:
        parser.error("maximum new tokens must be 1–1024")
    model, tokenizer, manifest = load_bundle(args.bundle)
    depths = list(dict.fromkeys(args.depth or [2]))
    warned = sorted(set(depths) - set(manifest["observed_training_depths"]))
    if warned:
        print(json.dumps({"unverified_training_depths": warned}))
    arithmetic = None
    if args.tool:
        from cahokia.compute import Arithmetic

        arithmetic = Arithmetic()
    prompt = args.prompt_file.read_text()
    for depth in depths:
        row = generate(model, tokenizer, prompt, depth=depth, max_new_tokens=args.max_new_tokens, arithmetic=arithmetic)
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
