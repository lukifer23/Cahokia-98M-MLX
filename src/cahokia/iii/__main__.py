"""Cahokia III entry point. Import MLX only for explicit device operations."""

import argparse
import json

from .config import Config, DEFAULT


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m cahokia.iii")
    parser.add_argument("--config", default=DEFAULT)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("inventory", help="inspect configuration and exact parameter counts")
    commands.add_parser("check-model", help="short full-size CPU forward and cache check")
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.command == "inventory":
        result = dict(version=config.version, identity=config.identity, **config.model.summary())
    elif args.command == "check-model":
        from .checks import cpu_model

        result = cpu_model(config)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
