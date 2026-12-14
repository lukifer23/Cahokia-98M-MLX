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
    for name in ("data-plan", "build-data"):
        task = commands.add_parser(name)
        task.add_argument("name")
        task.add_argument("--seconds", type=int, required=True)
        if name == "build-data":
            task.add_argument("--approve", required=True, help="approved proposal identity")
    commands.add_parser("inspect-data").add_argument("name")
    task = commands.add_parser("audit-events")
    task.add_argument("name")
    task.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.command == "inventory":
        result = dict(version=config.version, identity=config.identity, **config.model.summary())
    elif args.command == "check-model":
        from .checks import cpu_model

        result = cpu_model(config)
    elif args.command == "audit-events":
        from .batch import audit
        from .corpus import Corpus
        from .artifacts import root

        result = audit(config, Corpus(root("data", args.name)).tokenizer, args.cycles)
    elif args.command == "inspect-data":
        from .artifacts import root
        from .corpus import Corpus

        data = Corpus(root("data", args.name))
        result = dict(identity=data.receipt["identity"], **data.meta)
    elif args.command in ("data-plan", "build-data"):
        from .corpus import proposal, prepare

        result = (
            proposal(args.name, args.seconds)
            if args.command == "data-plan"
            else prepare(args.name, args.seconds, args.approve)
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
