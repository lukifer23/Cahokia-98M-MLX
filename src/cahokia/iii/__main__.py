"""Cahokia III entry point. Import MLX only for explicit device operations."""

import argparse
import json

from .config import Config, DEFAULT


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m cahokia.iii")
    parser.add_argument("--config", default=DEFAULT)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("inventory", help="inspect configuration and exact parameter counts")
    usage = commands.add_parser(
        "storage", help="total allocated bytes, III ceiling and space after reserves"
    )
    usage.add_argument(
        "--additional-mib",
        type=int,
        default=0,
        help="test further growth excluding the mandatory 2 GiB allowance",
    )
    sizing = commands.add_parser(
        "capacity", help="check prequalification room including full rotation"
    )
    for item in ("input", "build", "evidence"):
        sizing.add_argument(
            f"--{item}-mib", type=int, default=0, help="additional MiB beyond bytes already on disk"
        )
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
    for name in ("status", "run-report", "pause", "inspect"):
        commands.add_parser(name)
    for operation in ("repair", "pin"):
        task = commands.add_parser(
            operation,
            help="verify and plan offline maintenance. Apply only with the matching digest",
        )
        if operation == "pin":
            task.add_argument("name")
        task.add_argument("--approve")
    for kind in ("qualify", "train", "review", "export", "final", "confirm"):
        task = commands.add_parser(
            "propose-" + kind, help="prepare a new bounded decision without starting compute"
        )
        task.add_argument("--seconds", type=int, required=True)
        task.add_argument(
            "--recover",
            action="store_true",
            help="acknowledge an interrupted attempt from its verified head",
        )
        if kind in ("qualify", "train"):
            task.add_argument("--updates", type=int, required=True)
        if kind == "qualify":
            task.add_argument("--data")
            task.add_argument("--targets", type=int)
        if kind == "train":
            task.add_argument(
                "--promotion", help="approved passing Standard report for a stage transition"
            )
        if kind == "review":
            task.add_argument(
                "--split", choices=("development", "transfer", "support"), default="development"
            )
            task.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
            from .protocol import TIERS

            extent = task.add_mutually_exclusive_group()
            extent.add_argument("--tier", choices=tuple(TIERS))
            extent.add_argument("--roots", type=int)
            task.add_argument("--message", choices=("native", "zero", "permute"), default="native")
        if kind == "final":
            task.add_argument(
                "--reference",
                required=True,
                help="passing complete science report of the terminal checkpoint",
            )
        if kind == "export":
            task.add_argument("--export", required=True)
    task = commands.add_parser("start", help="consume one exact, operator-approved proposal")
    task.add_argument("--approve", required=True)
    task.add_argument("--foreground", action="store_true")
    for op in ("results", "compare"):
        task = commands.add_parser(op)
        task.add_argument("report")
        if op == "compare":
            task.add_argument("other")
    task = commands.add_parser("demo", help="run one approved local request from stdin")
    task.add_argument("name")
    task.add_argument("--approve-bundle", required=True)
    task.add_argument("--seconds", required=True, type=int)
    task.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    task.add_argument("--limit", type=int, default=64)
    task.add_argument("--utc", type=float)
    task.add_argument("--elapsed", type=float)
    task.add_argument("--event", type=int, default=0)
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.command == "inventory":
        result = dict(version=config.version, identity=config.identity, **config.model.summary())
    elif args.command == "storage":
        from .artifacts import storage

        result = storage(args.additional_mib * 2**20)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        if not result["fits"]:
            raise SystemExit(1)
        return
    elif args.command == "capacity":
        from .report import capacity

        result = capacity(
            config, args.input_mib * 2**20, args.build_mib * 2**20, args.evidence_mib * 2**20
        )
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
    elif args.command.startswith("propose-"):
        from .admission import register

        opts = vars(args).copy()
        kind = opts.pop("command").removeprefix("propose-")
        opts.pop("config")
        if kind == "review":
            tier = opts.pop("tier")
            if opts["roots"] is None:
                opts["roots"] = TIERS[tier or "science"]
            opts["review"] = {k: opts.pop(k) for k in ("split", "roots", "depth", "message")}
        result = register(config, kind, **opts)
    elif args.command in ("repair", "pin"):
        from .recovery import maintain

        result = maintain(
            config, args.command, name=getattr(args, "name", None), approve=args.approve
        )
    elif args.command == "start":
        from .manager import launch

        result = launch(args.approve, foreground=args.foreground)
    elif args.command in ("status", "pause"):
        from .manager import show, pause

        result = show() if args.command == "status" else pause()
    elif args.command in ("run-report", "inspect"):
        from .report import report, inventory

        result = report(config) if args.command == "run-report" else inventory(config)
    elif args.command in ("results", "compare"):
        from .admission import stored_review, run_path
        from .artifacts import read_json
        from .protocol import compare
        from .report import results
        from .provenance import validate_run

        run = validate_run(config, read_json(run_path() / "lineage.json"))
        left = stored_review(run, args.report)
        result = (
            results(run, left)
            if args.command == "results"
            else compare(left, stored_review(run, args.other))
        )
    elif args.command == "demo":
        import sys
        from .execution import Clock
        from .portable import demo

        result = demo(
            args.name,
            args.approve_bundle,
            sys.stdin.read(65537),
            seconds=args.seconds,
            depth=args.depth,
            limit=args.limit,
            clock=Clock(args.utc, args.elapsed, args.event),
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
