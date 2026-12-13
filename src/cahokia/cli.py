import argparse
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

from cahokia.campaign import STORAGE_CAP_GIB, artifact_home, compute_session

GIB = 1024**3


def mac_command(*args):
    return subprocess.check_output(args, text=True).strip()


def inspect_host():
    info = {"platform": platform.platform(), "python": platform.python_version()}
    if platform.system() == "Darwin":
        info.update(
            chip=mac_command("sysctl", "-n", "machdep.cpu.brand_string"),
            hardware=mac_command("sysctl", "-n", "hw.model"),
            unified_bytes=int(mac_command("sysctl", "-n", "hw.memsize")),
            os_build=mac_command("sw_vers", "-buildVersion"),
            swap=mac_command("sysctl", "-n", "vm.swapusage"),
            pressure=mac_command("memory_pressure", "-Q"),
            power=mac_command("pmset", "-g", "batt"),
            thermal=mac_command("pmset", "-g", "therm"),
        )
    try:
        import mlx.core as mx
    except ImportError:
        info["metal"] = False
    else:
        info["mlx"] = mx.__version__
        info["metal"] = mx.metal.is_available()
        if info["metal"]:
            sample = mx.arange(4, dtype=mx.float32, stream=mx.gpu)
            info["metal_probe"] = mx.sum(sample * sample, stream=mx.gpu).item()
            info["device"] = mx.device_info(mx.gpu)
    return info


def storage_plan(home, checkout, cap_bytes, floor_bytes, additional_bytes):
    home = home.expanduser().resolve()
    checkout = checkout.resolve()
    if home == checkout or checkout in home.parents or home in checkout.parents:
        raise ValueError("CAHOKIA_HOME must be separate from the checkout")
    if min(cap_bytes, floor_bytes) <= 0 or additional_bytes < 0:
        raise ValueError("cap and floor must be positive and growth nonnegative")
    mount_path = next(path for path in (home, *home.parents) if path.exists())
    usage = shutil.disk_usage(mount_path)
    # Count allocated bytes, including incomplete writes and local staging.
    project_bytes = 0
    charged_inodes = set()
    for path in home.rglob("*"):
        if path.is_dir():
            continue
        inode = path.lstat()
        identity = (inode.st_dev, inode.st_ino)
        if identity not in charged_inodes:
            project_bytes += inode.st_blocks * 512
            charged_inodes.add(identity)
    return {
        "home": str(home),
        "project_allocated_bytes": project_bytes,
        "available_bytes": usage.free,
        "project_cap_bytes": cap_bytes,
        "free_space_floor_bytes": floor_bytes,
        "additional_peak_bytes": additional_bytes,
        "fits": project_bytes + additional_bytes <= cap_bytes
        and usage.free - additional_bytes >= floor_bytes,
    }


def main():
    parser = argparse.ArgumentParser(prog="cahokia")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="inspect the host and run a small Metal operation")
    commands.add_parser("campaign-report", help="read active-time use and the remaining campaign budget")
    storage = commands.add_parser("storage", help="dry-run disk admission")
    storage.add_argument("--peak-gib", type=float, required=True, help="additional peak allocation")
    storage.add_argument("--cap-gib", type=float, default=STORAGE_CAP_GIB)
    storage.add_argument("--floor-gib", type=float, default=15)
    prepare = commands.add_parser("prepare-fineweb", help="prepare the pinned FineWeb-Edu qualification sample")
    prepare.add_argument("--documents", type=int, default=4096)
    mixture = commands.add_parser("prepare-mixture", help="build the pinned multi-source campaign corpus")
    mixture.add_argument("--train-ids", type=int, required=True)
    extension = commands.add_parser("extend-mixture", help="append a deduplicated broad training tranche")
    extension.add_argument("--train-ids", type=int, required=True)
    extension.add_argument("--dry-run", action="store_true", help="check staging capacity without opening a compute session")
    verify = commands.add_parser("verify-data", help="verify local corpus checksums")
    verify.add_argument("--mixture", action="store_true")
    audit = commands.add_parser("audit-data", help="independently inspect all indexed corpus tokens")
    audit.add_argument("--mixture", action="store_true")
    qualify = commands.add_parser("qualify", help="run a bounded full-model optimizer pilot")
    qualify.add_argument("--recipe", choices=("hybrid", "adamw"), default="hybrid")
    qualify.add_argument("--context", choices=(512, 1024, 2048, 4096, 8192), type=int, default=512)
    qualify.add_argument("--steps", type=int, default=10)
    qualify.add_argument("--accumulation", type=int, default=1)
    qualify.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    qualify.add_argument("--ns-steps", choices=(3, 5), type=int, default=5)
    qualify.add_argument("--repeat", action="store_true", help="overfit the first effective batch")
    qualify.add_argument("--checkpoint-run", help="write recovery state under this local run name")
    qualify.add_argument("--resume", action="store_true", help="resume the named qualification run")
    qualify.add_argument("--mixture", action="store_true", help="train on the verified broader corpus")
    qualify.add_argument("--eval-documents", type=int, default=0)
    qualify.add_argument("--max-update-seconds", type=float)
    qualify.add_argument("--varying", action="store_true", help="train the deterministic depth schedule")
    instructions = commands.add_parser("prepare-sft", help="prepare the local, masked instruction corpus")
    instructions.add_argument("--synthetic-count", type=int, default=4096)
    sft = commands.add_parser("launch-sft", help="launch common instruction tuning from a verified base")
    sft.add_argument("name")
    sft.add_argument("base_generation", type=Path)
    sft.add_argument("--epochs", type=int, default=1)
    sft.add_argument("--accumulation", type=int, default=4)
    context_plan = commands.add_parser("context-inventory", help="count nonoverlapping full-document training windows")
    context_plan.add_argument("--updates", type=int)
    context_plan.add_argument("--broad-targets", type=int, help="completed broad cursor for repeated-exposure accounting")
    context_plan.add_argument("--ii", action="store_true", help="use the Cahokia II bucket policy")
    context_plan.add_argument("--max-context", type=int, choices=(1024, 2048, 4096, 8192, 12288, 16384), default=8192)
    advance = commands.add_parser("continue-ii", help="pin the released II broad boundary and continue context")
    advance.add_argument("--updates", type=int, required=True)
    advance.add_argument("--max-context", type=int, choices=(2048, 4096, 8192, 12288, 16384), required=True)
    advance.add_argument("--cooldown-updates", type=int, default=0)
    context_run = commands.add_parser("launch-context", help="continue a pinned broad checkpoint on coherent long documents")
    context_run.add_argument("name")
    context_run.add_argument("base_generation", type=Path)
    context_run.add_argument("--updates", type=int, required=True)
    context_run.add_argument("--max-context", type=int, choices=(1024, 2048, 4096, 8192), default=8192)
    context_run.add_argument("--cooldown-updates", type=int, default=0)
    successor = commands.add_parser("launch-ii", help="initialize the single Cahokia II trajectory")
    successor.add_argument("--plan", type=Path, default=Path("configs/cahokia-ii.toml"))
    pretrain = commands.add_parser("launch-pretraining", help="launch a verified broad pretraining tranche")
    pretrain.add_argument("name")
    pretrain.add_argument("--plan", type=Path, required=True)
    launch = commands.add_parser("launch-qualification", help="launch a detached, checkpointed pilot")
    launch.add_argument("name")
    launch.add_argument("--recipe", choices=("hybrid", "adamw"), default="hybrid")
    launch.add_argument("--context", choices=(512, 1024, 2048, 4096, 8192), type=int, default=1024)
    launch.add_argument("--steps", type=int, required=True)
    launch.add_argument("--accumulation", type=int, default=4)
    launch.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    launch.add_argument("--ns-steps", choices=(3, 5), type=int, default=3)
    launch.add_argument("--varying", action="store_true")
    launch.add_argument("--mixture", action="store_true")
    launch.add_argument("--low-resource", action="store_true", help="use context 512 and accumulation one")
    for action in ("status", "pause", "resume", "stop", "admit-os-stop"):
        managed = commands.add_parser(action, help=f"{action} a managed run")
        managed.add_argument("name")
        if action == "admit-os-stop":
            managed.add_argument("--attempt", required=True)
            managed.add_argument("--evidence", required=True, help="independent evidence of OS shutdown")
        if action == "resume":
            from cahokia.runtime.ii_window import LIMITS
            managed.add_argument("--refinement", choices=(*LIMITS,"ii22"), help="managed refinement window")
            managed.add_argument("--approval-sha256",help="operator approval digest for the II.2 screen")
            managed.add_argument("--batch-size", type=int, choices=(1, 2, 4), help="regroup unchanged broad sequences")
    gpu = commands.add_parser("gpu-samples", help="sample the read-only Apple GPU device counter")
    gpu.add_argument("--count", type=int, default=16)
    gpu.add_argument("--interval", type=float, default=0.5)
    run_report = commands.add_parser("run-report", help="summarize depth, exposure, and active throughput")
    run_report.add_argument("name")
    run_report.add_argument("--export", type=Path, help="write sanitized research tables and a Markdown log")
    pin = commands.add_parser("pin-checkpoint", help="preserve a full local checkpoint outside rolling retention")
    pin.add_argument("run")
    pin.add_argument("name")
    pin.add_argument("--update", type=int)
    reward = commands.add_parser("probe-reward", help="compare Fast and Standard exact-verifier signal")
    reward.add_argument("common_checkpoint", type=Path)
    reward.add_argument("name")
    control = commands.add_parser("prepare-reward-control", help="build matched exact-gold supervised examples")
    control.add_argument("probe", type=Path)
    control.add_argument("common_checkpoint", type=Path)
    control.add_argument("--examples", type=int, default=1024)
    launch_control = commands.add_parser("launch-reward-control", help="launch the matched supervised branch")
    launch_control.add_argument("name")
    launch_control.add_argument("base_generation", type=Path)
    launch_control.add_argument("--epochs", type=int, default=1)
    launch_control.add_argument("--accumulation", type=int, default=4)
    policy = commands.add_parser("launch-policy", help="launch depth-matched group-relative updates after a passing probe")
    policy.add_argument("name")
    policy.add_argument("base_generation", type=Path)
    policy.add_argument("probe", type=Path)
    policy.add_argument("--updates", type=int, default=20)
    policy.add_argument("--attempts", type=int, default=256)
    panel = commands.add_parser("freeze-eval", help="freeze local development and final capability panels")
    panel.add_argument("--examples-per-family", type=int, default=12)
    commands.add_parser("verify-eval", help="validate the frozen local capability panels")
    freeze_challenge = commands.add_parser("freeze-challenge", help="freeze a separate development record-edit challenge")
    freeze_challenge.add_argument("--version", type=int, choices=(1, 2), default=1)
    challenge = commands.add_parser("evaluate-challenge", help="score paired relevant and irrelevant record edits")
    challenge.add_argument("generation", type=Path)
    challenge.add_argument("--version", type=int, choices=(1, 2), default=1)
    calculator = commands.add_parser("exact", help="verify a typed arithmetic call on the bundled WebAssembly module")
    calculator.add_argument("call")
    export = commands.add_parser("export", help="write a standalone local BF16 model bundle")
    export.add_argument("generation", type=Path)
    export.add_argument("name")
    compare = commands.add_parser("compare-checkpoints", help="verify which checkpoint tensors changed")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    measure = commands.add_parser("measure-checkpoint", help="score reserved language loss and inspect activations")
    measure.add_argument("generation", type=Path)
    measure.add_argument("--documents", type=int, default=72)
    measure.add_argument("--paired-depths", choices=("subset", "full"), help="score identical passages at all three depths")
    measure.add_argument("--context", type=int, choices=(1024, 2048, 4096, 8192), default=1024)
    measure.add_argument("--verify-standard", action="store_true", help="check Standard against routine and independent loss")
    measure.add_argument("--check-forward-precision", action="store_true",
                         help="compare BF16 and FP32 forward on one frozen document per domain")
    quantize = commands.add_parser("quantize-export", help="pack a verified BF16 export for local MLX inference")
    quantize.add_argument("reference", type=Path)
    quantize.add_argument("name")
    quantize.add_argument("--bits", type=int, choices=(4, 8), default=4)
    compare_exports = commands.add_parser("compare-exports", help="evaluate BF16 and affine exports sequentially")
    compare_exports.add_argument("reference", type=Path)
    compare_exports.add_argument("packed", type=Path)
    compare_exports.add_argument("--context", type=int, choices=(0, 1024, 2048, 4096, 8192), default=0)
    compare_exports.add_argument("--cases", type=int, default=6)
    compare_exports.add_argument("--max-new-tokens", type=int, default=64)
    verify_export = commands.add_parser("verify-export", help="decode a local BF16 export in a fresh process")
    verify_export.add_argument("name")
    verify_export.add_argument("--prompt-file", type=Path, required=True)
    demo = commands.add_parser("generate", help="decode a local checkpoint at a selected recurrent depth")
    demo.add_argument("generation", type=Path)
    demo.add_argument("--prompt-file", type=Path, required=True)
    demo.add_argument("--depth", type=int, choices=(1, 2, 3), action="append")
    demo.add_argument("--max-new-tokens", type=int, default=96)
    demo.add_argument("--tool", action="store_true", help="enable the bounded arithmetic tool")
    demo.add_argument("--document-prefix", action="store_true", help="complete a raw document prefix without chat controls")
    demo.add_argument("--reference-file", type=Path, help="score a fixed reference continuation in document-prefix mode")
    local_demo = commands.add_parser("demo", help="serve a loopback interface for a local export")
    local_demo.add_argument("bundle", type=Path)
    local_demo.add_argument("--port", type=int, default=8765)
    evaluate = commands.add_parser("evaluate-panel", help="score paired depths on a frozen capability panel")
    evaluate.add_argument("generation", type=Path)
    evaluate.add_argument("--split", choices=("development", "final"), default="development")
    evaluate.add_argument("--context", choices=(0, 1024, 2048, 4096, 8192), type=int)
    evaluate.add_argument("--cases", type=int)
    evaluate.add_argument("--max-new-tokens", type=int, default=157)
    evaluate.add_argument("--tool", action="store_true", help="allow model-requested arithmetic calls")
    evaluate.add_argument("--tool-condition", choices=("tokens", "hidden", "corrupt", "wrong-operand"),
                          default="tokens", help="select an assisted development control")
    analysis = commands.add_parser("summarize-panel", help="summarize paired accuracy, uncertainty, and latency")
    analysis.add_argument("receipt", type=Path)
    analysis.add_argument("--paired-against", type=Path)
    scorer = commands.add_parser("score-record", help="score a saved JSON response against a reserved answer")
    scorer.add_argument("response", type=Path)
    scorer.add_argument("gold", type=Path)
    args = parser.parse_args()
    if args.command == "campaign-report":
        from cahokia.campaign import ledger_report

        print(json.dumps(ledger_report(), indent=2))
        return
    if args.command == "inspect":
        print(json.dumps(inspect_host(), indent=2))
        return
    if args.command == "exact":
        from dataclasses import asdict

        from cahokia.compute import Arithmetic, parse_call

        try:
            result = Arithmetic().execute(parse_call(args.call))
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(asdict(result), indent=2))
        return
    if args.command == "summarize-panel":
        from cahokia.eval.analysis import summarize

        report = summarize(args.receipt, paired_against=args.paired_against)
        print(json.dumps(report, indent=2))
        return
    if args.command == "score-record":
        from cahokia.eval.records import parse_answer, score

        expected = parse_answer(args.gold.read_text())
        print(json.dumps(score(args.response.read_text(), expected), indent=2))
        return
    home = artifact_home()
    if args.command == "pin-checkpoint":
        from cahokia.runtime.supervisor import run_path
        from cahokia.training.milestones import pin_checkpoint

        try:
            run_name = run_path(args.run).name
            record = pin_checkpoint(
                home / "checkpoints" / ("managed-" + run_name),
                home / "milestones" / run_name,
                args.name,
                update=args.update,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(record, indent=2))
        return
    if args.command == "run-report":
        from cahokia.runtime.report import summarize

        report = summarize(args.name)
        if args.export is not None:
            from cahokia.runtime.research_export import export_research

            report["export"] = export_research(args.name, report, args.export)
        print(json.dumps(report, indent=2))
        return
    if args.command == "prepare-sft":
        from cahokia.data.instructions import build_instructions

        with compute_session("sft-data"):
            plan = storage_plan(home, Path(__file__).resolve().parents[2], STORAGE_CAP_GIB * GIB, 15 * GIB, GIB)
            if not plan["fits"]:
                parser.error("instruction data exceeds the storage budget")
            data = home / "data"
            print(json.dumps(build_instructions(data / "instructions-v3", data / "broad-v1" / "tokenizer.json",
                                                synthetic_count=args.synthetic_count), indent=2))
        return
    if args.command == "context-inventory":
        from cahokia.training.context import inventory

        if args.max_context > 8192 and not args.ii:
            parser.error("12K and 16K use the Cahokia II policy, pass --ii")
        if args.updates is not None and not 1 <= args.updates <= 30000:
            parser.error("context inventory supports 1–30000 planned updates")
        if args.broad_targets is not None and args.updates is None:
            parser.error("--broad-targets requires --updates")
        try:
            result = inventory(home / "data" / "broad-v1", updates=args.updates, maximum=args.max_context,
                               broad_targets=args.broad_targets, successor=args.ii)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    if args.command == "continue-ii":
        from cahokia.data.context import ii_length
        from cahokia.runtime.supervisor import launch
        from cahokia.training.ii import RUN

        if not 1 <= args.updates <= 30000 or not 0 <= args.cooldown_updates <= args.updates:
            parser.error("invalid context schedule")
        if not any(ii_length(i, args.max_context) == args.max_context for i in range(args.updates)):
            parser.error("the schedule would never reach the requested width")
        try:
            result = launch(RUN, transition={"updates": args.updates, "maximum": args.max_context,
                                              "cooldown_updates": args.cooldown_updates})
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    if args.command == "launch-ii":
        import tomllib
        from cahokia.runtime.supervisor import launch
        from cahokia.training.ii import RUN, validate_plan

        with args.plan.open("rb") as handle:
            config = tomllib.load(handle)
        validate_plan(config)
        print(json.dumps(launch(RUN, config), indent=2))
        return
    if args.command in {"launch-context", "launch-sft", "launch-reward-control", "launch-policy", "launch-pretraining", "launch-qualification", "status", "pause", "resume", "stop", "admit-os-stop"}:
        from cahokia.runtime import supervisor

        try:
            if args.command == "launch-qualification":
                if not 1 <= args.steps <= 100 or not 1 <= args.accumulation <= 8:
                    parser.error("qualification allows 1–100 updates and 1–8 accumulation steps")
                config = {
                    "recipe": args.recipe, "context": 512 if args.low_resource else args.context,
                    "steps": args.steps, "accumulation": 1 if args.low_resource else args.accumulation,
                    "batch_size": 1 if args.low_resource else args.batch_size,
                    "repeat": False, "ns_steps": args.ns_steps, "varying": args.varying,
                    "dataset_name": "broad-v1" if args.mixture else "fineweb-qualification-v1",
                }
                result = supervisor.launch(args.name, config)
            elif args.command == "launch-context":
                if not 1 <= args.updates <= 30000 or not 0 <= args.cooldown_updates <= args.updates:
                    parser.error("select a valid context update and cooldown count")
                base = args.base_generation.resolve()
                if (home / "milestones") not in base.parents or not (base / "complete.json").is_file():
                    parser.error("context continuation requires a pinned local base generation")
                result = supervisor.launch(args.name, {
                    "dataset_name": "broad-v1", "phase": "context-continuation",
                    "base_generation": str(base), "updates": args.updates, "maximum": args.max_context,
                    "cooldown_updates": args.cooldown_updates,
                })
            elif args.command == "launch-policy":
                from cahokia.training.reward import MIN_UPDATES, read_probe

                if not MIN_UPDATES <= args.updates <= args.attempts <= 1024:
                    parser.error("policy updates require a bounded, viable prompt budget")
                base = args.base_generation.resolve()
                if (home / "milestones") not in base.parents:
                    parser.error("policy fitting requires a pinned common checkpoint")
                probe = args.probe.resolve()
                decision = read_probe(probe, base)
                if decision["selected"] is None:
                    parser.error("reward probe did not qualify a signal")
                result = supervisor.launch(args.name, {
                    "dataset_name": "broad-v1", "phase": "verifiable-reward",
                    "base_generation": str(base), "probe": str(probe),
                    "updates": args.updates, "prompt_budget": args.attempts,
                })
            elif args.command in {"launch-sft", "launch-reward-control"}:
                if not 1 <= args.epochs <= 6 or not 1 <= args.accumulation <= 8:
                    parser.error("supervised training allows 1–6 epochs and 1–8 microbatches per update")
                control_branch = args.command == "launch-reward-control"
                instruction_directory = "reward-control-v1" if control_branch else "instructions-v3"
                if not (home / "data" / instruction_directory / "manifest.json").is_file():
                    parser.error("prepare the masked instruction corpus before launching")
                result = supervisor.launch(args.name, {
                    "dataset_name": "broad-v1", "phase": "supervised-control" if control_branch else "common-sft",
                    "base_generation": str(args.base_generation.resolve()),
                    "epochs": args.epochs, "accumulation": args.accumulation,
                    "instruction_directory": instruction_directory,
                })
            elif args.command == "launch-pretraining":
                from cahokia.training.plan import PretrainPlan

                plan = PretrainPlan.read(args.plan)
                if not (home / "data" / plan.dataset_name / "manifest.json").is_file():
                    parser.error("prepare and verify the broad corpus before launching pretraining")
                result = supervisor.launch(args.name, {
                    "recipe": plan.recipe, "context": plan.context, "accumulation": plan.accumulation,
                    "steps": None, "repeat": False, "ns_steps": plan.ns_steps, "varying": True,
                    "dataset_name": plan.dataset_name, "phase": "broad-pretraining",
                    "warmup_updates": plan.warmup_updates, "standard_updates": plan.standard_updates,
                    "checkpoint_interval": plan.checkpoint_seconds,
                    "eval_documents": plan.validation_documents, "validation_interval": plan.validation_seconds,
                })
            elif args.command == "status":
                result = supervisor.status(args.name)
            elif args.command == "admit-os-stop":
                result = supervisor.admit_os_stop(args.name, args.attempt, args.evidence)
            elif args.command == "resume":
                result = supervisor.launch(args.name, batch_size=args.batch_size, refinement=args.refinement, approval=args.approval_sha256)
            else:
                result = supervisor.request(args.name, args.command)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    if args.command == "qualify":
        from cahokia.training import qualify

        if not 1 <= args.steps <= 100 or not 1 <= args.accumulation <= 8:
            parser.error("qualification allows 1–100 updates and 1–8 accumulation steps")
        if not 0 <= args.eval_documents <= 84:
            parser.error("select 0–84 held-out documents")
        if args.max_update_seconds is not None and not 1 <= args.max_update_seconds <= 600:
            parser.error("update-time limit must be 1–600 seconds")
        if args.resume and not args.checkpoint_run:
            parser.error("--resume requires --checkpoint-run")
        checkpoint_root = None
        if args.checkpoint_run:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.checkpoint_run):
                parser.error("invalid checkpoint run name")
            checkpoint_root = home / "checkpoints" / args.checkpoint_run
        from cahokia.runtime.resources import ResourceGuard

        dataset = home / "data" / ("broad-v1" if args.mixture else "fineweb-qualification-v1")
        with compute_session("optimizer-qualification") as remaining:
            if checkpoint_root is not None:
                plan = storage_plan(home, Path(__file__).resolve().parents[2], STORAGE_CAP_GIB * GIB, 15 * GIB, 2 * GIB)
                if not plan["fits"]:
                    parser.error("checkpoint write exceeds the storage budget")
            report = qualify(
                dataset, home / "runs" / "qualification", recipe=args.recipe, context=args.context,
                steps=args.steps, accumulation=args.accumulation, repeat=args.repeat,
                ns_steps=args.ns_steps, time_budget=min(900, remaining),
                checkpoint_root=checkpoint_root, resume=args.resume, varying=args.varying,
                eval_documents=args.eval_documents, max_update_seconds=args.max_update_seconds,
                batch_size=args.batch_size, guard=ResourceGuard(home),
            )
        print(report)
        return
    if args.command == "gpu-samples":
        from cahokia.runtime.resources import sample_gpu

        if not 1 <= args.count <= 120 or not 0.25 <= args.interval <= 5 or args.count * args.interval > 60:
            parser.error("select a sampling window of at most one minute")
        print(json.dumps(sample_gpu(args.count, args.interval), indent=2))
        return
    if args.command == "compare-checkpoints":
        from cahokia.training.tensor_report import compare

        with compute_session("checkpoint-diagnostics"):
            print(json.dumps(compare(args.before, args.after), indent=2))
        return
    if args.command == "measure-checkpoint":
        import mlx.core as mx
        from cahokia.eval.language import evaluate_language
        from cahokia.model.diagnostics import inspect_prefix
        from cahokia.model.inference import load_checkpoint

        if not 1 <= args.documents <= 72:
            parser.error("select 1–72 reserved documents")
        dataset = home / "data" / "broad-v1"
        if args.paired_depths:
            import sys
            import uuid
            from cahokia.eval.depth_review import PROTOCOL, evaluate_depths, file_digest
            from cahokia.training.checkpoint import cumulative_targets

            source = Path(__file__).resolve().parents[2]
            evaluation_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
            dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=source))
            panel = home / "private" / "language-depth" / f"{PROTOCOL}.json"
            checkpoint_parent = args.generation.resolve().parent
            if checkpoint_parent.parent == home / "milestones":
                source_run = checkpoint_parent.name
            elif checkpoint_parent.parent == home / "checkpoints" and checkpoint_parent.name.startswith("managed-"):
                source_run = checkpoint_parent.name.removeprefix("managed-")
            else:
                source_run = None
            receipt = panel.parent / f"review-{uuid.uuid4().hex}.jsonl"
            with compute_session("paired-language-review"):
                model, _, state = load_checkpoint(args.generation, dataset / "tokenizer.json")
                result = evaluate_depths(model, dataset, panel, receipt, {
                    "checkpoint_sha256": file_digest(args.generation / "complete.json"),
                    "checkpoint_update": state["update"],
                    "applied_targets": state["targets_seen"],
                    "base_applied_targets": state.get("base_targets_seen"),
                    "cumulative_applied_targets": cumulative_targets(state),
                    "run": state.get("run", source_run),
                    "attempt": state.get("attempt"),
                    "training_ledger_row_id": state.get("ledger_row_id"),
                    "phase": state["phase"],
                    "training_commit": state.get("source_commit"),
                    "training_dirty": state.get("source_dirty"),
                    "evaluation_commit": evaluation_commit,
                    "evaluation_dirty": dirty,
                    "tokenizer_sha256": state["tokenizer_sha256"],
                    "corpus_prefix_sha256": state.get("dataset_prefix_sha256"),
                    "checkpoint_config": {key: state[key] for key in
                                          ("model", "schedule", "recipe", "context", "accumulation", "batch_size")
                                          if key in state},
                    "software": {"mlx": mx.__version__, "python": sys.version.split()[0]},
                }, panel_name=args.paired_depths, context=args.context, verify_standard=args.verify_standard,
                   check_forward_precision=args.check_forward_precision)
            print(json.dumps(result, indent=2))
            return
        if args.verify_standard or args.check_forward_precision or args.context != 1024:
            parser.error("verification options and non-default context require --paired-depths")
        with compute_session("checkpoint-diagnostics"):
            model, _, state = load_checkpoint(args.generation, dataset / "tokenizer.json")
            scores = evaluate_language(model, dataset, context=1024, depth=2, documents=args.documents)
            with (dataset / "validation.uint16").open("rb") as file:
                import struct
                tokens = mx.array([struct.unpack("<128H", file.read(256))], dtype=mx.int32)
            print(json.dumps({"checkpoint_update": state["update"], "language": scores,
                              "activation_probe": inspect_prefix(model, tokens, 2)}, indent=2))
        return
    if args.command == "compare-exports":
        import uuid
        from cahokia.model.compare_bundles import compare

        if not 1 <= args.cases <= 96:
            parser.error("compare 1–96 frozen development cases")
        folder = home / "private" / "record-panel-v1"
        receipt = home / "private" / "eval-runs" / f"bundle-{uuid.uuid4().hex}.jsonl"
        with compute_session("quantized-export-evaluation"):
            result = compare(args.reference, args.packed, folder, receipt, context=args.context,
                             limit=args.cases, answer_budget=args.max_new_tokens)
        print(json.dumps({"report": str(receipt), **result}, indent=2))
        return
    if args.command in {"export", "verify-export", "quantize-export"}:
        import os
        import sys
        from cahokia.runtime.supervisor import run_path

        name = run_path(args.name).name
        output = home / "exports" / name
        if args.command in {"export", "quantize-export"}:
            from cahokia.model.export import export_bundle, quantize_bundle

            with compute_session("export"):
                plan = storage_plan(home, Path(__file__).resolve().parents[2], STORAGE_CAP_GIB * GIB, 15 * GIB, GIB)
                if not plan["fits"]:
                    parser.error("export exceeds available storage budget")
                if args.command == "export":
                    manifest = export_bundle(
                        args.generation, home / "data" / "broad-v1" / "tokenizer.json",
                        output, runs=home / "runs" / "managed",
                    )
                else:
                    manifest = quantize_bundle(args.reference, output, bits=args.bits)
            summary = {key: manifest[key] for key in
                       ("format", "dtype", "trainable_parameters", "source_update", "source_phase", "observed_training_depths")}
            if "quantization" in manifest:
                summary["quantization"] = manifest["quantization"]
            print(json.dumps({"path": str(output), **summary}, indent=2))
        else:
            from cahokia.model.bundle import read_manifest

            with compute_session("export-verification"):
                read_manifest(output)
                env = dict(os.environ)
                for key in ("PYTHONPATH", "PYTHONHOME"):
                    env.pop(key, None)
                subprocess.run(
                    [sys.executable, "-s", "-m", "cahokia.model.bundle_cli", str(output),
                     "--prompt-file", str(args.prompt_file.resolve()), "--max-new-tokens", "8",
                     "--depth", "1", "--depth", "2", "--depth", "3"],
                    cwd=output, env=env, check=True,
                )
        return
    if args.command == "demo":
        from cahokia.demo import serve

        if not 0 <= args.port <= 65535:
            parser.error("port must be between 0 and 65535")
        serve(args.bundle, args.port)
        return
    if args.command == "generate":
        from cahokia.model.inference import document_reference_ids, generate, load_checkpoint, score_document_reference

        if args.reference_file and not args.document_prefix:
            parser.error("--reference-file requires --document-prefix")
        if args.document_prefix and args.tool:
            parser.error("--document-prefix cannot use --tool")
        if not 1 <= args.max_new_tokens <= 1024:
            parser.error("maximum new tokens must be between 1 and 1024")
        prompt = (args.prompt_file.read_bytes().decode("utf-8") if args.document_prefix
                  else args.prompt_file.read_text())
        reference = args.reference_file.read_bytes().decode("utf-8") if args.reference_file else None
        with compute_session("generation"):
            model, tokenizer, state = load_checkpoint(args.generation, home / "data" / "broad-v1" / "tokenizer.json")
            if reference is not None:
                prefix_ids, reference_ids = document_reference_ids(tokenizer, prompt, reference)
            arithmetic = None
            if args.tool:
                from cahokia.compute import Arithmetic

                arithmetic = Arithmetic()
            for depth in dict.fromkeys(args.depth or [2]):
                observation = generate(
                    model, tokenizer, prompt, depth=depth, max_new_tokens=args.max_new_tokens, arithmetic=arithmetic,
                    document_prefix=args.document_prefix,
                )
                if args.document_prefix:
                    import hashlib

                    from cahokia.eval.depth_review import file_digest

                    observation.update(checkpoint_update=state["update"],
                                       checkpoint_sha256=file_digest(args.generation / "complete.json"),
                                       prefix_sha256=hashlib.sha256(prompt.encode()).hexdigest())
                    if reference is not None:
                        observation["reference_sha256"] = hashlib.sha256(reference.encode()).hexdigest()
                        observation["reference"] = score_document_reference(
                            model, prefix_ids, reference_ids, depth=depth)
                print(json.dumps(observation, ensure_ascii=False))
        return
    if args.command == "evaluate-panel":
        import uuid

        from cahokia.eval.run_panel import evaluate

        if args.cases is not None and args.cases < 1:
            parser.error("case limit must be positive")
        if args.tool_condition != "tokens" and (not args.tool or args.split != "development"):
            parser.error("tool interventions require --tool and the development split")
        panel = home / "private" / "record-panel-v1"
        with compute_session("capability-evaluation"):
            report = home / "private" / "eval-runs" / f"{args.split}-{uuid.uuid4().hex}.jsonl"
            result = evaluate(
                panel, home / "data" / "broad-v1" / "tokenizer.json", args.generation, report,
                split=args.split, context=args.context, cases=args.cases, max_new_tokens=args.max_new_tokens,
                tool=args.tool, tool_condition=args.tool_condition,
            )
        print(json.dumps({"report": str(report), **result}, indent=2))
        return
    if args.command == "prepare-reward-control":
        from cahokia.training.reward import build_control

        data = home / "data"
        with compute_session("reward-control-data"):
            plan = storage_plan(home, Path(__file__).resolve().parents[2], STORAGE_CAP_GIB * GIB, 15 * GIB, GIB)
            if not plan["fits"]:
                parser.error("reward control data exceeds the storage budget")
            result = build_control(
                args.probe, args.common_checkpoint, data / "broad-v1" / "tokenizer.json",
                data / "reward-control-v1", count=args.examples,
            )
        print(json.dumps(result, indent=2))
        return
    if args.command == "probe-reward":
        from cahokia.runtime.supervisor import run_path
        from cahokia.training.reward import probe

        report = home / "private" / "reward-probes" / (run_path(args.name).name + ".jsonl")
        with compute_session("reward-probe"):
            summary = probe(args.common_checkpoint, home / "data" / "broad-v1" / "tokenizer.json", report)
        print(json.dumps({"report": str(report), **summary}, indent=2))
        return
    if args.command in {"freeze-challenge", "evaluate-challenge"}:
        import uuid
        from cahokia.eval.challenge import PROTOCOL, V2_PROTOCOL, evaluate, freeze

        protocol = PROTOCOL if args.version == 1 else V2_PROTOCOL
        destination = home / "private" / protocol
        tokenizer = home / "data" / "broad-v1" / "tokenizer.json"
        if args.command == "freeze-challenge":
            result = freeze(destination, tokenizer, protocol=protocol)
        else:
            output = home / "private" / "eval-runs" / f"{protocol}-{uuid.uuid4().hex}.jsonl"
            with compute_session("development-challenge-evaluation") as remaining:
                result = evaluate(destination, tokenizer, args.generation, output, protocol=protocol, allowance=remaining)
        print(json.dumps(result, indent=2))
        return
    if args.command in {"freeze-eval", "verify-eval"}:
        from cahokia.eval.panel import audit_panel, freeze_panel

        with compute_session("evaluation-preparation"):
            panel_path = home / "private" / "record-panel-v1"
            tokenizer_path = home / "data" / "broad-v1" / "tokenizer.json"
            if args.command == "freeze-eval":
                freeze_panel(panel_path, tokenizer_path, args.examples_per_family)
            print(json.dumps(audit_panel(panel_path, tokenizer_path), indent=2))
        return
    if args.command == "extend-mixture":
        if not 1_000_000 <= args.train_ids <= 250_000_000:
            parser.error("extension size must be 1–250 million train IDs")
        checkout = Path(__file__).resolve().parents[2]
        from cahokia.data.extend import extend_mixture, prefix_staging_bytes
        from cahokia.runtime.resources import ResourceGuard

        base = home / "data" / "broad-v1"
        prefix_bytes = prefix_staging_bytes(base)
        peak = 2 * GIB + prefix_bytes + 40 * args.train_ids
        if args.dry_run:
            plan = storage_plan(home, checkout, STORAGE_CAP_GIB * GIB, 15 * GIB, peak)
            space = min(plan["project_cap_bytes"] - plan["project_allocated_bytes"],
                        plan["available_bytes"] - plan["free_space_floor_bytes"])
            maximum = min(250_000_000, (space - 2 * GIB - prefix_bytes) // 40)
            plan.update(requested_train_ids=args.train_ids, prefix_staging_bytes=prefix_bytes,
                        max_train_ids_at_current_headroom=maximum if maximum >= 1_000_000 else 0)
            print(json.dumps(plan, indent=2))
            return
        import time

        with compute_session("data-mixture"):
            began = time.monotonic()
            peak_allocated = 0

            guard = ResourceGuard(home)

            def admit(additional=2 * GIB):
                nonlocal peak_allocated
                _, reason = guard.sample()
                if reason:
                    raise RuntimeError(f"extension staging paused for {reason}")
                plan = storage_plan(home, checkout, STORAGE_CAP_GIB * GIB, 15 * GIB, additional)
                peak_allocated = max(peak_allocated, plan["project_allocated_bytes"])
                if not plan["fits"]:
                    raise RuntimeError("extension staging exceeded the available disk budget")

            admit(2 * GIB + prefix_staging_bytes(base) + 40 * args.train_ids)
            result = extend_mixture(base, args.train_ids, admit=admit)
            print(json.dumps({**result, "preparation_seconds": time.monotonic() - began,
                              "peak_observed_project_allocated_bytes": peak_allocated}, indent=2))
        return
    if args.command in {"prepare-fineweb", "prepare-mixture", "verify-data", "audit-data"}:
        from cahokia.data.fineweb import prepare_fineweb, verify_dataset

        broad = args.command == "prepare-mixture" or (args.command in {"verify-data", "audit-data"} and args.mixture)
        dataset = home / "data" / ("broad-v1" if broad else "fineweb-qualification-v1")
        with compute_session("data-mixture" if broad else "data-qualification"):
            if args.command == "prepare-mixture":
                from cahokia.data.mixture import build_mixture

                plan = storage_plan(home, Path(__file__).resolve().parents[2], STORAGE_CAP_GIB * GIB, 15 * GIB, 2 * GIB + 40 * args.train_ids)
                if not plan["fits"]:
                    parser.error("mixture exceeds the available staging budget")
                build_mixture(dataset, args.train_ids)
            if args.command == "prepare-fineweb":
                plan = storage_plan(home, Path(__file__).resolve().parents[2], STORAGE_CAP_GIB * GIB, 15 * GIB, GIB)
                if not plan["fits"]:
                    parser.error("qualification corpus exceeds the storage budget")
                prepare_fineweb(dataset, args.documents)
            if args.command == "audit-data":
                from cahokia.data.audit import audit_dataset

                print(json.dumps(audit_dataset(dataset), indent=2))
            else:
                if broad and args.command == "verify-data":
                    from cahokia.data.stream import read_parts

                    parts = read_parts(dataset)
                    print(json.dumps({"base": parts[0].manifest, "extensions": [
                        {"name": part.path.name, "manifest_sha256": part.digest, **part.manifest}
                        for part in parts[1:]
                    ]}, indent=2))
                else:
                    print(json.dumps(verify_dataset(dataset), indent=2))
        return
    try:
        result = storage_plan(
            home,
            Path(__file__).resolve().parents[2],
            int(args.cap_gib * GIB),
            int(args.floor_gib * GIB),
            int(args.peak_gib * GIB),
        )
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["fits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
