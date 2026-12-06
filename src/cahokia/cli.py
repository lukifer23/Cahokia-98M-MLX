import argparse
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

from cahokia.campaign import artifact_home, compute_session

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
    project_bytes = sum(
        path.lstat().st_blocks * 512 for path in home.rglob("*") if not path.is_dir()
    )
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
    storage = commands.add_parser("storage", help="dry-run disk admission")
    storage.add_argument("--peak-gib", type=float, required=True, help="additional peak allocation")
    storage.add_argument("--cap-gib", type=float, default=20)
    storage.add_argument("--floor-gib", type=float, default=15)
    prepare = commands.add_parser("prepare-fineweb", help="prepare the pinned FineWeb-Edu qualification sample")
    prepare.add_argument("--documents", type=int, default=4096)
    commands.add_parser("verify-data", help="verify the local FineWeb-Edu qualification artifacts")
    qualify = commands.add_parser("qualify", help="run a bounded full-model optimizer pilot")
    qualify.add_argument("--recipe", choices=("hybrid", "adamw"), default="hybrid")
    qualify.add_argument("--context", choices=(512, 1024, 2048, 4096, 8192), type=int, default=512)
    qualify.add_argument("--steps", type=int, default=10)
    qualify.add_argument("--accumulation", type=int, default=1)
    qualify.add_argument("--ns-steps", choices=(3, 5), type=int, default=5)
    qualify.add_argument("--repeat", action="store_true", help="overfit the first effective batch")
    qualify.add_argument("--checkpoint-run", help="write recovery state under this local run name")
    qualify.add_argument("--resume", action="store_true", help="resume the named qualification run")
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect_host(), indent=2))
        return
    home = artifact_home()
    if args.command == "qualify":
        from cahokia.training import qualify

        if not 1 <= args.steps <= 100 or not 1 <= args.accumulation <= 8:
            parser.error("qualification allows 1–100 updates and 1–8 accumulation steps")
        if args.resume and not args.checkpoint_run:
            parser.error("--resume requires --checkpoint-run")
        checkpoint_root = None
        if args.checkpoint_run:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.checkpoint_run):
                parser.error("invalid checkpoint run name")
            checkpoint_root = home / "checkpoints" / args.checkpoint_run
        dataset = home / "data" / "fineweb-qualification-v1"
        with compute_session("optimizer-qualification") as remaining:
            if checkpoint_root is not None:
                plan = storage_plan(home, Path(__file__).resolve().parents[2], 20 * GIB, 15 * GIB, 2 * GIB)
                if not plan["fits"]:
                    parser.error("checkpoint write exceeds the storage budget")
            report = qualify(
                dataset, home / "runs" / "qualification", recipe=args.recipe, context=args.context,
                steps=args.steps, accumulation=args.accumulation, repeat=args.repeat,
                ns_steps=args.ns_steps, time_budget=min(900, remaining),
                checkpoint_root=checkpoint_root, resume=args.resume,
            )
        print(report)
        return
    if args.command in {"prepare-fineweb", "verify-data"}:
        from cahokia.data.fineweb import prepare_fineweb, verify_dataset

        dataset = home / "data" / "fineweb-qualification-v1"
        with compute_session("data-qualification"):
            if args.command == "prepare-fineweb":
                plan = storage_plan(home, Path(__file__).resolve().parents[2], 20 * GIB, 15 * GIB, GIB)
                if not plan["fits"]:
                    parser.error("qualification corpus exceeds the storage budget")
                prepare_fineweb(dataset, args.documents)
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
