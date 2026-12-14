"""Bind III releases to their executable dependencies and exact frozen data."""

from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
import subprocess

from .artifacts import check, sha, sign
from .config import fingerprint
from .state import RUN

PACKAGE = Path(__file__).resolve().parent
CHECKOUT = PACKAGE.parents[2]
DEPENDENCIES = (
    "__init__.py",
    "campaign.py",
    "cli.py",
    "config.py",
    "compute/__init__.py",
    "compute/program.py",
    "compute/program.wat",
    "compute/decimal.py",
    "compute/integers.py",
    "data/__init__.py",
    "data/chat.py",
    "data/events.py",
    "data/mixture.py",
    "data/tokenizer.py",
    "data/fineweb.py",
    "model/__init__.py",
    "model/delta.py",
    "optim/__init__.py",
    "runtime/resources.py",
    "training/__init__.py",
    "training/checkpoint.py",
    "training/milestones.py",
)


def sources():
    files = [
        *PACKAGE.glob("*.py"),
        *(PACKAGE.parent / name for name in DEPENDENCIES),
        CHECKOUT / "pyproject.toml",
        CHECKOUT / "uv.lock",
    ]
    return {p.relative_to(CHECKOUT).as_posix(): sha(p) for p in sorted(files)}


def packages():
    out = {"python": platform.python_version()}
    for lib in ("mlx", "tokenizers", "wasmtime", "pyarrow"):
        try:
            out[lib] = version(lib)
        except PackageNotFoundError:
            out[lib] = None
    return out


def clean_revision():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(CHECKOUT), *args], text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("III needs a clean source checkout")
    git("ls-files", "--error-unmatch", "--", *sources())
    return git("rev-parse", "HEAD")


def lineage(config, data_name, corpus, targets):
    if (
        type(targets) is not int
        or not 100 * config.training.text_targets <= targets <= corpus.targets
        or targets % config.training.text_targets
    ):
        raise ValueError("need a bounded integral text plan with room for all stage gates")
    meta = corpus.meta
    if not meta["inflation_gate"] or min(meta["dev_groups"].values()) < 24:
        raise ValueError("token inflation or independent group gate failed")
    return sign(
        dict(
            version="iii-run-v1",
            name=RUN,
            config=config.identity,
            source=sources(),
            environment=packages(),
            data_name=data_name,
            data=corpus.receipt["identity"],
            tokenizer=corpus.receipt["files"]["tokenizer.json"],
            targets=targets,
        )
    )


def validate_run(config, run):
    check(run)
    if (
        run["version"] != "iii-run-v1"
        or run["name"] != RUN
        or run["config"] != config.identity
        or run["source"] != sources()
        or run["environment"] != packages()
    ):
        raise ValueError("unqualified III release, environment or configuration")
    return run


def binding(run, snapshot):
    return dict(
        run=run["identity"],
        data=run["data"],
        tokenizer=run["tokenizer"],
        config=run["config"],
        evaluator=fingerprint([run["source"], run["environment"]]),
        checkpoint=snapshot["identity"],
        update=snapshot["update"],
        stage=snapshot["progress"]["cursor"]["stage"],
        previous=(
            snapshot["progress"]["advances"][-1]["review"]
            if snapshot["progress"]["advances"]
            else None
        ),
        model=snapshot["tensors"]["model"],
    )
