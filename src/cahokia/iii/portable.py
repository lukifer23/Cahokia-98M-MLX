"""Self-contained III weight bundle and a bounded, one-request local demonstration."""

from dataclasses import asdict
from importlib.resources import files
import shutil
from time import monotonic

from cahokia.compute.program import DIGEST, FUEL
from cahokia.compute.decimal import DecimalEngine
from cahokia.campaign import compute_session

from .accounting import admit_time, exclusive
from .admission import run_path
from .artifacts import SHA, publication, seal, verify, write_json, read_json, sha, root, check
from .config import Config, fingerprint
from .limits import Limits
from .provenance import packages, sources
from .snapshots import FILES, inspect_tensors, weights, tensor_digest
from .tokenizer import PRODUCTION, POLICY, load

FORMAT = "iii-mlx-inference-v1"
MEMBERS = {FILES[0], PRODUCTION, "config.json", "program.wat"}


def inference_release():
    files = sources()
    paths = ("config", "tokenizer", "model", "reader", "execution", "inference", "portable")
    bound = {
        name: value
        for name, value in files.items()
        if "/iii/" not in name or name.rsplit("/", 1)[-1][:-3] in paths
    }
    return fingerprint(dict(source=bound, environment=packages()))


def export_bundle(destination, config, data, source, state):
    """Copy weights, never hard-link an editable export into recovery storage."""
    with publication(destination) as stage:
        shutil.copyfile(source / FILES[0], stage / FILES[0])
        shutil.copyfile(data.path / PRODUCTION, stage / PRODUCTION)
        (stage / "program.wat").write_bytes(
            files("cahokia.compute").joinpath("program.wat").read_bytes()
        )
        write_json(stage / "config.json", asdict(config))
        digest, _ = inspect_tensors(stage / FILES[0], weights(config.model))
        if (
            digest != state["tensors"]["model"]
            or sha(stage / "program.wat") != DIGEST
            or sha(stage / PRODUCTION) != data.receipt["files"][PRODUCTION]
        ):
            raise ValueError("bundle does not reproduce the checkpoint")
        receipt = seal(
            stage,
            FORMAT,
            dict(
                model=digest,
                config=config.identity,
                tokenizer=POLICY,
                program=DIGEST,
                fuel=FUEL,
                checkpoint=state["identity"],
                lineage=state["lineage"],
                applied_update=state["update"],
                parameters=config.model.summary()["parameters"],
                implementation=inference_release(),
                training="research" if state["update"] else "untrained",
                generation="greedy-single-call-v1",
            ),
        )
    return receipt


def inspect_bundle(path, expected):
    if not isinstance(expected, str) or not SHA.fullmatch(expected):
        raise ValueError("expected approved bundle SHA-256")
    receipt = verify(path, FORMAT, expected)
    meta = receipt["meta"]
    c = Config.parse(read_json(path / "config.json"))
    if (
        set(receipt["files"]) != MEMBERS
        or receipt["files"]["program.wat"] != DIGEST
        or meta["program"] != DIGEST
        or meta["fuel"] != FUEL
        or meta["tokenizer"] != POLICY
        or meta["implementation"] != inference_release()
        or meta["generation"] != "greedy-single-call-v1"
        or meta["config"] != c.identity
        or meta["parameters"] != c.model.summary()["parameters"]
        or inspect_tensors(path / FILES[0], weights(c.model))[0] != meta["model"]
    ):
        raise ValueError("invalid inference bundle")
    return c, load(path / PRODUCTION), meta


def load_bundle(path, expected):
    from .model import CahokiaIII

    c, tokenizer, meta = inspect_bundle(path, expected)
    model = CahokiaIII(c)
    model.load_weights(str(path / FILES[0]), strict=True)
    if tensor_digest(model.trainable_parameters()) != meta["model"]:
        raise ArithmeticError("inference weight mismatch")
    model.eval()
    return model, tokenizer, meta


def demo(name, identity, prompt, *, seconds, depth, limit, clock):
    """Explicit operator invocation after export. No prompt or answer is logged."""
    from .inference import generate
    from .device import activate, check_memory

    path = root("exports", name)
    if not isinstance(identity, str) or not SHA.fullmatch(identity):
        raise ValueError("expected approved bundle SHA-256")
    check(read_json(path / "manifest.json"), identity)
    clock.features()
    budget = admit_time("demo", seconds)
    begin = monotonic()
    receipt = {}
    with (
        exclusive(run_path() / "run.lock"),
        compute_session("iii-demo", receipt=receipt) as remaining,
    ):
        if receipt["ledger_row_id"] != budget["tail"] + 1 or remaining < seconds:
            raise RuntimeError("campaign moved before inference")
        limits = Limits(begin + seconds)
        limits.check()
        activate()
        model, tokenizer, meta = load_bundle(path, identity)
        response = generate(
            model,
            tokenizer,
            DecimalEngine(),
            prompt,
            depth=depth,
            clock=clock,
            limit=limit,
            guard=lambda: check_memory(limits),
        )
        check_memory(limits)
        return dict(
            checkpoint=meta["checkpoint"],
            update=meta["applied_update"],
            depth=depth,
            clock=asdict(clock),
            result=asdict(response),
            ledger=receipt["ledger_row_id"],
        )
