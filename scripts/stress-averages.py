"""Test whether the read-only language gains transfer to the frozen plain and structured tasks."""
import argparse
import json
import runpy
import statistics
import time
import uuid
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import DEPTHS
from cahokia.data.chat import control_ids
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.challenge import ANSWER_BUDGET, CONTEXT, V2_PROTOCOL, cases_v2
from cahokia.eval.depth_review import file_digest, fingerprint
from cahokia.eval.records import Answer, score
from cahokia.model.inference import generate
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.training.checkpoint import verify_generation


def run(args, allowance):
    home = artifact_home()
    private = home / "private"
    start = time.monotonic()
    deadline = start + min(allowance, 240) - 5
    guard = ResourceGuard(home)
    if not mx.metal.is_available():
        raise RuntimeError("requires Metal")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2 * GIB)
    # Reuse the exact frozen implementation without modifying its source digest.
    script = Path(__file__).with_name("stress-completions.py")
    original = runpy.run_path(str(script))
    builder = Path(__file__).with_name("check-averaging.py")
    rebuild = runpy.run_path(str(builder))["rebuild"]
    reference = json.loads(args.completions.read_text())
    tokenizer_file = home / "data/broad-v1/tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_file)
    stop = control_ids(tokenizer)["end_document"]
    deck = original["encode"](tokenizer)
    identity = json.loads((private / (original["PROTOCOL"] + ".json")).read_text())
    if (identity["fingerprint"] != fingerprint(deck) or identity["evaluator"] != file_digest(script)
            or identity["tokenizer"] != file_digest(tokenizer_file) or any(reference[k] != v for k, v in identity.items())):
        raise ValueError("completion deck mismatch")
    challenge = private / V2_PROTOCOL
    cases = list(cases_v2(tokenizer))
    manifest = file_digest(challenge / "manifest.json")
    if (manifest != "b730899ab564d895b718b0beec7d9720df030eeca0177f99f75eba5232fc71ff"
            or cases != list(map(json.loads, (challenge / "cases.jsonl").read_text().splitlines()))):
        raise ValueError("unverified v2 challenge")
    controls = json.loads(args.controls.read_text())
    checkpoints = controls["checkpoints"]
    for path, item in zip(args.pins, checkpoints, strict=True):
        state = verify_generation(path)
        if (item["checkpoint"] != file_digest(path / "complete.json") or item["update"] != state["update"]
                or state["tokenizer_sha256"] != identity["tokenizer"]):
            raise ValueError("checkpoint mismatch")
    last = str(checkpoints[-1]["update"])
    if reference["checkpoints"][last]["checkpoint"] != checkpoints[-1]["checkpoint"]:
        raise ValueError("different raw baseline")
    baseline = {int(k): v for k, v in reference["observations"][last].items()}
    if original["summarize"](baseline) != {int(k): v for k, v in reference["checkpoints"][last]["scores"].items()}:
        raise ValueError("baseline observations disagree")
    result = dict(checkpoints=checkpoints, deck=identity, manifest=manifest, evaluator=file_digest(Path(__file__)),
                  builder=file_digest(builder), controls=file_digest(args.controls), averages={})
    weights = [mx.load(str(p / "model.safetensors")) for p in args.pins]
    records = {}
    for name, members in (("early_pair", weights[:2]), ("late_pair", weights[2:]), ("four", weights)):
        model = rebuild(state["model"], members, "all_four")
        rows = {d: original["measure"](model, d, deck, stop, guard, deadline) for d in DEPTHS}
        structured = []
        for case in cases:
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() >= deadline:
                raise RuntimeError(reason or "resource or time limit")
            out = generate(model, tokenizer, case["prompt"], depth=2, max_new_tokens=ANSWER_BUDGET,
                           context_limit=CONTEXT)
            structured.append(dict(scores=score(out["response"], Answer(**case["gold"])), **out))
        records[name] = dict(rows=rows, structured=structured)
        counts = {k: sum(r["scores"][k] for r in structured) for k in ("exact", "decision", "format", "evidence")}
        repeats = [r["repeated_token_trigram_fraction"] for r in structured]
        entry = dict(scores=original["summarize"](rows), v2_standard=dict(
            n=len(cases), **counts, terminated=sum(r["terminated"] for r in structured),
            repetition=statistics.mean(repeats) if None not in repeats else None))
        if name != "early_pair":
            entry["minus_raw"] = original["summarize"](rows, baseline)
        result["averages"][name] = entry
        del model
    result.update(seconds=time.monotonic() - start, peak_bytes=mx.get_peak_memory())
    with (private / f"average-stress-{uuid.uuid4().hex}.json").open("x") as stream:
        json.dump(dict(result, observations=records), stream, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("completions", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("pins", nargs=4, type=Path)
    args = parser.parse_args()
    with compute_session("averaged-completion-pairs") as remaining:
        run(args, remaining)
