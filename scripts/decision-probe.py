"""Score only the two decision labels on unchanged v2 prompts, independently of JSON generation."""
import argparse
import json
import math
import time
import uuid
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import DEPTHS
from cahokia.data.chat import control_ids, user_prompt_ids
from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import encode_text
from cahokia.eval.challenge import V2_PROTOCOL, V2_VARIANTS, cases_v2
from cahokia.model.inference import load_checkpoint, score_document_reference
from cahokia.runtime.resources import GIB, ResourceGuard


def edited_labels(rows):
    return {item["pair"]: item["gold"]["decision"] for item in rows if item["variant"] == "relevant_edit"}


def edited_log_odds(losses, edited):
    other, = losses.keys() - {edited}
    return losses[other] - losses[edited]


def run(generation, allowance):
    began = time.monotonic()
    home = artifact_home()
    guard = ResourceGuard(home)
    deck = home / "private" / V2_PROTOCOL
    manifest = deck / "manifest.json"
    if sha256_file(manifest) != "b730899ab564d895b718b0beec7d9720df030eeca0177f99f75eba5232fc71ff":
        raise ValueError("v2 manifest changed")
    info = json.loads(manifest.read_text())
    if sha256_file(deck / "cases.jsonl") != info["cases_sha256"]:
        raise ValueError("v2 deck changed")
    model, tokenizer, state = load_checkpoint(generation, home / "data/broad-v1/tokenizer.json")
    rows = [json.loads(line) for line in (deck / "cases.jsonl").read_text().splitlines()]
    if state["tokenizer_sha256"] != info["tokenizer_sha256"] or rows != list(cases_v2(tokenizer)):
        raise ValueError("v2 generator or tokenizer changed")
    end = control_ids(tokenizer)["end_turn"]
    labels = {label: [*encode_text(tokenizer, label), end] for label in ("accept", "reject")}
    output = home / "private" / f"decision-{state['update']}-{uuid.uuid4().hex}.json"
    header = dict(protocol="bare-decision-v1", manifest_sha256=sha256_file(manifest),
                  checkpoint_sha256=sha256_file(generation / "complete.json"), checkpoint_update=state["update"],
                  evaluator_sha256=sha256_file(Path(__file__)), label_lengths=[len(v) for v in labels.values()])
    margins = defaultdict(lambda: defaultdict(dict))
    edited = edited_labels(rows)
    for depth in DEPTHS:
        for item in rows:
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() - began > allowance - 2:
                raise RuntimeError(reason or "probe limit")
            prefix = user_prompt_ids(tokenizer, item["prompt"])
            losses = {label: score_document_reference(model, prefix, ids, depth=depth)["loss_nats"]
                      for label, ids in labels.items()}
            # Positive always favors the relevant edit, even on the original prompt.
            margins[depth][item["pair"]][item["variant"]] = edited_log_odds(losses, edited[item["pair"]])
    if any(len(group) != 24 or any(set(v) != set(V2_VARIANTS) or not all(map(math.isfinite, v.values()))
                                   for v in group.values()) for group in margins.values()):
        raise ValueError("incomplete decision results")
    with output.open("x") as f:
        json.dump(dict(header=header, margins=margins), f, allow_nan=False)
    print(json.dumps(dict(header, receipt=str(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", type=Path)
    args = parser.parse_args()
    with compute_session("development-decision-probe") as remaining:
        run(args.generation, min(180, remaining))
