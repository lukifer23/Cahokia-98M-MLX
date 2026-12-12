"""Partition forced v2 candidate losses, checking every total against the primary run."""

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import DEPTHS
from cahokia.data.chat import control_ids, user_prompt_ids
from cahokia.data.tokenizer import encode_text
from cahokia.eval.challenge import V2_PROTOCOL, VARIANTS, cases_v2
from cahokia.eval.depth_review import file_digest
from cahokia.eval.language import reference_target_nll
from cahokia.eval.records import Answer
from cahokia.model.inference import load_checkpoint
from cahokia.runtime.resources import GIB, ResourceGuard

FIELDS = ("first_amount", "computed", "evidence", "decision", "template", "end_turn")
DECK = "b730899ab564d895b718b0beec7d9720df030eeca0177f99f75eba5232fc71ff"


def candidate(tokenizer, gold):
    text = json.dumps(asdict(Answer(**gold)), separators=(",", ":"))
    ids = encode_text(tokenizer, text)
    parts = [tokenizer.decode([t], skip_special_tokens=False) for t in ids]
    if "".join(parts) != text or not text.isascii():
        raise ValueError("expected lossless ASCII token boundaries")
    amount = str(gold["computed"])
    start = text.index(amount, text.index('"facts":'))
    second = text.index(amount, text.index('"computed":'))
    spans = {"first_amount": (start, len(amount)), "computed": (second, len(amount))}
    for field, value in (("decision", gold["decision"]), ("evidence", gold["evidence"][0])):
        spans[field] = text.index(value), len(value)
    labels = []
    offset = 0
    for part in parts:
        end = offset + len(part)
        hits = [k for k, (a, n) in spans.items() if offset < a + n and end > a]
        if len(hits) > 1:
            raise ValueError("token overlaps multiple fields")
        labels.append(hits[0] if hits else "template")
        offset = end
    labels.append("end_turn")
    if set(labels) != set(FIELDS):
        raise ValueError("missing answer field")
    return [*ids, control_ids(tokenizer)["end_turn"]], labels


def measure(model, prefix, tokens, labels, depth, expected):
    states = model.hidden(mx.array([[*prefix, *tokens[:-1]]], dtype=mx.int32), depth)
    logits = model.logits(states[:, -len(tokens):])
    losses = reference_target_nll(logits, mx.array([tokens], dtype=mx.int32))[0].tolist()
    error = abs(math.fsum(losses) - expected["loss_nats"]) / len(tokens)
    if not math.isfinite(error) or error > 1e-5 or expected["targets"] != len(tokens):
        raise ValueError("primary receipt mismatch")
    result = Counter()
    for field, loss in zip(labels, losses, strict=True):
        result[field] += loss
    return result, error


def evaluate(pin, receipt, guard, deadline):
    with receipt.open() as stream:
        header = json.loads(next(stream))
        lines = [json.loads(line) for line in stream]
    if (header["checkpoint_sha256"] != file_digest(pin / "complete.json") or header["manifest_sha256"] != DECK
            or header["protocol"] != V2_PROTOCOL or lines.pop()["record"] != "summary"):
        raise ValueError("unexpected checkpoint or deck")
    primary = {(r["depth"], r["pair"], r["variant"]): r for r in lines if r["record"] == "candidate"}
    if len(primary) != 216 or len(lines) != 504:
        raise ValueError("incomplete primary evaluation")
    model, tokenizer, state = load_checkpoint(pin, artifact_home() / "data/broad-v1/tokenizer.json")
    deck = artifact_home() / "private" / V2_PROTOCOL
    if file_digest(deck / "manifest.json") != DECK or state["update"] != header["checkpoint_update"]:
        raise ValueError("incompatible metadata")
    cases = list(cases_v2(tokenizer))
    if cases != list(map(json.loads, (deck / "cases.jsonl").read_text().splitlines())):
        raise ValueError("different case generator")
    groups = defaultdict(dict)
    for row in cases:
        groups[row["pair"]][row["variant"]] = row
    maximum = 0
    values = defaultdict(dict)
    for depth in DEPTHS:
        for pair, group in sorted(groups.items()):
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() >= deadline:
                raise RuntimeError(reason or "component probe limit")
            answers = {v: candidate(tokenizer, group[v]["gold"]) for v in ("original", "relevant_edit")}
            losses = {}
            for v in VARIANTS:
                prefix = user_prompt_ids(tokenizer, group[v]["prompt"])
                for a, (tokens, labels) in answers.items():
                    expected = primary[depth, pair, v]["nll"][a]
                    losses[v, a], error = measure(model, prefix, tokens, labels, depth, expected)
                    maximum = max(maximum, error)
            def margin(v, field):
                return losses[v, "original"][field] - losses[v, "relevant_edit"][field]
            values[depth][pair] = {
                f: (losses["original", "original"][f], margin("relevant_edit", f) - margin("irrelevant_edit", f))
                for f in FIELDS}
    return dict(update=state["update"], checkpoint=header["checkpoint_sha256"], receipt=file_digest(receipt),
                max_error_per_target=maximum), values


def summarize(groups, draws, baseline=None):
    result = {}
    for depth, pairs in groups.items():
        order = [f"{domain}-{n:02d}" for domain in ("auction", "inventory") for n in range(12)]
        if sorted(pairs) != order:
            raise ValueError("unexpected scenarios")
        metrics = {}
        for field in FIELDS:
            for j, name in enumerate(("original_loss", "edit_contrast")):
                values = [pairs[p][field][j] - (baseline[depth][p][field][j] if baseline else 0.) for p in order]
                boot = sorted(sum(values[i] for i in draw) / len(draw) for draw in draws)
                metrics[field + "_" + name] = dict(mean=statistics.mean(values),
                                                   interval=[boot[int(q * 3999)] for q in (.025, .975)])
        result[depth] = metrics
    return result


def run(args, remaining):
    began = time.monotonic()
    guard = ResourceGuard(artifact_home())
    deadline = began + min(remaining, 120) - 5
    (a, first), (b, last) = [evaluate(*pair, guard, deadline) for pair in (args.day_one, args.later)]
    if a["update"] != 65292 or b["update"] <= a["update"]:
        raise ValueError("expected day one followed by a later checkpoint")
    rng = random.Random(819271)
    draws = [rng.choices(range(12), k=12) + rng.choices(range(12, 24), k=12) for _ in range(4000)]
    result = dict(earlier=a, later=b, evaluator=file_digest(Path(__file__)), manifest=DECK,
                  day_one=summarize(first, draws), followup=summarize(last, draws), change=summarize(last, draws, first))
    print(json.dumps(dict(result, seconds=time.monotonic() - began), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("day_one", "later"):
        parser.add_argument(name, type=Path, nargs=2, metavar=("PIN", "V2_RECEIPT"))
    args = parser.parse_args()
    with compute_session("development-components") as remaining:
        run(args, remaining)
