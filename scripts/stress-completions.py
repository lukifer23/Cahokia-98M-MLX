"""Matched single-token competence checks on unmodified document prefixes."""

import argparse
import json
import math
import random
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import DEPTHS
from cahokia.data.chat import control_ids
from cahokia.data.tokenizer import CONTROLS, load_tokenizer
from cahokia.eval.depth_review import file_digest, fingerprint
from cahokia.model.inference import document_prefix_ids, load_checkpoint, score_document_reference
from cahokia.runtime.resources import GIB, ResourceGuard

NOUNS = """book car chair lamp door table ship window train ticket desk house tree shoe bell pencil
cat dog bird horse teacher doctor student farmer driver worker singer artist player banker friend child""".split()
PROTOCOL = "single-token-pairs-v1"


def examples():
    rng = random.Random(90668)
    for i, key in enumerate(NOUNS):
        other = NOUNS[(i + 9) % len(NOUNS)]
        plural = "children" if key == "child" else key + "s"
        modifier = " near the " + (other if i % 2 else "children" if other == "child" else other + "s")
        for label, suffix in (("agreement", ""), ("attractor", modifier)):
            yield label, [f"The {word}{suffix}" for word in (key, plural)], [" is", " are"]
        a, b = rng.sample(range(1, 10), 2)
        answers = [f" {a}", f" {b}"]
        sequence = " ".join(map(str, rng.sample(range(10, 99), 5)))
        yield "copy", [f"{sequence} {v}\n{sequence}" for v in (a, b)], answers
        facts = f"The number for the {key} is {a}. The number for the {other} is {b}. "
        filler = "Other numbers: " + ", ".join(str(rng.randrange(10, 100)) for _ in range(128)) + ". "
        for label, gap in (("lookup", ""), ("distant", filler)):
            yield label, [facts + gap + f"The number for the {x} is" for x in (key, other)], answers
        yield "binding", [f"{key} = {a}\n{other} = {b}\nassert {x} ==" for x in (key, other)], answers
        yield "branch", [f"{key} = {a} if {flag} else {b}\nassert {key} ==" for flag in (True, False)], answers
    for a in range(1, 9):
        terms = list(range(1, 10 - a))
        rng.shuffle(terms)
        for b, c in zip(terms[::2], terms[1::2]):
            yield "addition", [f"{a} + {x} =" for x in (b, c)], [f" {a + x}" for x in (b, c)]


def encode(tokenizer):
    groups = defaultdict(list)
    seen = set()
    for family, prompts, completions in examples():
        prefixes = [document_prefix_ids(tokenizer, p) for p in prompts]
        choices = [tokenizer.encode(c, add_special_tokens=False).ids for c in completions]
        if len(set(completions)) != 2 or any(len(c) != 1 or c[0] < len(CONTROLS) for c in choices):
            raise ValueError("unequal token conditions")
        for text, prefix in zip(prompts, prefixes, strict=True):
            if tuple(prefix) in seen or len(prefix) >= 1024:
                raise ValueError("duplicate or overlength example")
            seen.add(tuple(prefix))
            for suffix, token in zip(completions, choices, strict=True):
                if document_prefix_ids(tokenizer, text + suffix) != prefix + token:
                    raise ValueError("token boundary changed")
        groups[family].append((prefixes, [c[0] for c in choices]))
    if len(groups) != 8 or any(len(g) != (16 if k == "addition" else 32) for k, g in groups.items()):
        raise ValueError("incomplete test")
    return groups


def predict(model, depth, prefix, choices, stop, check):
    logits = model(mx.array([prefix], dtype=mx.int32), depth, last_only=True)[0, 0].astype(mx.float32)
    eligible = mx.arange(logits.size)
    allowed = (eligible >= len(CONTROLS)) | (eligible == stop)
    best = mx.argmax(mx.where(allowed, logits, -mx.inf))
    margin = logits[choices[0]] - logits[choices[1]]
    finite = mx.all(mx.isfinite(logits))
    mx.eval(best, margin, finite)
    if not finite.item():
        raise ValueError("nonfinite logits")
    if check:
        nll = [score_document_reference(model, prefix, [c], depth=depth)["loss_nats"] for c in choices]
        if abs(nll[1] - nll[0] - margin.item()) > 1e-5:
            raise ValueError("last-only and independent forced margins disagree")
    return margin.item(), best.item()


def measure(model, depth, deck, stop, guard, deadline):
    result = defaultdict(list)
    for name, group in deck.items():
        for i, (prefixes, choices) in enumerate(group):
            _, reason = guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory() > 11 * GIB or time.monotonic() > deadline:
                raise RuntimeError(reason or "completion stress limit")
            (x, u), (y, v) = [predict(model, depth, p, choices, stop, i == 0) for p in prefixes]
            result[name].append(dict(both=int(x > 0 > y), reversed=int(x < 0 < y),
                                     correct=(int(x > 0) + int(y < 0)) / 2, ties=(int(x == 0) + int(y == 0)) / 2,
                                     top1=(int(u == choices[0]) + int(v == choices[1])) / 2,
                                     contrast=x - y, follows_first=(int(x > 0) + int(y > 0)) / 2))
    return result


def summarize(observations, baseline=None):
    result = {}
    for depth, groups in observations.items():
        result[depth] = {}
        for family, rows in groups.items():
            n = len(rows)
            rng = random.Random(90668)
            draws = [rng.choices(range(n), k=n) for _ in range(4000)]
            metrics = dict(pairs=n)
            for name in rows[0]:
                values = [r[name] - (baseline[depth][family][i][name] if baseline else 0) for i, r in enumerate(rows)]
                metrics[name] = statistics.mean(values)
                if name in ("both", "contrast"):
                    boot = sorted(math.fsum(values[i] for i in sample) / n for sample in draws)
                    metrics[name + "_95"] = [boot[int(q * 3999)] for q in (.025, .975)]
            result[depth][family] = metrics
    return result


def run(args, deck, identity, remaining):
    start = time.monotonic()
    guard = ResourceGuard(artifact_home())
    receipts, summaries, changes = {}, {}, {}
    for pin in args.pins:
        model, tokenizer, state = load_checkpoint(pin, artifact_home() / "data/broad-v1/tokenizer.json")
        update = state["update"]
        if receipts and update <= max(receipts):
            raise ValueError("expected chronological pins")
        stop = control_ids(tokenizer)["end_document"]
        rows = {depth: measure(model, depth, deck, stop, guard, start + min(remaining, 180) - 10) for depth in DEPTHS}
        del model
        summaries[update] = dict(checkpoint=file_digest(pin / "complete.json"), scores=summarize(rows))
        if receipts:
            previous = max(receipts)
            changes[f"{update}_minus_{previous}"] = summarize(rows, receipts[previous])
        receipts[update] = rows
    result = dict(**identity, checkpoints=summaries, changes=changes, seconds=time.monotonic() - start)
    with (artifact_home() / "private" / f"completion-{uuid.uuid4().hex}.json").open("x") as f:
        json.dump(dict(result, observations=receipts), f, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pins", nargs="*", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    home = artifact_home()
    tokenizer = home / "data/broad-v1/tokenizer.json"
    deck = encode(load_tokenizer(tokenizer))
    path = home / "private" / (PROTOCOL + ".json")
    identity = dict(protocol=PROTOCOL, fingerprint=fingerprint(deck), tokenizer=file_digest(tokenizer),
                    evaluator=file_digest(Path(__file__)))
    if args.freeze and not args.pins:
        with path.open("x") as f:
            json.dump(identity, f)
        print(json.dumps(identity))
        return
    if args.freeze or len(args.pins) < 2:
        parser.error("use --freeze alone, then supply chronological checkpoints")
    if identity != json.loads(path.read_text()):
        raise ValueError("frozen stress test changed")
    with compute_session("completion-pairs") as remaining:
        run(args, deck, identity, remaining)


if __name__ == "__main__":
    main()
