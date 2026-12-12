"""Paired, equal-target tests of sensitivity to coherent earlier text within trained context."""
import argparse
import json
import math
import random
import struct
import time
import uuid
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import DEPTHS
from cahokia.eval.depth_review import DOMAINS, PROTOCOL, file_digest, freeze_panel
from cahokia.model.inference import load_checkpoint, score_document_reference
from cahokia.runtime.resources import GIB, ResourceGuard


def history_inputs(dataset, documents):
    data = (dataset / "validation.uint16").read_bytes()
    for domain in DOMAINS:
        ids = sorted(key for key, doc in documents.items() if doc.domain == domain and doc.length >= 512)
        if len(ids) < 2:
            raise ValueError("need a distinct donor in each domain")
        for i, key in enumerate(ids):
            other = ids[(i + 1) % len(ids)]
            tokens = struct.unpack_from("<512H", data, 2 * documents[key].start)
            donor = struct.unpack_from("<416H", data, 2 * documents[other].start)
            yield key, domain, {"full": tokens[:480], "local": tokens[416:480],
                                "donor": donor + tokens[416:480]}, tokens[480:]


def estimates(rows):
    groups = [[row for row in rows if row["domain"] == domain] for domain in DOMAINS]
    rng = random.Random(3364)
    draws = [[row for group in groups for row in rng.choices(group, k=len(group))] for _ in range(4000)]
    result = {}
    for name in ("full", "local", "donor", "local_minus_full", "donor_minus_full"):
        def avg(items):
            return math.fsum(r[name] for r in items) / len(items)

        boot = sorted(avg(draw) for draw in draws)
        result[name] = dict(mean=avg(rows), interval=[boot[int(q * 3999)] for q in (.025, .975)],
                            positive=sum(r[name] > 0 for r in rows),
                            domains={group[0]["domain"]: avg(group) for group in groups})
    return result


def run(pins, allowance):
    start = time.monotonic()
    home = artifact_home()
    guard = ResourceGuard(home)
    base = home / "data/broad-v1"
    panel, documents = freeze_panel(base, home / f"private/language-depth/{PROTOCOL}.json")
    if panel["fingerprint"] != "88cc2a3684c8fc8f0b4570656c24319ca84bd4bdcf90c72b9ecd2febd4568914":
        raise ValueError("unexpected language panel")
    inputs = list(history_inputs(base, documents))
    result = dict(protocol="matched-history-v1", panel=panel["fingerprint"], evaluator=file_digest(Path(__file__)),
                  documents=len(inputs), targets=32 * len(inputs), scores={})
    saved = {}
    mx.set_cache_limit(2 * GIB)
    for pin in pins:
        model, _, state = load_checkpoint(pin, base / "tokenizer.json")
        update = state["update"]
        if saved and update <= max(saved):
            raise ValueError("expected distinct checkpoints in training order")
        saved[update] = defaultdict(list)
        summary = {"checkpoint": file_digest(pin / "complete.json")}
        for depth in DEPTHS:
            for identity, domain, prefixes, targets in inputs:
                _, reason = guard.sample(mx.get_active_memory())
                if reason or time.monotonic() - start >= allowance - 5 or mx.get_peak_memory() > 11 * GIB:
                    raise RuntimeError(reason or "history probe limit")
                losses = {key: score_document_reference(model, prefix, targets, depth=depth)["nats_per_target"]
                          for key, prefix in prefixes.items()}
                saved[update][depth].append(dict(document_id=identity, domain=domain, **losses,
                    local_minus_full=losses["local"] - losses["full"], donor_minus_full=losses["donor"] - losses["full"]))
            summary[depth] = estimates(saved[update][depth])
        result["scores"][update] = summary
        del model
    first, last = min(saved), max(saved)
    changes = {}
    for depth in DEPTHS:
        rows = []
        for a, b in zip(saved[first][depth], saved[last][depth], strict=True):
            if a["document_id"] != b["document_id"]:
                raise ValueError("history samples differ")
            rows.append({k: v - a[k] if k not in ("document_id", "domain") else v for k, v in b.items()})
        changes[depth] = estimates(rows)
    result.update(change=changes, elapsed_seconds=time.monotonic() - start)
    with (home / "private" / f"history-{uuid.uuid4().hex}.json").open("x") as stream:
        json.dump(saved, stream, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    args = parser.parse_args()
    with compute_session("history-probe") as remaining:
        run((args.earlier, args.later), min(300, remaining))
