"""Score reserved documents with deterministic, document-local context chunks."""

import json
import math
import mmap
import struct
from collections import defaultdict
from dataclasses import dataclass

INDEX_RECORD = struct.Struct("<QQQI")


@dataclass(frozen=True)
class LanguageDocument:
    start: int
    length: int
    source_cursor: int
    utf8_bytes: int
    domain: str


def language_documents(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    source_names = [manifest.get("source", {}).get("domain", "unclassified")]
    source_names.extend(source["domain"] for source in manifest.get("sources", ()))
    index = (dataset / "validation.index").read_bytes()
    return [
        LanguageDocument(start, length, cursor, byte_count, source_names[cursor >> 56])
        for start, length, cursor, byte_count in INDEX_RECORD.iter_unpack(index)
    ]


def score_documents(model, dataset, *, context, depth, documents):
    import mlx.core as mx

    with (dataset / "validation.uint16").open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ,
    ) as tokens:
        for document in documents:
            if (document.length < 2 or document.utf8_bytes < 1
                    or 2 * (document.start + document.length) > len(tokens)):
                raise ValueError("invalid held-out document bounds")
            loss = 0.0
            for cursor in range(0, document.length - 1, context):
                count = min(context, document.length - 1 - cursor)
                ids = struct.unpack_from(f"<{count + 1}H", tokens, 2 * (document.start + cursor))
                x = mx.array([ids[:-1]], dtype=mx.int32)
                y = mx.array([ids[1:]], dtype=mx.int32)
                loss += mx.sum(mx.fast.cross_entropy(model(x, depth), y)).item()
            yield {"domain": document.domain, "targets": document.length - 1,
                   "utf8_bytes": document.utf8_bytes, "loss_nats": loss}


def language_metrics(rows):
    count = targets = byte_count = 0
    total = 0.0
    for row in rows:
        count += 1
        targets += row["targets"]
        byte_count += row["utf8_bytes"]
        total += row["loss_nats"]
    if not count or not targets or not byte_count:
        raise ValueError("held-out corpus contained no scored documents")
    mean = total / targets
    return {"documents": count, "targets": targets, "utf8_bytes": byte_count, "loss_nats": total,
            "loss_nats_per_target": mean, "perplexity": math.exp(mean),
            "bits_per_original_byte": total / math.log(2) / byte_count}


def summarize_language(rows):
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row)
    return {**language_metrics(rows),
            "by_domain": {domain: language_metrics(group) for domain, group in by_domain.items()}}


def evaluate_language(model, dataset, *, context, depth, documents, selection=None):
    """Score complete reserved documents, with no attention across document boundaries."""
    selected = language_documents(dataset)[:documents] if selection is None else selection
    return summarize_language(list(score_documents(model, dataset, context=context, depth=depth, documents=selected)))
