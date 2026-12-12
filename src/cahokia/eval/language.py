"""Score reserved documents with deterministic, document-local context chunks."""

import hashlib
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


def reference_target_nll(logits, targets):
    import mlx.core as mx

    logits = logits.astype(mx.float32)
    chosen = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return mx.logsumexp(logits, axis=-1) - chosen


def score_documents(model, dataset, *, context, depth, documents, check_loss=False, forward_dtype=None,
                    record_windows=False):
    import mlx.core as mx

    forward = {} if forward_dtype is None else {"dtype": forward_dtype}
    with (dataset / "validation.uint16").open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ,
    ) as tokens:
        for document in documents:
            if (document.length < 2 or document.utf8_bytes < 1
                    or 2 * (document.start + document.length) > len(tokens)):
                raise ValueError("invalid held-out document bounds")
            loss = reference_loss = 0.0
            windows = []
            for cursor in range(0, document.length - 1, context):
                count = min(context, document.length - 1 - cursor)
                ids = struct.unpack_from(f"<{count + 1}H", tokens, 2 * (document.start + cursor))
                x = mx.array([ids[:-1]], dtype=mx.int32)
                y = mx.array([ids[1:]], dtype=mx.int32)
                logits = model(x, depth, **forward)
                fused = mx.sum(mx.fast.cross_entropy(logits, y))
                if check_loss:
                    reference = mx.sum(reference_target_nll(logits, y))
                    mx.eval(fused, reference)
                    reference_loss += reference.item()
                nll = fused.item()
                if not math.isfinite(nll):
                    raise ArithmeticError("nonfinite language validation loss")
                loss += nll
                if record_windows:
                    start = 2 * (document.start + cursor)
                    windows.append({"offset": cursor, "targets": count, "loss_nats": nll,
                                    "token_sha256": hashlib.sha256(tokens[start:start + 2 * (count + 1)]).hexdigest()})
            row = {"domain": document.domain, "targets": document.length - 1,
                   "utf8_bytes": document.utf8_bytes, "loss_nats": loss}
            if check_loss:
                row["reference_loss_nats"] = reference_loss
            if record_windows:
                row["windows"] = windows
            yield row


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


def mixture_nll(totals):
    weights = {"educational": 0.7, "encyclopedic": 0.2, "code": 0.1}
    domains = totals["by_domain"]
    if not weights.keys() <= domains.keys():
        return None
    return math.fsum(weight * domains[domain]["loss_nats_per_target"] for domain, weight in weights.items())
