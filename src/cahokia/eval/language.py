import json
import math
import mmap
import struct

import mlx.core as mx

INDEX_RECORD = struct.Struct("<QQQI")


def evaluate_language(model, dataset, *, context, depth, documents):
    """Score complete reserved documents, with no attention across document boundaries."""
    manifest = json.loads((dataset / "manifest.json").read_text())
    source_names = [manifest.get("source", {}).get("domain", "unclassified")]
    source_names.extend(source["domain"] for source in manifest.get("sources", ()))
    by_domain = {}
    loss_sum = 0.0
    targets = source_bytes = examples = 0
    with (dataset / "validation.index").open("rb") as index, (
        dataset / "validation.uint16"
    ).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as tokens:
        for _ in range(documents):
            record = index.read(INDEX_RECORD.size)
            if not record:
                break
            start, length, cursor_word, byte_count = INDEX_RECORD.unpack(record)
            domain = source_names[cursor_word >> 56]
            local = by_domain.setdefault(domain, [0.0, 0, 0])
            local[1] += length - 1
            local[2] += byte_count
            if length < 2 or 2 * (start + length) > len(tokens):
                raise ValueError("invalid held-out document bounds")
            for cursor in range(0, length - 1, context):
                count = min(context, length - 1 - cursor)
                ids = struct.unpack_from(f"<{count + 1}H", tokens, 2 * (start + cursor))
                x = mx.array([ids[:-1]], dtype=mx.int32)
                y = mx.array([ids[1:]], dtype=mx.int32)
                chunk_loss = mx.sum(mx.fast.cross_entropy(model(x, depth), y)).item()
                loss_sum += chunk_loss
                local[0] += chunk_loss
                targets += count
            source_bytes += byte_count
            examples += 1
    if not examples:
        raise ValueError("held-out corpus contained no documents")
    return {
        "documents": examples, "targets": targets, "utf8_bytes": source_bytes,
        "loss_nats_per_target": loss_sum / targets,
        "perplexity": math.exp(loss_sum / targets),
        "bits_per_original_byte": loss_sum / math.log(2) / source_bytes,
        "by_domain": {
            name: {"targets": count, "utf8_bytes": byte_count, "loss_nats_per_target": loss / count,
                   "perplexity": math.exp(loss / count),
                   "bits_per_original_byte": loss / math.log(2) / byte_count}
            for name, (loss, count, byte_count) in by_domain.items()
        },
    }
