"""Record and compare outgoing and restored Standard validation at one boundary."""

import math

from cahokia.eval.depth_review import STANDARD_TOLERANCE, fingerprint
from cahokia.eval.language import language_documents, score_documents, summarize_language


def score_restart(model, dataset, *, context, documents, checkpoint, evaluator):
    selected = language_documents(dataset)[:documents]
    rows = list(score_documents(model, dataset, context=context, depth=2, documents=selected,
                                record_windows=True))
    for doc, row in zip(selected, rows, strict=True):
        row["document_id"] = fingerprint(["restart-standard-v1", doc.domain, doc.source_cursor])
    return {**summarize_language(rows), "restart_checkpoint_sha256": checkpoint,
            "restart_protocol": "restart-standard-v1", "restart_context": context,
            "restart_precision": "bfloat16", "restart_evaluator": evaluator,
            "restart_documents": rows}


def compare_restart(outgoing, restored):
    keys = ("update", "restart_checkpoint_sha256", "restart_protocol",
            "restart_context", "restart_precision", "restart_evaluator")
    for key in keys:
        if outgoing[key] != restored[key]:
            raise ValueError(f"restart validation differs in {key}")
    result = {"outgoing_event": outgoing["restart_event_id"],
              "restored_event": restored["restart_event_id"],
              "tolerance_nats_per_target": STANDARD_TOLERANCE}
    max_document = max_window = 0.0

    def delta(first, second):
        difference = (second["loss_nats"] - first["loss_nats"]) / first["targets"]
        return abs(difference) if math.isfinite(difference) else math.inf

    for first, second in zip(outgoing["restart_documents"], restored["restart_documents"], strict=True):
        doc = first["document_id"]
        if any(first[key] != second[key] for key in ("document_id", "domain", "targets", "utf8_bytes")):
            raise ValueError(f"restart validation differs in document {doc} identity or counts")
        max_document = max(max_document, delta(first, second))
        for a, b in zip(first["windows"], second["windows"], strict=True):
            location = f"document {doc}, window offset {a['offset']}"
            if any(a[key] != b[key] for key in ("offset", "targets", "token_sha256")):
                raise ValueError(f"restart validation changed tokens or boundaries in {location}")
            change = delta(a, b)
            max_window = max(max_window, change)
            if change > STANDARD_TOLERANCE:
                raise ValueError(f"restart validation diverged in {location}: {change:.8g} nats per target")
        if delta(first, second) > STANDARD_TOLERANCE:
            raise ValueError(f"restart validation diverged in document {doc}: {delta(first, second):.8g} nats per target")
    pooled = delta(outgoing, restored)
    if pooled > STANDARD_TOLERANCE:
        raise ValueError(f"restart validation diverged in pooled loss: {pooled:.8g} nats per target")
    return {**result, "max_window_delta": max_window, "max_document_delta": max_document,
            "pooled_delta": pooled}
