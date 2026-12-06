"""Frozen stratified panels and paired same-weights language comparisons."""

import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict

from cahokia.config import DEPTHS
from cahokia.eval.language import evaluate_language, language_documents, score_documents, summarize_language

PROTOCOL = "paired-language-v1"
BOOTSTRAP_DRAWS = 4000
STANDARD_TOLERANCE = 1e-6  # nats per target
COMPARISONS = ((1, 2), (2, 3), (1, 3))
DOMAINS = ("educational", "encyclopedic", "code")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def freeze_panel(dataset, destination):
    documents = language_documents(dataset)
    hashes = {name: file_digest(dataset / name) for name in
              ("manifest.json", "validation.index", "validation.uint16", "tokenizer.json")}
    identifiers = [
        fingerprint([PROTOCOL, hashes["manifest.json"], doc.domain, doc.source_cursor])
        for doc in documents
    ]
    by_domain = defaultdict(list)
    for identity, doc in zip(identifiers, documents, strict=True):
        by_domain[doc.domain].append(identity)
    if set(by_domain) != set(DOMAINS) or any(len(ids) != 24 for ids in by_domain.values()):
        raise ValueError("paired depth review requires the original 24-document per-source holdout")
    selected = {identity for ids in by_domain.values() for identity in sorted(ids)[:4]}
    panel = {
        "protocol": PROTOCOL, "hashes": hashes, "subset": [identity for identity in identifiers if identity in selected],
        "full": identifiers,
    }
    panel["fingerprint"] = fingerprint(panel)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with destination.open("x") as output:
            print(json.dumps(panel, sort_keys=True, indent=2), file=output)
    except FileExistsError:
        if json.loads(destination.read_text()) != panel:
            raise ValueError("frozen language panel differs from the current holdout")
    return panel, dict(zip(identifiers, documents, strict=True))


def stratified_delta(groups):
    estimates = [entry for group in groups for entry in group]

    def effect(entries):
        return math.fsum(loss for loss, _ in entries) / (math.log(2) * sum(size for _, size in entries))

    rng = random.Random(1729)
    bootstrap = sorted(effect([group[rng.randrange(len(group))] for group in groups for _ in group])
                       for _ in range(BOOTSTRAP_DRAWS))
    return {"bits_per_byte_delta": effect(estimates),
            "documents": len(estimates),
            "fraction_improved": sum(loss < 0 for loss, _ in estimates) / len(estimates),
            "paired_bootstrap_95": [bootstrap[int((len(bootstrap) - 1) * q)] for q in (0.025, 0.975)]}


def compare_depths(by_depth):
    result = {}
    for lower, higher in COMPARISONS:
        groups = defaultdict(list)
        for baseline, alternative in zip(by_depth[lower], by_depth[higher], strict=True):
            keys = ("document_id", "domain", "targets", "utf8_bytes")
            if any(baseline[key] != alternative[key] for key in keys):
                raise ValueError("paired language rows have different documents or scored targets")
            groups[baseline["domain"]].append(
                (alternative["loss_nats"] - baseline["loss_nats"], baseline["utf8_bytes"])
            )
        result[f"{higher}-{lower}"] = {
            "corpus": stratified_delta(list(groups.values())),
            "by_domain": {domain: stratified_delta([rows]) for domain, rows in groups.items()},
        }
    return result


def evaluate_depths(model, dataset, panel_path, receipt, metadata, *, panel_name, context, verify_standard):
    panel, documents = freeze_panel(dataset, panel_path)
    ids = panel[panel_name]
    selected = [documents[identity] for identity in ids]
    by_depth = {}
    timing = {}
    expected = {domain: len(ids) // len(DOMAINS) for domain in DOMAINS}
    if Counter(doc.domain for doc in selected) != expected:
        raise ValueError("unbalanced frozen language panel")
    for depth in DEPTHS:
        start = time.monotonic()
        by_depth[depth] = [
            {"document_id": identity, "depth": depth, "context": context, **row}
            for identity, row in zip(ids, score_documents(model, dataset, context=context,
                                                         depth=depth, documents=selected), strict=True)
        ]
        timing[str(depth)] = time.monotonic() - start
    totals = {str(depth): summarize_language(rows) for depth, rows in by_depth.items()}
    verification = None
    if verify_standard:
        control = evaluate_language(model, dataset, context=context, depth=2, documents=len(selected),
                                    selection=selected)
        expected_standard = totals["2"]
        for baseline, measured in [(control, expected_standard), *(
            (control["by_domain"][domain], expected_standard["by_domain"][domain]) for domain in DOMAINS
        )]:
            if (any(baseline[key] != measured[key] for key in ("documents", "targets", "utf8_bytes"))
                    or abs(baseline["loss_nats_per_target"] - measured["loss_nats_per_target"]) > STANDARD_TOLERANCE):
                raise RuntimeError("Standard diverged from the routine language evaluator")
        verification = {"tolerance_nats_per_target": STANDARD_TOLERANCE,
                        "difference_nats_per_target": control["loss_nats_per_target"] - expected_standard["loss_nats_per_target"]}
    header = {**metadata, "protocol": PROTOCOL, "panel": panel_name,
              "panel_fingerprint": panel["fingerprint"], "context": context, "precision": "bfloat16",
              "document_count": len(ids), "bootstrap_draws": BOOTSTRAP_DRAWS,
              "uncertainty": "stratified document variation within one training run",
              "exploratory": panel_name == "subset"}
    deltas = compare_depths(by_depth)
    summary = {"by_depth": totals, "depth_differences": deltas, "depth_seconds": timing,
               "standard_verification": verification}
    receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with receipt.open("x") as output:
        print(json.dumps({"record": "header", **header}, sort_keys=True), file=output)
        for depth in DEPTHS:
            for row in by_depth[depth]:
                print(json.dumps({"record": "document", "checkpoint_sha256": metadata["checkpoint_sha256"],
                                  "applied_targets": metadata["applied_targets"], **row}, sort_keys=True), file=output)
        print(json.dumps({"record": "summary", **summary}, sort_keys=True), file=output)
    return {"receipt": str(receipt), **header, **summary}
