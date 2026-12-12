"""Compare verified full-panel receipts and rescore the separate frozen Python repositories."""
import argparse
import json
import math
import random
import time
import uuid
from pathlib import Path

import mlx.core as mx

from cahokia.campaign import artifact_home, compute_session
from cahokia.config import DEPTHS
from cahokia.eval.confirmation import frozen_panel
from cahokia.eval.depth_review import DOMAINS, PROTOCOL, file_digest, freeze_panel, stratified_delta
from cahokia.eval.language import language_documents, mixture_nll, score_documents, summarize_language
from cahokia.model.inference import load_checkpoint
from cahokia.runtime.resources import GIB, ResourceGuard


def repository_delta(pairs):
    # Match the historical confirmation estimator. The panel has one document per repository.
    ordered = sorted(((n / math.log(2), b) for n, b in pairs), key=lambda row: -row[1])
    rng = random.Random(10629)
    draws = [rng.choices(ordered, k=len(ordered)) for _ in range(4000)]

    def pooled(items):
        return math.fsum(d for d, _ in items) / sum(b for _, b in items)

    def equal(items):
        return math.fsum(d / b for d, b in items) / len(items)

    def interval(metric):
        values = sorted(metric(group) for group in draws)
        return [values[int((len(values) - 1) * q)] for q in (.025, .975)]

    return {"repositories": len(ordered), "improved": sum(d < 0 for d, _ in ordered),
            "worse": sum(d > 0 for d, _ in ordered), "pooled": pooled(ordered), "pooled_95": interval(pooled),
            "equal_repo": equal(ordered), "equal_repo_95": interval(equal)}


def paired(a, b, confirmation=False):
    groups = {key: [] for key in (("code",) if confirmation else DOMAINS)}
    for first, last in zip(a, b, strict=True):
        if any(first[k] != last[k] for k in ("document_id", "domain", "targets", "utf8_bytes")):
            raise ValueError("different paired units or denominators")
        groups[first["domain"]].append((last["loss_nats"] - first["loss_nats"], first["utf8_bytes"]))
    if confirmation:
        return repository_delta(groups["code"])
    strata = list(groups.values())
    return dict(pooled=stratified_delta(strata), equal_domain=stratified_delta(strata, equal_domains=True),
                **{name: stratified_delta([group]) for name, group in groups.items()})


def verified_rows(receipt, digest, panel, documents):
    with receipt.open() as handle:
        header = json.loads(next(handle))
        records = [json.loads(line) for line in handle]
    if (header["checkpoint_sha256"] != digest or header["panel_fingerprint"] != panel["fingerprint"]
            or header["protocol"] != PROTOCOL or header["panel"] != "full" or header["precision"] != "bfloat16"
            or header["context"] != 1024 or not records.pop()["standard_verification"]):
        raise ValueError("unverified language receipt")
    rows = {d: [] for d in DEPTHS}
    for row in records:
        doc = documents[row["document_id"]]
        if (row["record"] != "document" or row["checkpoint_sha256"] != digest or row["context"] != 1024
                or row["domain"] != doc.domain or row["targets"] != doc.length - 1
                or row["utf8_bytes"] != doc.utf8_bytes or not math.isfinite(row["loss_nats"])):
            raise ValueError("invalid document receipt")
        rows[row["depth"]].append(row)
    if any([r["document_id"] for r in group] != panel["full"] for group in rows.values()):
        raise ValueError("incorrect panel order or incomplete observations")
    return rows


def main(args, allowance):
    home = artifact_home()
    began = time.monotonic()
    guard = ResourceGuard(home)
    base = home / "data/broad-v1"
    receipt_root = home / "private/language-depth"
    panel, documents = freeze_panel(base, receipt_root / f"{PROTOCOL}.json")
    audit = json.loads(args.audit.read_text())
    root, meta = frozen_panel()
    confirm = language_documents(root)
    if (audit["confirmation_manifest_sha256"] != file_digest(root / "manifest.json")
            or audit["confirmation_repository_overlap"] or audit["original_repository_overlap"]
            or len({d["repo"] for d in meta["documents"]}) != len(confirm) or len(confirm) != 64
            or any(v for group in audit["domains"].values() for k, v in group.items()
                   if k.endswith(("_exact", "_near")))):
        raise ValueError("confirmation audit missing or overlap present")
    observations = {}
    mx.set_cache_limit(2 * GIB)
    for generation, receipt in args.pair:
        digest = file_digest(generation / "complete.json")
        full = verified_rows(receipt, digest, panel, documents)
        model, _, state = load_checkpoint(generation, base / "tokenizer.json")
        prefix = state["dataset_prefix_sha256"]
        if (state["tokenizer_sha256"] != meta["tokenizer_sha256"] or prefix != audit["corpus_prefix"][:len(prefix)]
                or (observations and state["update"] <= max(observations))):
            raise ValueError("tokenizer, corpus or checkpoint order mismatch")
        scores = {}
        for depth in DEPTHS:
            scores[depth] = []
            for doc, row in zip(confirm, score_documents(model, root, context=1024, depth=depth,
                                                         documents=confirm, check_loss=True), strict=True):
                _, reason = guard.sample(mx.get_active_memory())
                error = (row["loss_nats"] - row["reference_loss_nats"]) / row["targets"]
                if (reason or not math.isfinite(error) or abs(error) > 1e-4 or mx.get_peak_memory() > 11 * GIB
                        or time.monotonic() - began >= allowance - 30):
                    raise RuntimeError(reason or "independent loss check or resource limit")
                scores[depth].append(dict(row, document_id=doc.source_cursor))
        observations[state["update"]] = dict(checkpoint=digest, full=full, confirmation=scores,
                                             receipt_sha256=file_digest(receipt))
        del model
    path = home / "private" / f"comparison-{uuid.uuid4().hex}.json"
    with path.open("x") as f:
        json.dump(observations, f, allow_nan=False)
    output = dict(panel=panel["fingerprint"], confirmation=file_digest(root / "manifest.json"),
                  evaluator=file_digest(Path(__file__)), checkpoints={}, comparisons={})
    for update, values in observations.items():
        result = dict(checkpoint=values["checkpoint"], receipt_sha256=values["receipt_sha256"])
        for depth in DEPTHS:
            full = summarize_language(values["full"][depth])
            result[depth] = dict(pooled=full["bits_per_original_byte"], mixture_nll=mixture_nll(full),
                                 confirmation=summarize_language(values["confirmation"][depth])["bits_per_original_byte"])
        output["checkpoints"][update] = result
    for earlier, later in zip(list(observations), list(observations)[1:]):
        output["comparisons"][f"{later}_minus_{earlier}"] = {
            d: {key: paired(observations[earlier][key][d], observations[later][key][d], key == "confirmation")
                for key in ("full", "confirmation")} for d in DEPTHS}
    output["elapsed_seconds"] = time.monotonic() - began
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--pair", action="append", required=True, nargs=2, type=Path, metavar=("PIN", "RECEIPT"))
    args = parser.parse_args()
    if len(args.pair) < 2:
        parser.error("supply at least two chronological --pair arguments")
    with compute_session("paired-language-comparison") as remaining:
        main(args, min(600, remaining))
