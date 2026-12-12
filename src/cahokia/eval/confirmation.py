"""Load and verify the local independent Python evaluation panel."""
import json
import math
import random

from cahokia.campaign import artifact_home
from cahokia.data.fineweb import sha256_file
from cahokia.eval.depth_review import DOMAINS, stratified_delta

CONFIRMATION = "11b421720693cf2136c16099d05252c74e68e6aaf9799a1bb227d4f87bb1d9d8"


def frozen_panel():
    root = artifact_home() / "runs/code-review-10629/confirmation"
    path = root / "manifest.json"
    if sha256_file(path) != CONFIRMATION:
        raise ValueError("confirmation manifest changed")
    info = json.loads(path.read_text())
    for suffix, key in (("uint16", "tokens_sha256"), ("index", "index_sha256")):
        if sha256_file(root / f"validation.{suffix}") != info[key]:
            raise ValueError("confirmation data changed")
    return root, info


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
