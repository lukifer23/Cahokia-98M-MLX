"""Evaluate the prospective ten-event return check from the surviving broad-first trajectory."""

import json
import math
import statistics

from cahokia.eval.language import mixture_nll
from cahokia.runtime.report import json_lines, summarize
from cahokia.runtime.supervisor import run_path

BOUNDARY = 89333
REFERENCE = (75071, 76470, 77871, 79266, 80640, 82013, 83387, 84759, 86134, 87625)
DENOMINATORS = {"educational": (24, 26119, 112135), "encyclopedic": (24, 158150, 624278),
                "code": (24, 76390, 281388), "pooled": (72, 260659, 1017801)}
MANIFEST = "8577ca24855870d000bd334088787302b8d5af7cc1af2dad8b06700dba58a101"


def select(events):
    found = {}
    for event in events:
        update = event["update"]
        if event["evaluation"] != "periodic" or update < REFERENCE[0]:
            continue
        if update in found and found[update] != event:
            raise ValueError("conflicting periodic events")
        found[update] = event
    if tuple(k for k in found if k <= BOUNDARY) != REFERENCE or sorted(found) != list(found):
        raise ValueError("unexpected reference or chronology")
    return [found[k] for k in REFERENCE], [v for k, v in found.items() if k > BOUNDARY][:len(REFERENCE)]


def scores(row):
    metrics = dict(row["by_domain"], pooled=row)
    if metrics.keys() != DENOMINATORS.keys():
        raise ValueError("different domain panel")
    result = {}
    for domain, value in metrics.items():
        if tuple(value[k] for k in ("documents", "targets", "utf8_bytes")) != DENOMINATORS[domain]:
            raise ValueError("different holdout denominators")
        loss = value["loss_nats"]
        bpb = loss / math.log(2) / value["utf8_bytes"]
        if (not math.isfinite(loss) or loss <= 0 or not math.isclose(bpb, value["bits_per_original_byte"])
                or not math.isclose(loss / value["targets"], value["loss_nats_per_target"])):
            raise ValueError("invalid holdout metric")
        result[domain] = bpb
    if not math.isclose(row["loss_nats"], math.fsum(v["loss_nats"] for v in row["by_domain"].values())):
        raise ValueError("domain losses disagree with total")
    return dict(result, mixture_nll=mixture_nll(row))


def medians(rows):
    return {k: statistics.median(r[k] for r in rows) for k in rows[0]}


def check(report):
    before, after = select(report["evaluations"])
    measured = []
    for segment in {r["evaluation_segment"] for r in before + after}:
        header = next(json_lines(run_path("broad-first") / f"{segment}.jsonl"))
        if header["context"] != 1024 or header["phase"] != "broad-pretraining" or header["dataset_sha256"] != MANIFEST:
            raise ValueError("unexpected context, phase or validation source")
    for row in before + after:
        measured.append(scores(row))
    n = len(before)
    baseline = medians(measured[:n])
    result = dict(boundary=BOUNDARY, events=[r["evaluation_event_id"] for r in before + after],
                  baseline=baseline, prospective_events=len(after), required=n, status="pending")
    if len(after) == n:
        current = medians(measured[n:])
        gains = {k: (baseline[k] - v) / baseline[k] for k, v in current.items()}
        low = max(gains["pooled"], gains["mixture_nll"]) < .005
        result.update(current=current, fractional_reduction=gains, status="low_return" if low else "threshold_met")
    return result


if __name__ == "__main__":
    print(json.dumps(check(summarize("broad-first")), indent=2, allow_nan=False))
