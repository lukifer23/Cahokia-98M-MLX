"""Journal-only training statistics, with cold starts included in every official rate."""

from collections import Counter, defaultdict
from itertools import islice
from math import isclose, isfinite
from statistics import fmean, median
from pathlib import Path

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.manager import receipts
from scripts.confluence import release
from scripts.iii_analysis.scales import quant


def block(rows, control):
    """Decompose a full synchronized throughput block using within-block warm medians."""
    if len(rows) != 384 or not 0 < control < float("inf"):
        raise ValueError(
            "need 384 consecutive applications and the sealed control rate"
        )
    streams = Counter()
    grouped = defaultdict(list)
    clipped = Counter()
    live = Counter()
    for i, r in enumerate(rows):
        stream = r["stream"]
        t = r["synchronized_seconds"]
        if (
            r["update"] != rows[0]["update"] + i
            or r["depth"] not in (1, 2, 3)
            or stream not in ("text", "event")
            or r["exposure"].get("natural", 0) != (4096 if stream == "text" else 0)
            or not 0 < t < float("inf")
            or type(r["cold"]) is not bool
            or not 0 < r["clip_multiplier"] <= 1
        ):
            raise ValueError("invalid throughput observation")
        streams[stream] += 1
        clipped[stream] += int(r["clip_multiplier"] < 1)
        if stream == "event":
            for k, value in r["gradient_groups"].items():
                if not isfinite(value) or value < 0:
                    raise ValueError("bad gradient norm")
                live[k] += int(value > 0)
        if not r["cold"]:
            grouped[f'{stream}/{r["depth"]}'].append(t)
    if streams != {"text": 352, "event": 32} or len(grouped) != 6:
        raise ValueError("changed work geometry or missing warm stratum")
    cold = [r for r in rows if r["cold"]]
    medians = {k: median(v) for k, v in grouped.items()}
    seconds = sum(r["synchronized_seconds"] for r in rows)
    overhead = sum(
        r["synchronized_seconds"] - medians[f'{r["stream"]}/{r["depth"]}'] for r in cold
    )
    rate = 352 * 4096 / seconds
    return dict(
        start=rows[0]["update"],
        end=rows[-1]["update"],
        synchronized_seconds=seconds,
        streams=dict(streams),
        clipped=dict(clipped),
        event_nonzero=dict(live),
        rate=rate,
        control=control,
        relative=rate / control,
        diagnostic=rate <= 0.95 * control,
        slow=rate <= 0.90 * control,
        cold=len(cold),
        cold_seconds=sum(r["synchronized_seconds"] for r in cold),
        warm_medians=medians,
        estimated_excess=overhead,
        estimated_warm_rate=352 * 4096 / (seconds - overhead),
    )


def first_resumed():
    """Read just the already flushed prefix and its signed metadata. No live weights."""
    i = 408
    p = release.ticket(i)
    proof = check(read_json(release.home() / "restored" / f"{i}.json"))
    material = release.evidence("seal")
    if (
        p["job"] != "resume"
        or p["state"] != release.PAUSED
        or p["start"] != 26344
        or p["tensors"] != proof["tensors"]
        or proof["checkpoint"] != p["state"]
        or proof["decision"] != p["identity"]
        or p["prior"]["seal"] != material["identity"]
    ):
        raise ValueError("unmatched admission")
    folder = release.branch() / "steps"
    rows = list(islice(receipts(folder / f"{i}.jsonl", incomplete=True), 384))
    if (
        len(rows) != 384
        or rows[0]["work"] != proof["proof"]["work"]
        # Chain anchor from the authenticated 26,344 state before roll rotation.
        or rows[0]["previous"]
        != "4ef051bb0bd8d362da2a13ad0148e54cf2849624dce2c28e0445bb2e61a3d895"
        or any(
            r["decision"] != p["identity"]
            or r["ledger"] != i
            or r["update"] != p["start"] + j + 1
            for j, r in enumerate(rows)
        )
        or [r["work"] for r in rows] != material["work"][1169:1553]
    ):
        raise ValueError("incomplete or substituted resume block")
    return dict(
        version="confluence-resumed-block-v1",
        ledger=i,
        decision=p["identity"],
        revision=p["revision"],
        checkpoint=p["state"],
        restored=proof["identity"],
        chain=rows[-1]["identity"],
        block=block(rows, material["control_rate"]),
    )


def gradients(rows):
    """Retain stream-specific norms before and after global clipping and group shares."""
    streams = {}
    for stream in ("text", "event"):
        selected = [r for r in rows if r["stream"] == stream]
        norms = [r["gradient_norm"] for r in selected]
        multipliers = [r["clip_multiplier"] for r in selected]
        components, labels = defaultdict(list), Counter()
        for row in selected:
            norm = row["gradient_norm"]
            if (
                not 0 < norm < float("inf")
                or not isclose(
                    sum(v**2 for v in row["gradient_groups"].values()),
                    norm**2,
                    rel_tol=2e-5,
                )
                or not isclose(row["clip_multiplier"], min(1, 1 / norm), rel_tol=1e-6)
            ):
                raise ValueError("unreconciled global norm or multiplier")
            for key, v in row["gradient_groups"].items():
                components[key].append((v / norm) ** 2)
            for k, x in row["losses"].items():
                labels[k] += x["count"]
        streams[stream] = dict(
            n=len(norms),
            pre=quant(norms),
            post=quant([v * c for v, c in zip(norms, multipliers, strict=True)]),
            multiplier=quant(multipliers),
            clipped=sum(x < 1 for x in multipliers),
            labels=dict(labels),
            components={
                k: dict(
                    nonzero=sum(x > 0 for x in v),
                    mean_squared_share=fmean(v),
                    median_squared_share=median(v),
                )
                for k, v in components.items()
            },
        )
    return streams


def verify_resume(report):
    b = report["block"]
    seconds = b["synchronized_seconds"]
    if (
        report["version"] != "confluence-resumed-block-v1"
        or report["ledger"] != 408
        or report["checkpoint"] != release.PAUSED
        or (b["start"], b["end"]) != (26345, 26728)
        or b["streams"] != {"text": 352, "event": 32}
        or not 0 < b["cold_seconds"] < seconds
        or b["cold"] != len(b["warm_medians"])
        or b["cold"] != 6
        or any(not 0 <= b["clipped"][k] <= n for k, n in b["streams"].items())
        or any(not 0 <= v <= 32 for v in b["event_nonzero"].values())
        or not isclose(
            b["estimated_excess"], b["cold_seconds"] - sum(b["warm_medians"].values())
        )
        or b["rate"] != 352 * 4096 / seconds
        or b["estimated_warm_rate"] != 352 * 4096 / (seconds - b["estimated_excess"])
        or b["relative"] != b["rate"] / b["control"]
        or b["diagnostic"] != (b["rate"] <= 0.95 * b["control"])
        or b["slow"] != (b["rate"] <= 0.9 * b["control"])
    ):
        raise ValueError("unreconciled resume block")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--private",
        action="store_true",
        help="compare against the fixed journal prefix",
    )
    args = cli.parse_args()
    public = read_json(
        Path(__file__).resolve().parents[2] / "docs/figures/iii-confluence-resume.json"
    )
    verify_resume(public)
    if args.private and first_resumed() != public:
        raise ValueError("changed observations")
    print(
        "Verified the first 384 resumed updates"
        if args.private
        else "Verified public block arithmetic"
    )
