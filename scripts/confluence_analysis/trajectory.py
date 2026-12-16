"""Compare contiguous 384-update blocks without reading a live tensor or projecting a score."""

from collections import Counter, defaultdict
from itertools import islice
import argparse
import json
import re
from math import isclose, isfinite
from statistics import median

from cahokia.iii.artifacts import read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from scripts.confluence import release, spec
from scripts.confluence_next import admit
from scripts.iii_pair import window
from . import managed, report, training

VERSION = "confluence-aligned-blocks-v1"
ARMS = ("control", "confluence", "repair")


def combined(paths, tickets, initial, n, *, incomplete=False):
    rows = []
    chain = initial
    for path in paths:
        i = int(path.stem)
        t = tickets(i)
        if t["start"] != spec.BASE + len(rows) or t["budget"]["tail"] != i - 1:
            raise ValueError("unaligned attempt")
        for r in islice(receipts(path, incomplete=incomplete), n - len(rows)):
            if (
                r["previous"] != chain
                or r["ledger"] != i
                or r["decision"] != t["identity"]
                or r["update"] != spec.BASE + len(rows) + 1
                or r["update"] > t["start"] + t["updates"]
            ):
                raise ValueError("broken procedure or chain")
            rows.append(r)
            chain = r["identity"]
        if len(rows) == n:
            break
    if len(rows) != n:
        raise ValueError("incomplete block")
    return rows


def measures(rows, rate, *, instrumented):
    if len(rows) != 384:
        raise ValueError("expected a full block")
    grouped = defaultdict(list)
    totals = Counter()
    clip = Counter()
    for r in rows:
        key = r["stream"]
        grouped[key].append(r)
        totals.update(r["exposure"])
        for field in (
            "preparation_seconds",
            "synchronized_seconds",
            "optimizer_seconds",
            "forward_backward_seconds",
            "reduction_seconds",
        ):
            totals[field] += r[field]
        clip[key] += int(r["clip_multiplier"] < 1)
    if (
        len(grouped["text"]),
        len(grouped["event"]),
        totals["natural"],
        totals["rows"],
    ) != (352, 32, 1441792, 512):
        raise ValueError("wrong block geometry")
    natural = (
        sum(r["losses"]["natural"]["nll"] for r in grouped["text"]) / totals["natural"]
    )
    active = totals["synchronized_seconds"]
    out = dict(
        chain=rows[-1]["identity"],
        natural_nll=natural,
        rate=totals["natural"] / active,
        seconds=active,
        prep=totals["preparation_seconds"],
        optimizer=totals["optimizer_seconds"],
        backward=totals["forward_backward_seconds"],
        gradient={
            s: dict(n=len(v), median=median(r["gradient_norm"] for r in v))
            for s, v in grouped.items()
        },
        clipped=dict(clip),
        labels={
            k: totals[k] for k in ("assistant", "routing", "calls", "fields", "places")
        },
    )
    if instrumented:
        b = training.block(rows, rate)
        if b["rate"] != out["rate"] or b["clipped"] != out["clipped"]:
            raise ValueError("unmatched timing")
        out.update(
            report.select(
                b,
                "relative",
                "diagnostic",
                "slow",
                "cold",
                "cold_seconds",
                "estimated_warm_rate",
                "event_nonzero",
            )
        )
    return out


def aligned(n, material):
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("wrong block number")
    size = 384 * n
    refs = material["references"]
    paths = {
        k: v / "steps"
        for k, v in zip(
            ARMS,
            (window.directory() / "control", release.branch(), admit.folder()),
            strict=True,
        )
    }
    tickets = dict(
        control=window.decision, confluence=release.ticket, repair=managed.ticket
    )
    seal = managed.evidence(material["ledger"])
    if seal["identity"] != material["material"]:
        raise ValueError("different seal")
    work = seal["data"]["work"]
    original = release.evidence("seal")["work"]
    rows = {}
    for k in ARMS:
        v = combined(
            sorted(paths[k].glob("*.jsonl"), key=lambda f: int(f.stem)),
            tickets[k],
            refs["parent"]["chain"],
            size,
            incomplete=k == "repair",
        )
        if k != "repair" and n == 8 and v[-1]["identity"] != refs[k]["chain"]:
            raise ValueError("unmatched reference chain")
        rows[k] = v
    ident = material["qualified"]["repair"]["lineage"]
    for i in {r["ledger"] for r in rows["repair"]}:
        plan = managed.ticket(i)
        if (
            plan["run"] != ident
            or plan["material"] != seal["identity"]
            or plan["job"] not in admit.TRAIN
        ):
            raise ValueError("changed corrected arm")
    for j, (c, v, b) in enumerate(zip(*rows.values(), strict=True)):
        if (
            any(
                c[k] != v[k] or c[k] != b[k]
                for k in ("update", "stream", "depth", "lr_fraction")
            )
            or b["work"] != work[j]
            or v["work"] != original[j]
            or (b["stream"] == "text" and not c["work"] == v["work"] == b["work"])
        ):
            raise ValueError("changed matched work")
    return rows


def collect(n, material):
    rows = aligned(n, material)
    size = n * 384
    return dict(
        version=VERSION,
        material=material["material"],
        lineage=material["qualified"]["repair"]["lineage"],
        control_rate=material["control_rate"],
        blocks=[
            dict(
                start=spec.BASE + j + 1,
                end=spec.BASE + j + 384,
                natural=fingerprint(
                    [
                        r["work"]
                        for r in rows["repair"][j : j + 384]
                        if r["stream"] == "text"
                    ]
                ),
                arms={
                    k: measures(
                        v[j : j + 384],
                        material["control_rate"],
                        instrumented=k != "control",
                    )
                    for k, v in rows.items()
                },
            )
            for j in range(0, size, 384)
        ],
    )


def verify(data, material):
    rate = material["control_rate"]
    if (
        data["version"] != VERSION
        or data["material"] != material["material"]
        or data["lineage"] != material["qualified"]["repair"]["lineage"]
        or data["control_rate"] != rate
        or not 1 <= len(data["blocks"]) <= 8
    ):
        raise ValueError("different exposure")
    seen = set()
    chains = set()
    for j, b in enumerate(data["blocks"]):
        if (
            b["start"] != spec.BASE + 384 * j + 1
            or b["end"] != b["start"] + 383
            or set(b["arms"]) != set(ARMS)
            or b["natural"] in seen
            or not re.fullmatch("[a-f0-9]{64}", b["natural"])
        ):
            raise ValueError("different block")
        seen.add(b["natural"])
        if len({v["chain"] for v in b["arms"].values()}) != 3:
            raise ValueError("reused journal")
        labels = b["arms"]["repair"]["labels"]
        if (labels["calls"], labels["routing"], labels["fields"]) != (164, 432, 680):
            raise ValueError("not two full practice periods")
        for key, v in b["arms"].items():
            if not re.fullmatch("[a-f0-9]{64}", v["chain"]) or v["chain"] in chains:
                raise ValueError("chain reused or missing")
            chains.add(v["chain"])
            if (
                not isfinite(v["natural_nll"])
                or v["natural_nll"] <= 0
                or not 0 <= v["prep"] < v["seconds"]
                or not 0 < v["optimizer"] < v["seconds"]
                or not 0 < v["backward"] < v["seconds"]
                or not 0 <= v["clipped"]["text"] <= 352
                or not 0 <= v["clipped"]["event"] <= 32
                or not isclose(v["rate"] * v["seconds"], 1441792)
            ):
                raise ValueError("impossible training counts")
            if not (
                0 < v["labels"]["calls"] < v["labels"]["routing"] <= 512
                and v["optimizer"] + v["backward"] <= v["seconds"]
                and {k: g["n"] for k, g in v["gradient"].items()}
                == {"text": 352, "event": 32}
                and all(
                    isfinite(g["median"]) and g["median"] > 0
                    for g in v["gradient"].values()
                )
            ):
                raise ValueError("bad timing or objective labels")
            if key != "control":
                if (
                    not isclose(v["relative"], v["rate"] / rate)
                    or v["slow"] != (v["rate"] <= 0.90 * rate)
                    or v["diagnostic"] != (v["rate"] <= 0.95 * rate)
                    or not 0 <= v["cold"] <= 384
                    or not 0 <= v["cold_seconds"] <= v["seconds"]
                    or not {
                        "selector",
                        "writer",
                        "blend",
                        "reader",
                        "clock",
                        "shared",
                    }.issubset(v["event_nonzero"])
                    or any(not 0 <= n <= 32 for n in v["event_nonzero"].values())
                ):
                    raise ValueError("incorrect throughput decision")

    if len(data["blocks"]) == 8:
        final = data["blocks"][-1]["arms"]
        if any(
            final[k]["chain"] != material["references"][k]["chain"]
            for k in ("control", "confluence")
        ):
            raise ValueError("reference endpoint changed")
        if any(
            sum(b["arms"]["repair"]["labels"][k] for b in data["blocks"])
            != material["training"][k]
            for k in labels
        ):
            raise ValueError("different accepted objective labels")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--blocks",
        type=int,
        choices=range(1, 9),
        help="read this many whole blocks from the signed applied journals",
    )
    args = cli.parse_args()
    material = read_json(report.FIGURES / "iii-confluence-repair-material.json")
    data = (
        collect(args.blocks, material)
        if args.blocks
        else read_json(report.FIGURES / "iii-confluence-repair-blocks.json")
    )
    verify(data, material)
    out = data if args.blocks else [b["end"] for b in data["blocks"]]
    print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
