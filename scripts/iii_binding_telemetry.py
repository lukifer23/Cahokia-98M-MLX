"""Reconcile archived observations with closed training. The native guards remain authoritative."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import median

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import SHA, check, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from scripts import iii_binding_training as training
from scripts.retention.development import publication

NAME = "iii-binding-telemetry"
READINGS = (
    "memory_free_percent",
    "swap_used_mib",
    "free_disk_gib",
    "cpu_speed_limit",
    "gpu_device_utilization_percent",
    "gpu_device_in_use_bytes",
    "battery_percent",
)
MEMORY = ("active", "peak", "cache")


def summarize(items):
    def stats(values):
        available = [v for v in values if v is not None]
        if not available:
            return dict(n=0)
        return dict(
            n=len(available),
            first=available[0],
            last=available[-1],
            minimum=min(available),
            median=median(available),
            maximum=max(available),
        )

    return dict(
        n=len(items),
        first=items[0]["applied"],
        last=items[-1]["applied"],
        archive=fingerprint([v["identity"] for v in items]),
        on_ac=sum(v["reading"]["on_ac"] for v in items),
        thermal=sum(v["reading"]["thermal_warning"] for v in items),
        **{k: stats([v["reading"].get(k) for v in items]) for k in READINGS},
        **{k: stats([v["memory"][k] for v in items]) for k in MEMORY},
    )


def collect(path, report, *, folder=None, version=NAME, jobs=("train",)):
    """Read the private archive of signed status outputs, excluding repeats and non-training phases."""
    folder = training.c.folder() if folder is None else folder
    by_ticket = defaultdict(dict)
    with path.open() as f:
        for line in f:
            v = check(json.loads(line))
            if v["phase"] == "training" and v["ledger"] <= report["budget"]["tail"]:
                by_ticket[v["ledger"]][v["identity"]] = v
    rows = {}
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        ledger = entries()
        if any(not r["finish_utc"] for r in ledger):
            raise PermissionError("only replay closed work")
        for a in report["attempts"]:
            if a["job"] not in jobs:
                continue
            i = a["ledger"]
            items = list(by_ticket.pop(i).values())
            if not items:
                raise ValueError("no archived observations")
            wanted = {v["applied"]: v for v in items}
            if len(wanted) != len(items):
                raise ValueError("contradictory observations")
            prev = a["continuity"]
            u = a["start"]
            for r in receipts(folder / "steps" / f"{i}.jsonl"):
                u += 1
                if (r["ledger"], r["decision"], r["previous"], r["update"]) != (
                    i,
                    a["approval"],
                    prev,
                    u,
                ):
                    raise ValueError("different journal prefix")
                prev = r["identity"]
                v = wanted.pop(u, None)
                if v is None:
                    continue
                last = max(p["update"] for p in report["publications"] if p["update"] <= u)
                completed = [b for b in report["blocks"] if b["end"] <= u]
                if (
                    v["decision"] != a["approval"]
                    or v["journal"] != prev
                    or v["durable"] != last
                    or [p["state"] for p in report["publications"] if p["update"] == last]
                    != [v["checkpoint"]]
                    or any(
                        v[k] != r[k]
                        for k in ("stream", "loss", "losses", "gradient_norm", "clip_multiplier")
                    )
                    or completed
                    and v["rate"] != completed[-1]["rate"]
                    or version != NAME
                    and (
                        v["blocks"] != len(completed)
                        or (not completed and v["rate"] is not None)
                        or v["gradient_groups"] != r["gradient_groups"]
                        or v["reference"] != report["reference"]
                    )
                    or not 0 < v["elapsed"] <= a["charged"]
                ):
                    raise ValueError("status does not match closed work")
            if wanted or u != a["applied"] or prev != a["after"]:
                raise ValueError("missing observations or journal tail")
            rows[str(i)] = summarize(sorted(items, key=lambda v: v["applied"]))
        if by_ticket or ledger != entries():
            raise ValueError("unexpected work")
    return sign(dict(version=version, training=report["identity"], tickets=rows))


def verify(data, report, *, version=NAME, jobs=("train",)):
    x = check(data)
    t = x["tickets"]
    jobs = [a for a in report["attempts"] if a["job"] in jobs]
    if (
        x["version"] != version
        or x["training"] != report["identity"]
        or set(t) != {str(a["ledger"]) for a in jobs}
    ):
        raise ValueError("different observations")
    for a in jobs:
        s = t[str(a["ledger"])]
        if (
            not a["start"] < s["first"] <= s["last"] <= a["applied"]
            or not SHA.fullmatch(s["archive"])
            or not 1 <= s["n"] <= s["last"] - s["first"] + 1
            or s["on_ac"] != s["n"]
            or not 0 <= s["thermal"] <= s["n"]
            or s["peak"]["maximum"] > a["memory"]["peak"]
        ):
            raise ValueError("incorrect status interval")
        for k in READINGS + MEMORY:
            v = s[k]
            if (
                not 0 <= v["n"] <= s["n"]
                or (k in MEMORY and v["n"] != s["n"])
                or (
                    v["n"]
                    and any(
                        not (0 <= v["minimum"] <= v[j] <= v["maximum"] and isfinite(v["maximum"]))
                        for j in ("first", "last", "median")
                    )
                )
            ):
                raise ValueError("inconsistent observations")
    return x


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--saved", type=Path, help="Private JSONL of worker objects archived from status"
    )
    args = p.parse_args()
    train = training.verify(publication(training.NAME))
    result = collect(args.saved, train) if args.saved else publication(NAME)
    print(json.dumps(verify(result, train), allow_nan=False, sort_keys=True, indent=2))
