"""Analyze auxiliary gradients, synchronized rates and exact stored tensor displacement."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import median, quantiles

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import Config
from cahokia.iii.manager import receipts
from scripts.iii_pair.window import directory, outcome, decision


def quant(x):
    q = quantiles(x, n=10, method="inclusive")
    return dict(n=len(x), p10=q[0], median=median(x), p90=q[-1])


def metrics(rows):
    names = set(rows[0]["gradient_groups"])
    total_time = Counter()
    terms = Counter()
    labels = Counter()
    for row in rows:
        if set(row["gradient_groups"]) != names:
            raise ValueError("changed gradient groups")
        for key, loss in row["losses"].items():
            terms[key] += loss["nll"]
            labels[key] += loss["count"]
        for key, v in row.items():
            if key.endswith("_seconds"):
                total_time[key] += v
    return dict(
        steps=len(rows),
        losses={k: dict(count=n, nll=terms[k] / n) for k, n in labels.items() if n},
        times=total_time,
        clipped=sum(r["clip_multiplier"] < 1 for r in rows),
        global_norm=quant([r["gradient_norm"] for r in rows]),
        multiplier=quant([r["clip_multiplier"] for r in rows]),
        components={k: quant([r["gradient_groups"][k] for r in rows]) for k in sorted(names)},
    )


def training(arm):
    home = directory() / arm
    data = []
    ledger = 0.0
    done = outcome(arm)
    from cahokia.iii.accounting import entries

    for r in entries():
        if not 355 < r["id"] <= done["ledger"] or r["phase"] != "iii-train":
            continue
        if decision(r["id"])["job"] != arm:
            continue
        if r["finish_utc"] is None:
            raise ValueError("arm still running")
        ledger += r["seconds"]
        p = home / "steps" / f'{r["id"]}.jsonl'
        if p.exists():
            data.extend(receipts(p))
    first = check(read_json(home / "first-movement.json"))
    if (
        first["step"] != data[0]["identity"]
        or len(data) != 3072
        or any(x["update"] != 25176 + i for i, x in enumerate(data))
    ):
        raise ValueError("incomplete exposure")
    text = [x for x in data if x["stream"] == "text"]
    events = [x for x in data if x["stream"] == "event"]
    synchronized = sum(r["synchronized_seconds"] for r in data)
    useful = sum(r["exposure"]["natural"] for r in text)
    rolls = [check(read_json(p)) for p in (home / "publications").glob("*.json")]
    health = [check(read_json(p)) for p in sorted((home / "periodic").glob("*.json"))]
    return dict(
        seconds=ledger,
        charged_rate=useful / ledger,
        synchronized_rate=useful / synchronized,
        memory=done["memory"],
        movement=first["data"]["components"],
        health_seconds=sum(x["seconds"] for x in health),
        health=[
            dict(update=x["update"], language=x["review"]["summary"]["language"])
            for x in health
        ],
        saves=len(rolls),
        save_seconds=sum(x["seconds"] for x in rolls),
        streams={
            s: dict(
                all=metrics(xs),
                early=metrics(xs[: len(xs) // 4]),
                late=metrics(xs[-(len(xs) // 4) :]),
            )
            for s, xs in (("text", text), ("event", events))
        },
    )


def displacement(parent, endpoint, guard):
    """Only after digest and inventory verification, entirely on MLX CPU."""
    import mlx.core as mx
    from cahokia.iii.training import component

    cfg = Config.load()
    with mx.stream(mx.cpu):
        before, after = (
            mx.load(str(p / "model.safetensors"), stream=mx.cpu) for p in (parent, endpoint)
        )
        if (
            set(before) != set(after)
            or sum(x.size for x in before.values()) != cfg.model.summary()["parameters"]
        ):
            raise ValueError("incompatible movement comparison")
        stats = defaultdict(Counter)
        for k, a in before.items():
            guard()
            b = after[k]
            if a.shape != b.shape or a.dtype != mx.float32 or b.dtype != a.dtype:
                raise ValueError("incorrect weight layout")
            group = component(k, cfg.model)
            stats[group].update(
                n=a.size, squared=mx.sum(a * a).item(), change=mx.sum(mx.square(a - b)).item()
            )
    return {
        k: dict(n=v["n"], l2=sqrt(v["change"]), relative=sqrt(v["change"] / v["squared"]))
        for k, v in stats.items()
    }
