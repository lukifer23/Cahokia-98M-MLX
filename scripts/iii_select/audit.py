"""Independent observations from the closed experimental branches and immutable corpus."""

from collections import Counter, defaultdict
from statistics import fmean, median
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.corpus import index_entries
from cahokia.iii.manager import receipts
from scripts.iii_analysis import curriculum
from scripts.iii_analysis.scales import metrics
from scripts.iii_pair import window
from scripts.iii_probe.study import endpoint_path
from scripts.iii_route.study import routing, triple


def windows(corpus, guard):
    # Intersect the actual *shifted target* indices, including document markers.
    first = 94466048
    length = 11534336
    cuts = {
        "prior": (first - length, first),
        "matched": (first, first + length),
        "next": (first + length, first + 2 * length),
        "post_ramp": (corpus.targets // 6, corpus.targets // 6 + length),
    }
    for tag, base in (("early", first), ("late", first + length // 2)):
        cuts[tag] = (base, base + length // 2)
    domains = {k: Counter() for k in cuts}
    python = {k: Counter() for k in cuts}
    bounds = Counter()
    gaps = Counter()
    last = {k: a + 1 for k, (a, b) in cuts.items()}
    dev = defaultdict(set)
    for _, n, _, shard, _, _, group, _ in index_entries(corpus.path / "dev.idx"):
        dev[corpus.spec["shards"][shard]["domain"]].add(group)
    for i, (start, n, _, shard, _, _, group, _) in enumerate(
        index_entries(corpus.path / "train.idx")
    ):
        if i % 4096 == 0:
            guard()
        if start > max(b for _, b in cuts.values()):
            break
        domain = corpus.spec["shards"][shard]["domain"]
        if group in dev[domain]:
            raise ValueError("development group leakage")
        for tag, (a, b) in cuts.items():
            left = max(start, a + 1)
            right = min(start + n, b + 1)
            if left < right:
                domains[tag][domain] += right - left
                bounds[tag] += int(start == left)
                if domain == "python":
                    python[tag][group] += right - left
                    gaps[tag] = max(gaps[tag], left - last[tag])
                    last[tag] = right
    result = {}
    for k, (a, b) in cuts.items():
        g = python[k]
        size = sum(g.values())
        if sum(domains[k].values()) != b - a or not size:
            raise ValueError("incomplete corpus intersection")
        result[k] = dict(
            labels=dict(domains[k]),
            boundaries=bounds[k],
            groups=len(g),
            largest=max(g.values()) / size,
            top10=sum(v for _, v in g.most_common(10)) / size,
            effective=size**2 / sum(v * v for v in g.values()),
            gap=max(gaps[k], b + 1 - last[k]),
            end_gap=b + 1 - last[k],
            prior_share=sum(v for q, v in g.items() if q in python["prior"]) / size,
        )
    return dict(regions=result, development={k: len(v) for k, v in dev.items()})


def inspect_movement(guard):
    """Inspect real first-instruction literal rows without constructing another model."""
    import mlx.core as mx

    def load(path):
        matrices = []
        for file, keys in (
            ("model", ["writer.weight"]),
            ("optimizer", ["states.2.writer.weight." + k for k in ("m", "v")]),
        ):
            weights = mx.load(str(path / (file + ".safetensors")), stream=mx.cpu)
            for key in keys:
                if weights[key].shape != (704, 768):
                    raise ValueError("wrong writer layout")
                matrices.append(weights[key][:88].astype(mx.float32))
            mx.eval(matrices)
            del weights
            guard()
        return matrices

    summary = {}
    with mx.stream(mx.cpu):
        initial = load(run_path() / "pins" / "foundation-band")
        for arm in ("control", "triple"):
            done = window.outcome(arm) if arm == "control" else triple.outcome(arm)
            folder = endpoint_path(arm)
            journal = list(receipts(folder / "steps" / f'{done["ledger"]}.jsonl'))
            if (
                len(journal) != 3072
                or journal[0]["update"] != 25176
                or journal[-1]["update"] != 28247
            ):
                raise ValueError("incomplete movement interval")
            w, m, v = load(folder / "pins" / "endpoint")
            changed = w - initial[0]
            stats = {}
            for label, start, stop in (
                ("opcode", 0, 8),
                ("left", 8, 11),
                ("right", 48, 51),
                ("unused", 11, 40),
            ):

                def norm(x):
                    return mx.linalg.norm(x[start:stop]).item()

                stats[label] = dict(
                    displacement=norm(changed) / norm(initial[0]),
                    moment=norm(m),
                    second=norm(v),
                    residual=norm(0.9 * m / (mx.sqrt(0.95 * v) + 1e-8)),
                )
            streams = {s: [row for row in journal if row["stream"] == s] for s in ("text", "event")}
            summary[arm] = dict(
                slices=stats,
                streams={s: metrics(g) for s, g in streams.items()},
                zero_text=sum(x["gradient_groups"]["writer"] == 0 for x in streams["text"]),
            )
    return summary


def routing_contrasts():
    result = {}
    control = routing.evidence("choice-control")
    for arm in ("control", "routing"):
        body = routing.evidence("choice-" + arm)
        stats = Counter()
        delta = []
        for root, a in zip(body["records"], control["records"], strict=True):
            if root["root"] != a["root"]:
                raise ValueError("different held-out routing contrasts")
            both = 0
            for i in (0, 4):
                get, use = root["scores"][i : i + 2]
                if (
                    get["required"]
                    or not use["required"]
                    or {get["condition"], use["condition"]} != {"autonomous"}
                ):
                    raise ValueError("wrong condition")
                delta.append(use["margin"] - get["margin"])
                both += int(delta[-1] > 0)
                stats.update(
                    pairs=1,
                    ranked=int(delta[-1] > 0),
                    ties=int(delta[-1] == 0),
                    correct=int(use["called"] and not get["called"]),
                    false=int(get["called"]),
                    calls=int(use["called"]),
                )
            stats["rank_both"] += int(both == 2)
        result[arm] = dict(stats, median=median(delta), mean=fmean(delta))
    return result


def measure(model, corpus, engine, guard):
    old = window.outcome("audit")["result"]
    prior = check(read_json(item(window.directory() / "evidence", old)), old)
    actual = curriculum.prepare(model.config, corpus.tokenizer, engine, guard)
    from cahokia.iii.config import fingerprint

    if fingerprint(actual) != fingerprint(prior["candidate"]):
        raise ValueError("prospective curriculum changed")
    natural = windows(corpus, guard)
    if natural["regions"]["matched"]["labels"] != prior["natural"]["windows"]["matched"]:
        raise ArithmeticError("corpus mismatch")
    return dict(
        natural=natural, writer=inspect_movement(guard), choice=routing_contrasts(), replay=old
    )
