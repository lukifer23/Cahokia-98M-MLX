"""Short natural continuations at deterministic cuts. No decoding masks or target feedback."""

from collections import Counter, defaultdict
from math import isclose

from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.config import DOC, fingerprint
from . import standard


VERSION = "confluence-continuations-v1"
LENGTH = 16
PREFIX = 512
LIMIT = 4
MINIMUM = 32


def positions(size):
    """Size includes the leading DOC. Center one complete reference in each stratum."""
    if type(size) is not int or size < 2:
        raise ValueError("invalid document length")
    start = MINIMUM + 1
    count = max(0, min(LIMIT, (size - start) // LENGTH))
    points = []
    for j in range(count):
        a = start + (size - start) * j // count
        b = start + (size - start) * (j + 1) // count
        points.append(a + (b - a - LENGTH) // 2)
    return points


def material(corpus):
    groups = Counter()
    count = Counter()
    cuts = []
    seen = set()
    for domain, group, document, size, ids in corpus.documents():
        if group in seen or ids[0] != DOC or any(t < len(CONTROLS) for t in ids[1:]):
            raise ValueError("invalid completion document")
        seen.add(group)
        at = positions(len(ids))
        groups[domain] += int(bool(at))
        count[domain] += len(at)
        cuts.append([domain, group, document, size, len(ids), at])
    if (
        len(cuts) != 168
        or len(groups) != 7
        or not min(groups.values())
        or "python" not in groups
    ):
        raise ValueError("incomplete development scope")
    return dict(
        version=VERSION,
        material=fingerprint([VERSION, PREFIX, LENGTH, cuts]),
        groups=dict(groups),
        counts=dict(count),
        total=sum(count.values()),
        eligible=sum(groups.values()),
        documents=len(cuts),
    )


def grade(predicted, expected):
    if (
        len(predicted) != LENGTH
        or len(expected) != LENGTH
        or any(x < len(CONTROLS) for x in expected)
    ):
        raise ValueError("incomplete continuation")
    first = next(
        (i for i, (a, b) in enumerate(zip(predicted, expected, strict=True)) if a != b),
        LENGTH,
    )
    return dict(
        n=1,
        first=int(first >= 1),
        four=int(first >= 4),
        full=int(first == LENGTH),
        prefix=first,
        controls=int(any(t < len(CONTROLS) for t in predicted)),
    )


def generate(model, prefix, guard):
    import mlx.core as mx

    if not 1 <= len(prefix) <= PREFIX:
        raise ValueError("wrong continuation context")
    cache = model.new_cache(2, len(prefix) + LENGTH)
    output = []
    x = mx.array([prefix])
    for j in range(LENGTH):
        if j % 4 == 0:
            guard()
        forward = model.forward(x, 2, dtype=mx.bfloat16, cache=cache)
        logits = model.logits(forward.hidden[0, -1]).astype(mx.float32)
        t = mx.where(
            mx.all(mx.isfinite(logits)), mx.argmax(logits).astype(mx.int32), -1
        ).item()
        if not 0 <= t < model.config.model.vocab:
            raise ArithmeticError("nonfinite natural generation")
        output.append(t)
        x = mx.array([[t]])
    return output


def measure(net, corpus, expected, guard, progress):
    if material(corpus) != expected:
        raise ValueError("changed continuation positions")
    rows = []
    for j, (domain, group, document, _, ids) in enumerate(corpus.documents()):
        score = Counter()
        cuts = []
        for p in positions(len(ids)):
            predicted = generate(net, ids[max(0, p - PREFIX) : p], guard)
            result = grade(predicted, ids[p : p + LENGTH])
            score.update(result)
            cuts.append(dict(position=p, score=result))
        if score:
            rows.append(
                dict(
                    domain=domain,
                    group=group,
                    document=document,
                    score=dict(score),
                    cuts=cuts,
                )
            )
        if (j + 1) % 24 == 0:
            progress(j + 1)
    return dict(rows=rows, summary=summarize(rows, expected))


def check_counts(c):
    if (
        set(c) != {"n", "first", "four", "full", "prefix", "controls"}
        or any(type(v) is not int for v in c.values())
        or not 0 <= c["full"] <= c["four"] <= c["first"] <= c["n"]
        or not 0 <= c["controls"] <= c["n"] - c["full"]
        or not c["first"] + 3 * c["four"] + 12 * c["full"]
        <= c["prefix"]
        <= 3 * c["first"] + 12 * c["four"] + c["full"]
    ):
        raise ValueError("inconsistent natural prefix counts")


def summarize(rows, expected):
    counts = defaultdict(Counter)
    sizes = Counter()
    if (
        len({r["group"] for r in rows}) != len(rows)
        or len(rows) != expected["eligible"]
    ):
        raise ValueError("incorrect document groups")
    for r in rows:
        s = r["score"]
        check_counts(s)
        totals = Counter()
        last = MINIMUM + 1
        for cut in r["cuts"]:
            check_counts(cut["score"])
            if cut["score"]["n"] != 1 or cut["position"] < last:
                raise ValueError("inconsistent continuation cut")
            totals.update(cut["score"])
            last = cut["position"] + LENGTH
        if dict(totals) != s or not 1 <= s["n"] <= LIMIT:
            raise ValueError("incorrect cut count")
        for domain in (r["domain"], "pooled"):
            counts[domain].update(s)
            sizes[domain] += 1
    out = {
        d: dict(groups=sizes[d], counts=dict(c), mean_prefix=c["prefix"] / c["n"])
        for d, c in counts.items()
    }
    verify(out, expected)
    return out


def verify(summary, expected):
    if (
        expected["version"] != VERSION
        or expected["documents"] != 168
        or sum(expected["counts"].values()) != expected["total"]
        or sum(expected["groups"].values()) != expected["eligible"]
        or len(expected["groups"]) != 7
        or "python" not in expected["groups"]
        or set(summary) != set(expected["groups"]) | {"pooled"}
        or set(expected["groups"]) != set(expected["counts"])
    ):
        raise ValueError("unmatched cut support")
    totals = Counter()
    for d, v in summary.items():
        c = v["counts"]
        check_counts(c)
        if (
            v["groups"]
            != (expected["eligible"] if d == "pooled" else expected["groups"][d])
            or c["n"] != (expected["total"] if d == "pooled" else expected["counts"][d])
            or not 0 < v["groups"] <= c["n"] <= LIMIT * v["groups"]
            or not isclose(v["mean_prefix"] * c["n"], c["prefix"])
        ):
            raise ValueError("changed denominator")
        if d != "pooled":
            totals.update(c)
    if dict(totals) != summary["pooled"]["counts"]:
        raise ValueError("changed pooled counts")


def paired(before, after):
    changes = defaultdict(lambda: defaultdict(list))
    for x, y in zip(before, after, strict=True):
        if (
            any(x[k] != y[k] for k in ("group", "document", "domain"))
            or x["score"]["n"] != y["score"]["n"]
            or [z["position"] for z in x["cuts"]] != [z["position"] for z in y["cuts"]]
        ):
            raise ValueError("unmatched natural continuations")
        a, b = x["score"], y["score"]
        for domain in (x["domain"], "pooled"):
            for k in ("prefix", "first", "four", "full", "controls"):
                changes[domain][k].append((b[k] - a[k]) / a["n"])
    return {
        d: {k: standard.changes(v, [VERSION, d, k]) for k, v in table.items()}
        for d, table in changes.items()
    }
