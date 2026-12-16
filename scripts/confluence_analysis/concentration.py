"""Post hoc concentration of the recorded gradient before and after unit clipping."""

from collections import Counter
from math import isclose
from statistics import fmean
from . import trajectory


def terms(row):
    v = row["losses"]
    if row["stream"] == "text":
        parts = dict(natural=v["natural"]["nll"] / v["natural"]["count"])
    else:
        if any(v[k]["count"] == 0 and v[k]["nll"] != 0 for k in ("fields", "places")):
            raise ValueError("nonzero cost with no supervision")
        a = v["assistant"]["count"]
        route = v["routing"]["nll"]
        parts = dict(
            reply=(v["assistant"]["nll"] - route) / a,
            routing=route / a,
            fields=v["fields"]["nll"] / max(1, v["fields"]["count"]),
            places=0.25 * v["places"]["nll"] / max(1, v["places"]["count"]),
        )
    if not isclose(row["loss"], sum(parts.values()), abs_tol=1e-6, rel_tol=2e-6):
        raise ValueError("objective differs from the recorded update")
    return parts


def stratum(rows):
    pre = Counter()
    post = Counter()
    top = Counter()
    shares = Counter()
    objectives = Counter()
    for row in rows:
        norm = row["gradient_norm"]
        multiplier = row["clip_multiplier"]
        squared = {k: x**2 for k, x in row["gradient_groups"].items()}
        if not isclose(sum(squared.values()), norm**2, rel_tol=2e-5) or not isclose(
            multiplier, min(1, 1 / norm), rel_tol=1e-6
        ):
            raise ValueError("invalid gradient accounting")
        pre.update(squared)
        post.update({k: x * multiplier**2 for k, x in squared.items()})
        shares.update({k: x / norm**2 for k, x in squared.items()})
        top[max(squared, key=squared.get)] += 1
        objectives.update(terms(row))
    n = len(rows)
    return dict(
        n=n,
        low=rows[-1]["gradient_norm"],
        high=rows[0]["gradient_norm"],
        clipped=sum(r["clip_multiplier"] < 1 for r in rows),
        depth=dict(Counter(str(r["depth"]) for r in rows)),
        largest=dict(top),
        pre=dict(pre),
        post=dict(post),
        mean_share={k: v / n for k, v in shares.items()},
        objective={k: v / n for k, v in objectives.items()},
        loss=fmean(r["loss"] for r in rows),
    )


def summarize(rows):
    out = {}
    for name, arm in rows.items():
        streams = {}
        for key in ("text", "event"):
            ranked = sorted(
                (r for r in arm if r["stream"] == key),
                key=lambda r: (-r["gradient_norm"], r["update"]),
            )
            split = len(ranked) // 8
            streams[key] = dict(
                upper=stratum(ranked[:split]), rest=stratum(ranked[split:])
            )
        out[name] = streams
    return out


def verify(data, base, corrected):
    if set(data) != set(trajectory.ARMS):
        raise ValueError("missing matched gradient reference")
    for name, arm in data.items():
        reference = corrected if name == "repair" else base[name]
        if set(arm) != {"text", "event"}:
            raise ValueError("missing gradient stream")
        for stream, pair in arm.items():
            high, low = pair["upper"], pair["rest"]
            ref = reference[stream]
            if high["n"] * 8 != ref["n"] or high["n"] * 7 != low["n"]:
                raise ValueError("inconsistent matched gradient quantile")
            verify_stream(stream, pair, ref)


def verify_stream(stream, pair, ref, loss=None):
    """Recompose a stream, weighting by actual counts at a partial stage boundary."""
    high, low = pair["upper"], pair["rest"]
    if (
        set(pair) != {"upper", "rest"}
        or not high["n"] == ref["n"] // 8 > 0
        or high["n"] + low["n"] != ref["n"]
        or high["low"] < low["high"]
        or high["clipped"] + low["clipped"] != ref["clipped"]
    ):
        raise ValueError("inconsistent gradient quantile")
    if loss is not None and not isclose(
        sum(v["loss"] * v["n"] for v in (high, low)) / ref["n"],
        loss,
        rel_tol=2e-6,
        abs_tol=1e-6,
    ):
        raise ValueError("loss differs across gradient partitions")
    for v in (high, low):
        pre, post = v["pre"], v["post"]
        n = v["n"]
        fields = (
            {"natural"}
            if stream == "text"
            else {"reply", "routing", "fields", "places"}
        )
        if (
            not 0 < v["low"] <= v["high"] < float("inf")
            or not set(pre)
            == set(post)
            == set(v["mean_share"])
            == set(ref["components"])
            or not set(v["largest"]) <= set(pre)
            or any(sum(v[k].values()) != n for k in ("depth", "largest"))
            or set(v["objective"]) != fields
            or not isclose(
                sum(v["objective"].values()),
                v["loss"],
                abs_tol=1e-6,
                rel_tol=2e-6,
            )
            or any(not 0 <= post[k] <= pre[k] for k in pre)
            or not v["low"] ** 2 * n * 0.99997
            <= sum(pre.values())
            <= v["high"] ** 2 * n * 1.00003
            or not v["clipped"] * 0.99997 <= sum(post.values()) <= n * 1.00003
        ):
            raise ValueError("inconsistent normalized loss or clipping")
    for k, c in ref["components"].items():
        avg = sum(v["mean_share"][k] * v["n"] for v in (high, low)) / ref["n"]
        if not isclose(avg, c["mean_squared_share"], rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError("unmatched recorded gradient shares")
