"""Matched, read-only gradient summaries at two endpoints and on both admitted curricula."""

from collections import Counter
from math import fsum, isclose, isfinite, sqrt
from statistics import fmean, median

from cahokia.iii.config import fingerprint
from scripts.confluence_analysis import gradients
from scripts.deliberation import curriculum, material, spec

ARMS = ("control", "candidate")
PARTS = ("reply", "route", "fields", "places")
PARAMETERS = {"control": 79968063, "candidate": 82051792}


def check_movement(d, arm):
    if sum(v["parameters"] for v in d.values()) != PARAMETERS[arm]:
        raise ValueError("incomplete parameter displacement")
    for v in d.values():
        if (
            v["parameters"] <= 0
            or not all(isfinite(v[k]) and v[k] >= 0 for k in ("initial", "final", "change"))
            or any(not 0 <= a < float("inf") for a in v["optimizer_rms"].values())
            or (v["initial"] == 0) != (v["relative"] is None)
            or v["initial"] > 0
            and not isclose(v["initial"] * v["relative"], v["change"])
        ):
            raise ValueError("inconsistent parameter displacement")


def check_rows(rows):
    if (
        len(rows) != 12
        or [r["arm"] for r in rows] != list(ARMS) * 6
        or [r["depth"] for r in rows] != [1] * 4 + [2] * 4 + [3] * 4
        or len({r["update"] for r in rows}) != 6
    ):
        raise ValueError("incomplete crossed objective panel")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if any(a[k] != b[k] for k in ("depth", "text_norm", "update")):
            raise ValueError("unmatched event and adjacent text")
    for r in rows:
        p = r["parts"]
        g = r["event_norm"]
        if (
            set(p) != set(PARTS)
            or not (0 < g < float("inf") and 0 < r["text_norm"] < float("inf"))
            or not -1 <= r["event_text_cosine"] <= 1
            or not 0 <= r["component_residual"] < float("inf")
            or abs(fsum(s["loss"] for s in p.values()) - r["loss"]) > 0.002 * max(1, r["loss"])
            or not isclose(g, r["coherence"] * fsum(s["norm"] for s in p.values()))
            or not isclose(g * g, r["sum_squared_ratio"] * fsum(s["norm"] ** 2 for s in p.values()))
        ):
            raise ValueError("inconsistent objective norms")
        for v in p.values():
            if (
                not isclose(v["projection"], v["dot"] / g**2)
                or not isclose(v["norm"] ** 2, fsum(q * q for q in v["groups"].values()))
                or any(not 0 <= q < float("inf") for q in v["groups"].values())
            ):
                raise ValueError("inconsistent component attribution")


def summarize(samples):
    """The clip is on the vector sum. Component projections may be negative."""
    if len(samples) != 6:
        raise ValueError("incorrect number of paired work items")
    components = {}
    for part in PARTS:
        rows = [r["parts"][part] for r in samples]
        groups = Counter()
        for v in rows:
            groups.update({k: val**2 for k, val in v["groups"].items()})
        components[part] = dict(
            loss=fmean(r["loss"] for r in rows),
            norm=fmean(r["norm"] for r in rows),
            rms_norm=sqrt(fmean(r["norm"] ** 2 for r in rows)),
            projection=fmean(r["projection"] for r in rows),
            negative=sum(r["projection"] < 0 for r in rows),
            rms={k: sqrt(v / len(samples)) for k, v in groups.items()},
        )
    return dict(
        n=len(samples),
        loss=fmean(r["loss"] for r in samples),
        norm=median(r["event_norm"] for r in samples),
        text_norm=median(r["text_norm"] for r in samples),
        clip_median=median(min(1.0, 1 / r["event_norm"]) for r in samples),
        clipped=sum(r["event_norm"] > 1 for r in samples),
        cosine=fmean(r["event_text_cosine"] for r in samples),
        negative=sum(r["event_text_cosine"] < 0 for r in samples),
        max_residual=max(r["component_residual"] for r in samples),
        coherence=fmean(r["coherence"] for r in samples),
        components=components,
    )


def collect(x, probes):
    control = material.source_order(x.historical)
    current = x.trail.rows
    schedule = []
    event_index = curriculum.FIRST
    for a, b in zip(control, current, strict=True):
        if any(a[k] != b[k] for k in ("stream", "update", "depth")):
            raise ValueError("unaligned optimization clocks")
        if b["stream"] == "text":
            if a["work"] != b["work"]:
                raise ValueError("different natural text batch")
            eligible = True
        else:
            eligible = event_index >= curriculum.ALIGNED and any(
                v.family in ("integrated", "reduction") for v in curriculum.plan()[event_index]
            )
            event_index += 1
        if eligible:
            schedule.append(dict(b, index=b["update"]))
    if event_index != curriculum.STOP:
        raise ValueError("missing procedure updates")
    selected = gradients.selected(schedule)
    expected = []
    for event, text in selected:
        j = event["update"] - spec.BASE - 1
        for arm, rows in zip(ARMS, (control, current), strict=True):
            expected.append((arm, event["update"], event["depth"], rows[j]["work"], text["work"]))
    result = {}
    for endpoint, probe in zip(ARMS, probes, strict=True):
        movement = probe["movement"]
        check_movement(movement, endpoint)
        origin = x.control.parent if endpoint == "control" else x.parent
        if probe["movement_from"] != origin.state["identity"]:
            raise ValueError("wrong displacement reference")
        rows = probe["objective"]
        if [(r["arm"], r["update"], r["depth"], r["work"], r["text"]) for r in rows] != expected:
            raise ValueError("derivative from outside the fixed work pairs")
        check_rows(rows)
        result[endpoint] = dict(
            movement=movement,
            origin=probe["movement_from"],
            updates=[r["update"] for r in rows[::2]],
            batches=fingerprint(expected),
            objectives={arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS},
        )
    verify(result)
    return result


def verify(v):
    if set(v) != set(ARMS) or v["control"]["batches"] != v["candidate"]["batches"]:
        raise ValueError("changed gradient inputs")
    control = v["control"]["movement"]
    candidate = v["candidate"]["movement"]
    for endpoint in ARMS:
        d = v[endpoint]
        check_movement(d["movement"], endpoint)
        a, b = (d["objectives"][k] for k in ARMS)
        if a["text_norm"] != b["text_norm"]:
            raise ValueError("unmatched neighboring language work")
        for obj in (a, b):
            components = obj["components"]
            if (
                set(components) != set(PARTS)
                or obj["n"] != 6
                or not 0 <= obj["clipped"] <= 6
                or not 0 <= obj["negative"] <= 6
                or not 0 < obj["clip_median"] <= 1
                or not -1 <= obj["cosine"] <= 1
                or not 0 <= obj["max_residual"] < float("inf")
                or any(
                    not 0 <= s["negative"] <= 6
                    or not isfinite(s["projection"])
                    or not isclose(sqrt(fsum(t * t for t in s["rms"].values())), s["rms_norm"])
                    or s["norm"] > s["rms_norm"] * (1 + 1e-12)
                    for s in components.values()
                )
            ):
                raise ValueError("invalid objective summary")
    # The two changes cover different exposure intervals. Clock includes the new periods.
    extra = spec.config().model.additions()
    if (
        set(candidate) != set(control) | {"refiner"}
        or any(
            candidate[k]["parameters"]
            != c["parameters"]
            + (extra["clock.periods"][0] * extra["clock.periods"][1] if k == "clock" else 0)
            for k, c in control.items()
        )
        or v["control"]["origin"] == v["candidate"]["origin"]
        or v["control"]["updates"] != v["candidate"]["updates"]
        or len(set(v["control"]["updates"])) != 6
        or any(not spec.BASE < u <= spec.END for u in v["control"]["updates"])
    ):
        raise ValueError("unmatched parameter reference")
