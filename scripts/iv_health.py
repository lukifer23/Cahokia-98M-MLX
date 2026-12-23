"""Read committed pretraining diagnostics from the reporting checkout. No model or GPU."""

from collections import Counter, defaultdict
import argparse
import json
import math
from pathlib import Path

import numpy as np

from cahokia.iv.spec import inventory, MODEL, GROUPS
from scripts.iv_progress import FIGURES, Window, check, measurement, read

SHARED = 1024
BOTH = 2048  # Event application 256, checked against the committed clocks.
RATES = [0.015, 0.001, 0.001, 0.0006]


def sizes():
    # Mirror optimize.component without importing Metal in the reporting process.
    result = Counter()
    for name, (_, shape, _) in inventory()[0].items():
        root, _, leaf = name.partition(".")
        if name in {
            "answer.gain",
            "answer.output",
            "answer.route",
            "interface.carry",
            "interface.periods",
        }:
            root = name
        elif root == "blocks":
            index = int(leaf.partition(".")[0])
            root = "shared" if index in (MODEL.shared_start, MODEL.shared_start + 1) else "outer"
        result[root] += math.prod(shape)
    return dict(result)


def distribution(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size or not np.all(np.isfinite(x)):
        raise ValueError("missing or nonfinite observations")
    quantiles = np.quantile(x, [0, 0.01, 0.05, 0.10, 0.5, 0.9, 0.95, 0.99, 1])
    return dict(
        zip(
            ("min", "p01", "p05", "p10", "median", "p90", "p95", "p99", "max"),
            quantiles.tolist(),
            strict=True,
        ),
        mean=float(x.mean()),
    )


class Group(Window):
    """Summarize norms within one stream. Motion is sampled independently of gradients."""

    def __init__(self):
        super().__init__()
        self.norms = []
        self.clips = []
        self.squares = Counter()
        self.zero = Counter()
        self.motion = defaultdict(list)
        self.at_zero = Counter()
        self.end = None
        self.peak_event = None
        self.low = [math.inf] * 4
        self.high = [0.0] * 4

    def add(self, r):
        self.observe(r)
        if r["stream"] == "event" and (
            self.peak_event is None or self.peak_event["norm"] < r["preclip"]
        ):
            dominant = max(r["gradients"], key=r["gradients"].get)
            self.peak_event = dict(
                update=r["update"],
                norm=r["preclip"],
                loss=r["loss"],
                largest=dominant,
                share=(r["gradients"][dominant] / r["preclip"]) ** 2,
                motion_sampled=bool(r.get("weight_delta")),
            )
        self.norms.append(r["preclip"])
        self.clips.append(r["clip"])
        for name, norm in r["gradients"].items():
            self.squares[name] += norm**2
            self.zero[name] += int(norm == 0)
        for name, (weight, change) in r.get("weight_delta", {}).items():
            if weight:
                self.motion[name].append(change / weight)
            else:
                self.at_zero[name] += 1
        self.start = {k: r[k] for k in ("update", "clocks", "rates")}
        self.end = self.end or self.start  # Journal is newest first.
        for i, lr in enumerate(r["rates"]):
            self.low[i] = min(self.low[i], lr)
            self.high[i] = max(self.high[i], lr)

    def result(self, parameters):
        w = self.summary()
        rows = self.rows
        signals = {}
        for name, squared in self.squares.items():
            values = self.motion[name]
            info = dict(
                share=w["mean_squared_gradient_share"][name],
                rms=math.sqrt(squared / (rows * parameters[name])),
                zero_gradients=self.zero[name],
            )
            if values:
                info["update_ratio"] = dict(
                    samples=len(values),
                    zero=values.count(0),
                    mean=sum(values) / len(values),
                    max=max(values),
                )
            if self.at_zero[name]:
                info["zero_weight_samples"] = self.at_zero[name]
            signals[name] = info
        teacher = w["teacher"]
        if "operation" in teacher:
            correct = teacher["operation"][0]
            teacher["joint_given_correct_operation"] = [teacher["write"][0], correct]
        return dict(
            start=self.start,
            end=self.end,
            min_rates=self.low,
            max_rates=self.high,
            applications=rows,
            preclip=distribution(self.norms),
            clipping=dict(
                count=w["clipped"],
                fraction=w["clipped"] / rows,
                multiplier=distribution(self.clips),
            ),
            **(dict(event_tail=event_tail(self.norms, self.peak_event)) if self.peak_event else {}),
            components=signals,
            labels=w["counts"],
            losses=w["losses"],
            teacher=teacher,
            synchronized=w["synchronized"],
            optimizer=w["optimizer"],
            cold=w["cold"],
            cold_seconds=self.stats["cold_seconds"],
            default_call_probability=self.signals["mean_call_sum"] / self.labels["route"]
            if self.labels["route"]
            else None,
        )


def event_tail(norms, peak):
    # Entries arrive newest first. Do not treat missing successors as recovery.
    chronological = np.asarray(norms[::-1], dtype=np.float64)
    high = chronological > 300
    above = np.flatnonzero(high)
    following = above[above + 1 < len(chronological)] + 1
    i = len(norms) - 1 - norms.index(peak["norm"])
    return dict(
        over_100=int(np.sum(chronological > 100)),
        over_300=len(above),
        with_successor=len(following),
        successor_over_100=int(np.sum(chronological[following] > 100)),
        successor_over_300=int(np.sum(high[following])),
        peak=peak,
        next_four=chronological[i + 1 : i + 5].tolist(),
    )


class Diagnostics:
    def __init__(self):
        self.groups = defaultdict(Group)
        self.parameters = sizes()
        self.end = None

    def observe(self, r):
        n, stream = r["update"], r["stream"]
        if self.end is None:
            self.end = n
        if n == BOTH and r["clocks"] != [BOTH, BOTH, BOTH, 256]:
            raise ValueError("unexpected event warmup")
        if n in (SHARED, BOTH):
            count = 3 if n == SHARED else 4
            if not np.allclose(r["rates"][:count], RATES[:count], rtol=1e-6, atol=0):
                raise ValueError("warmup rates")
        if not math.isclose(
            sum(x * x for x in r["gradients"].values()), r["preclip"] ** 2, rel_tol=2e-6
        ):
            raise ValueError("norm partition")
        if r["gradients"].keys() - self.parameters.keys():
            raise ValueError("component inventory")
        if r.get("weight_delta") and r["weight_delta"].keys() != r["gradients"].keys():
            raise ValueError("motion partition")
        group = "shared_ramp" if n <= SHARED else "event_ramp" if n <= BOTH else "post"
        self.groups[group, stream].add(r)
        if group == "post":
            prefix = "/generated" if "prefix_action" in r["counts"] else ""
            shape = f"phase-{r['phase']}/{r['context']}/depth-{r['depth']}{prefix}"
            self.groups[shape, stream].add(r)
            if n <= 2 * BOTH:
                self.groups["first_2048", stream].add(r)
            if self.end >= 3 * BOTH and n > self.end - BOTH:
                self.groups["recent_2048", stream].add(r)

    def report(self, d):
        if self.end != d["position"] or self.end < 3 * BOTH:
            raise ValueError("require two nonoverlapping windows after both warmups")
        groups = defaultdict(dict)
        for (key, stream), stat in self.groups.items():
            groups[key][stream] = stat.result(self.parameters)
        return dict(
            version=2,
            generation=d["generation"],
            position=self.end,
            optimizer_groups=list(GROUPS),
            parameters=self.parameters,
            windows=dict(groups),
        )


def validate(h, d):
    def close(a, b):
        if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-10):
            raise ValueError("health aggregate does not reconcile")

    if h["parameters"] != sizes() or (h["generation"], h["position"]) != (
        d["generation"],
        check(d),
    ):
        raise ValueError("wrong health inputs")
    groups = h["windows"]
    for stream, full in (("event", d["events"]), ("text", d["text"])):
        spans = [groups[key][stream] for key in ("shared_ramp", "event_ramp", "post")]
        for expected, parts in (
            (full, spans),
            (
                spans[-1],
                [
                    v[stream]
                    for key, v in groups.items()
                    if key.startswith("phase-") and stream in v
                ],
            ),
        ):
            n = expected["applications"]
            if sum(w["applications"] for w in parts) != n:
                raise ValueError("missing group")
            close(sum(w["synchronized"] for w in parts), expected["synchronized"])
            close(
                sum(w["clipping"]["count"] for w in parts),
                expected["clipped"] if expected is full else expected["clipping"]["count"],
            )
            labels = expected["counts"] if expected is full else expected["labels"]
            if sum((Counter(w["labels"]) for w in parts), Counter()) != Counter(labels):
                raise ValueError("missing label")
            for k, v in expected["losses"].items():
                close(
                    sum(w["losses"].get(k, 0) * w["labels"].get(k, 0) for w in parts), v * labels[k]
                )
            for k, v in expected["teacher"].items():
                for i in (0, 1):
                    close(sum(w["teacher"].get(k, [0, 0])[i] for w in parts), v[i])
            for k in full["mean_squared_gradient_share"]:
                close(
                    sum(w["components"][k]["share"] * w["applications"] for w in parts) / n,
                    full["mean_squared_gradient_share"][k]
                    if expected is full
                    else expected["components"][k]["share"],
                )
        for key, field in (("preclip", "preclip_mean"), ("multiplier", "mean_clip")):
            close(
                sum(
                    (w if key == "preclip" else w["clipping"])[key]["mean"] * w["applications"]
                    for w in spans
                ),
                full[field] * full["applications"],
            )
        for k, sample in full["sampled_relative_motion"].items():
            ratios = [
                w["components"][k]["update_ratio"]
                for w in spans
                if "update_ratio" in w["components"][k]
            ]
            close(sum(r["samples"] for r in ratios), sample["samples"])
            close(sum(r["samples"] * r["mean"] for r in ratios), sample["samples"] * sample["mean"])
        for name, g in groups.items():
            if stream not in g:
                continue
            w = g[stream]
            if name.endswith("_2048") and not (
                w["start"]["update"] > BOTH and w["end"]["update"] <= d["position"]
            ):
                raise ValueError("overlap with warmup")
            for dist in (w["preclip"], w["clipping"]["multiplier"]):
                values = [
                    dist[k]
                    for k in ("min", "p01", "p05", "p10", "median", "p90", "p95", "p99", "max")
                ]
                if values != sorted(values) or not 0 < values[0] <= dist["mean"] <= values[-1]:
                    raise ValueError("invalid distribution")
            if stream == "event" and h["version"] >= 2:
                tail = w["event_tail"]
                peak = tail["peak"]
                close(peak["norm"], w["preclip"]["max"])
                if not (
                    0
                    <= tail["successor_over_300"]
                    <= tail["successor_over_100"]
                    <= tail["with_successor"]
                    <= tail["over_300"]
                    <= tail["over_100"]
                    <= w["applications"]
                    and tail["over_300"] - tail["with_successor"] <= 1
                    and bool(tail["over_100"]) == (peak["norm"] > 100)
                    and bool(tail["over_300"]) == (peak["norm"] > 300)
                    and 0 < peak["share"] <= 1.00001
                    and peak["largest"] in w["components"]
                    and w["start"]["update"] <= peak["update"] <= w["end"]["update"]
                    and len(tail["next_four"]) <= 4
                    and all(0 < x <= peak["norm"] for x in tail["next_four"])
                ):
                    raise ValueError("event tail")
            if w["clipping"]["multiplier"]["max"] > 1:
                raise ValueError("invalid clip")
            close(w["clipping"]["fraction"] * w["applications"], w["clipping"]["count"])
            close(sum(v["share"] for v in w["components"].values()), 1)
    for name in ("first_2048", "recent_2048"):
        if sum(w["applications"] for w in groups[name].values()) != BOTH:
            raise ValueError("wrong window size")
    return h["position"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, help="write reports to this existing private directory"
    )
    args = parser.parse_args()
    if args.capture:
        analysis = Diagnostics()
        d = measurement(observe=analysis.observe)
        h = analysis.report(d)
        validate(h, d)
        for name, body in (("iv-progress", d), ("iv-health", h)):
            (args.capture / (name + ".json")).write_text(
                json.dumps(body, sort_keys=True, allow_nan=False, indent=2) + "\n"
            )
    else:
        print(
            "Verified health at",
            validate(read(FIGURES / "iv-health.json"), read(FIGURES / "iv-progress.json")),
        )


if __name__ == "__main__":
    main()
