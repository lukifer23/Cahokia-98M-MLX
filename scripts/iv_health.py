"""Read committed pretraining diagnostics from the reporting checkout. No model or GPU."""

from collections import Counter, defaultdict
import argparse
import json
import math
from pathlib import Path

import numpy as np

from cahokia.iv.spec import inventory, MODEL, GROUPS
from scripts.iv_progress import CHANGE, FIGURES, Window, check, checked, measurement, read
from cahokia.iv.grounding import CONTRASTS, grounded
from cahokia.iv.repair_material import event_rows, root as amended_folder, BOUNDARY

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


def check_assignment_masks(examples, batch):
    """Independent all-pairs construction on packed occurrence IDs, never supplied to the model."""
    order = np.arange(32)
    ids = np.full((len(examples), 32), 50, dtype=np.int32)
    roles = np.full((len(examples), 3), -1, dtype=np.int32)
    for i, row in enumerate(examples):
        n = len(row.entities)
        spans = row.request.extraction.spans
        if (
            n != len(spans)
            or any(
                s.index != j or s.token_end - 1 != batch["prompt"]["at"][i, j]
                for j, s in enumerate(spans)
            )
            or not np.array_equal(batch["prompt"]["known"][i, :32], order < n)
        ):
            raise ValueError("unaligned occurrence")
        ids[i, :n] = row.entities
        if row.direct >= 0:
            roles[i, 0] = row.direct
        if row.program:
            op, a, b = row.program[0]
            roles[i, 1] = a if a < 32 else -1
            roles[i, 2] = b if b < 32 and op != 1 else -1

    live = ids < 50
    eligible = live[:, :, None] & live[:, None, :] & (order[None, :] < order[:, None])
    same = np.where(eligible, ids[:, :, None] == ids[:, None, :], -1)
    prior = np.max(np.where(same == 1, order, -1), axis=-1)
    previous = np.where(live, np.where(prior < 0, 32, prior), -1)
    original = ~np.any(same == 1, axis=-1)
    current = ~np.any(same == 1, axis=1)
    version = np.where(live[:, :, None], np.stack((original, current), -1), -1)
    for name, values in (
        ("same", same),
        ("previous", previous),
        ("version", version),
        ("role", roles),
    ):
        if not np.array_equal(values, batch[name]):
            raise ValueError(f"assignment mask mismatch: {name}")
    return int(np.sum(same == 1)), int(np.sum(prior >= 0))


def check_binding(rows, material):
    """Audit a small range of committed training events without a forward pass."""
    from hashlib import sha256
    from cahokia.iii.config import canonical
    from cahokia.iv.batch import supervision
    from cahokia.iv.campaign import file_hash
    from cahokia.iv.material import event_batch, location, PACK
    from cahokia.iv.schedule import Work

    observed = Window()
    amended = None
    files = set()
    pos = repeats = negatives_only = 0
    negative_loss = 0.0
    for r in rows:
        item = Work(
            r["stream"],
            r["phase"],
            r["index"],
            r["depth"],
            r["context"],
            "prefix_action" in r["counts"],
        )
        key = f"phase-{item.phase}-{item.index // PACK:04}.pack"
        revised = r["update"] > BOUNDARY.update
        if revised and amended is None:
            amended = checked(amended_folder() / "manifest.json", CHANGE["material"])
            if amended["base"] != material["identity"]:
                raise ValueError("mismatched original material")
        source = amended if revised else material
        path = (amended_folder() if revised else location()) / key
        if path not in files:
            if file_hash(path) != source["files"][key]:
                raise ValueError("changed event pack")
            files.add(path)
        examples = (event_rows if revised else event_batch)(item.phase, item.index)
        h = sha256(canonical([item.identity, material["corpus"]]))
        if revised:
            h.update(canonical(amended["identity"]))
        h.update(canonical([example.record() for example in examples]))
        batch, counts = (grounded if revised else supervision)(
            examples, item.context, depth=item.depth
        )
        if h.hexdigest() != r["work"] or any(r["counts"][k] != v for k, v in counts.items()):
            raise ValueError("different committed work or supervised counts")
        pairs, changed = check_assignment_masks(examples, batch)
        pos += pairs
        repeats += changed
        if not pairs and counts["same"]:
            negatives_only += counts["same"]
            negative_loss += counts["same"] * r["losses"]["same"]
        observed.observe(r)
    summary = observed.summary()
    keys = ("same", "previous", "version", "role")
    return dict(
        event_updates=observed.rows,
        packs=len(files),
        presentations=observed.labels["presentations"],
        positives=pos,
        repeated_assignments=repeats,
        all_negative_pairs=negatives_only,
        all_negative_loss=negative_loss / negatives_only if negatives_only else None,
        labels={k: observed.labels[k] for k in keys},
        losses={k: summary["losses"][k] for k in keys},
    )


def grounding(w):
    """Same-request counts on events with the corrected objective only."""
    c, s = w.labels, w.signals
    fields = dict(
        predecessor_correct="linked",
        false_link="singleton_or_first",
        both_revised="revised",
        original_revised="revised",
        current_revised="revised",
        both_unchanged="unchanged",
        anchor_correct="named",
        anchor_saturated="named",
        lookup_correct="direct_address",
        lookup_nonliteral="direct_address",
        ordered_pair="ordered_first",
        ordered_op_pair="ordered_first",
        first_op="calls",
        first_correct="calls",
        unavailable_exact="unavailable",
        invalid_exact="invalid",
        ok_exact="read_ok",
        true_call="calls",
        last_write_correct="eighth",
    )
    rates = {k: [int(s[k]), c[name]] for k, name in fields.items()}
    rates["false_call"] = [int(s["false_call"]), c["route"] - c["calls"]]
    for kind in CONTRASTS:
        total = c["contrast_" + kind]
        if total % 2:
            raise ValueError("unpaired contrast")
        rates["both_" + kind] = [int(s["both_" + kind]), total // 2]
    positives = int(s["positive_pairs"])
    losses = {
        "balanced_previous": "previous",
        "balanced_version": "version",
        "grounded_role": "role",
        "grounded_same": "same",
    }
    return dict(
        first=w.start["update"],
        last=w.end["update"],
        applications=w.rows,
        rates=rates,
        same_pairs=positives,
        pairs=c["same"],
        slot_cosine=s["slot_cosine_sum"] / c["same"],
        positive_mean=s["positive_probability_sum"] / positives if positives else None,
        negative_mean=(s["pair_probability_sum"] - s["positive_probability_sum"])
        / (c["same"] - positives),
        adjusted_losses={k: s[k] / c[target] for k, target in losses.items() if c[target]},
        raw_losses=w.summary()["losses"],
        clipped=w.stats["clipped"],
        norm=distribution(w.norms),
        synchronized=w.stats["synchronized"],
        cold=w.stats["cold"],
    )


class Diagnostics:
    def __init__(self, binding_windows=()):
        self.binding = {}
        for start, stop in binding_windows:
            if start < 1 or stop < start:
                raise ValueError("invalid binding window")
            self.binding[start, stop] = []
        self.groups = defaultdict(Group)
        self.parameters = sizes()
        self.repair = defaultdict(Group)
        self.end = None

    def observe(self, r):
        n, stream = r["update"], r["stream"]
        if self.end is None:
            self.end = n
        if stream == "event" and n > BOUNDARY.update:
            self.repair["all"].add(r)
            if n <= BOUNDARY.update + 256:
                self.repair["first_256"].add(r)
            elif n <= BOUNDARY.update + 512:
                self.repair["second_256"].add(r)
            if n <= BOUNDARY.update + BOTH:
                self.repair["first_2048"].add(r)
            if n > self.end - BOTH and self.end >= BOUNDARY.update + 2 * BOTH:
                self.repair["recent_2048"].add(r)
        if stream == "event":
            for (first, last), group_rows in self.binding.items():
                if first <= n <= last:
                    group_rows.append(r)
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
            if n > BOUNDARY.update and stream == "event":
                self.groups["grounded", stream].add(r)
                if r["phase"] == 1:
                    shape = shape.replace("phase-1/", "phase-1-grounded/")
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
        stats = {}
        if self.repair:
            stats["grounding"] = {k: grounding(v) for k, v in self.repair.items()}
        if self.binding:
            from cahokia.iv.material import location

            material = checked(location() / "manifest.json", d["material"])
            if material["corpus"] != d["corpus"] or any(b > self.end for _, b in self.binding):
                raise ValueError("invalid binding inputs")
            stats["binding_windows"] = [
                dict(first=a, last=b, **check_binding(rows[::-1], material))
                for (a, b), rows in self.binding.items()
            ]
        return dict(
            **stats,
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
    for b in h.get("binding_windows", []):
        w = b["labels"]
        if not (
            1 <= b["first"] <= b["last"] <= h["position"]
            and 0 < b["event_updates"] <= b["last"] - b["first"] + 1
            and b["presentations"] == 16 * b["event_updates"]
            and w["version"] == 2 * w["previous"]
            and 0 <= b["repeated_assignments"] <= min(w["previous"], b["positives"])
            and b["positives"] + b["all_negative_pairs"] <= w["same"]
            and (b["all_negative_loss"] is None) == (b["all_negative_pairs"] == 0)
            and all(math.isfinite(v) and v >= 0 for v in b["losses"].values())
        ):
            raise ValueError("binding window")
    amended = d["events"]["applications"] - BOUNDARY.events
    if amended > 0:
        measures = h["grounding"]
        c = d["totals"]
        all_events = measures["all"]
        event = d["grounded_events"]
        after = groups["grounded"]["event"]
        if after["labels"] != event["counts"] or after["applications"] != amended:
            raise ValueError("wrong grounded exposure")
        close(after["synchronized"], all_events["synchronized"])
        close(event["synchronized"], after["synchronized"])
        close(after["preclip"]["mean"], event["preclip_mean"])
        close(after["clipping"]["count"], all_events["clipped"])
        for name, share in event["mean_squared_gradient_share"].items():
            close(after["components"][name]["share"], share)
        for key, old in (
            ("first_correct", "first"),
            ("true_call", "recall"),
            ("false_call", "false_call"),
            ("last_write_correct", "eighth"),
        ):
            if all_events["rates"][key] != event["teacher"].get(old, [0, 0]):
                raise ValueError("grounding disagrees with teacher measurements")
        if all_events["applications"] != amended:
            raise ValueError("wrong amended event coverage")
        if d["position"] >= BOUNDARY.update + 512:
            left, right = measures["first_256"], measures["second_256"]
            if not (
                left["last"] <= BOUNDARY.update + 256 < right["first"]
                and right["last"] <= BOUNDARY.update + 512
                and left["applications"] + right["applications"] == 85
            ):
                raise ValueError("overlapping restart windows")
        if d["position"] >= BOUNDARY.update + 2 * BOTH:
            if not measures["first_2048"]["last"] < measures["recent_2048"]["first"]:
                raise ValueError("overlapping corrected training windows")
        for name, w in measures.items():
            r = w["rates"]
            if (
                not BOUNDARY.update < w["first"] <= w["last"] <= d["position"]
                or any(not (0 <= a <= b) for a, b in r.values())
                or not 0 <= w["same_pairs"] <= w["pairs"]
                or not -1.00001 <= w["slot_cosine"] <= 1.00001
                or r["both_revised"][0] > min(r["original_revised"][0], r["current_revised"][0])
                or r["ordered_op_pair"][0] > r["ordered_pair"][0]
                or r["lookup_correct"][0] + r["lookup_nonliteral"][0] > r["lookup_correct"][1]
                or r["first_correct"][0] > r["first_op"][0]
                or r["false_call"][1]
                + r["invalid_exact"][1]
                + r["unavailable_exact"][1]
                + r["ok_exact"][1]
                != 16 * w["applications"]
                or not 0 <= w["clipped"] <= w["applications"]
                or any(not math.isfinite(v) or v < -1e-5 for v in w["adjusted_losses"].values())
            ):
                raise ValueError("incorrect grounding tally " + name)
        r = all_events["rates"]
        for field, key in (
            ("predecessor_correct", "linked"),
            ("false_link", "singleton_or_first"),
            ("both_revised", "revised"),
            ("both_unchanged", "unchanged"),
            ("lookup_correct", "direct_address"),
            ("anchor_correct", "named"),
            ("ordered_pair", "ordered_first"),
            ("invalid_exact", "invalid"),
            ("unavailable_exact", "unavailable"),
            ("ok_exact", "read_ok"),
        ):
            if r[field][1] != c[key]:
                raise ValueError("amended denominator " + field)
        if any(2 * r["both_" + key][1] != c.get("contrast_" + key, 0) for key in CONTRASTS):
            raise ValueError("inconsistent linked pairs")
    return h["position"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, help="write reports to this existing private directory"
    )
    parser.add_argument(
        "--binding-window",
        type=int,
        nargs=2,
        action="append",
        default=[],
        metavar=("FIRST", "LAST"),
        help="audit assignment masks on this saved interval",
    )
    args = parser.parse_args()
    if args.binding_window and not args.capture:
        parser.error("binding audit requires --capture")
    if args.capture:
        analysis = Diagnostics(args.binding_window)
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
