"""Interim screens are correlated engineering observations. Never select a checkpoint with them."""

from collections import Counter
from statistics import fmean

from cahokia.iii.artifacts import check, read_json
from scripts import iii_extension_report as health
from scripts.deliberation import custody as previous
from scripts.iii_compositional_report import FIGURES, require


def historical():
    return check(
        read_json(FIGURES / "iii-deliberation-training.json"),
        "8e05fecb96dbf39194da2ce69ca296fcad8f747e15796d18743662718791bc7a",
    )["health"]


def nearest(sequence, update):
    return min(sequence, key=lambda row: (abs(row["update"] - update), row["update"]))


def compare(old, new):
    """Pair exactly the same presentations, selecting the reference by time-independent update distance."""
    require(
        health.health_sample(old, old) == health.health_sample(old, new),
        "different prompts or documents",
    )
    groups = {}

    def success(row):
        return bool(row["exact"] and (row["robust"] if row["required"] else not row["called"]))

    first = {x["scenario"]: x for x in old["roots"]}
    for root in new["roots"]:
        before = first[root["scenario"]]
        pairs = {v["member"]: v for v in before["rows"] if v["condition"] == "autonomous"}
        for t in root["rows"]:
            if t["condition"] != "autonomous":
                continue
            s = pairs.pop(t["member"])
            require(t["required"] == s["required"], "different task")
            mode = "required" if t["required"] else "direct"
            group = groups.setdefault(mode + "/" + root["family"], Counter())
            left, right = success(s), success(t)
            group.update(
                n=1,
                before=left,
                after=right,
                gains=right > left,
                losses=right < left,
                ties=left == right,
            )
        require(not pairs, "missing autonomous observation")
    return {k: dict(v) for k, v in groups.items()}


def measure(review, history):
    screen = health.sample(review)
    control = nearest(history, screen["update"])
    key = control["update"]
    (path,) = list((previous.folder() / "periodic").glob(f"*-{key}.json"))
    stored = check(read_json(path), control["receipt"])["review"]
    require(
        all(control[k] == v for k, v in health.sample(stored).items()),
        "different III.2 health record",
    )
    screen.update(nearby=key, paired=compare(stored, review))
    clock = [
        row["marker"]
        for root in review["roots"]
        if root["family"] == "time"
        for row in root["rows"]
        if row["condition"] == "autonomous" and not row["required"]
    ]
    require(len(clock) == 4, "wrong clock subset")
    screen["clock_marker"] = dict(mean=fmean(clock), minimum=min(clock), maximum=max(clock))
    verify(screen, history)
    return screen


def verify(v, history):
    source = nearest(history, v["update"])
    names = v["false_cases"]
    clock = v["clock_marker"]
    require(
        v["nearby"] == source["update"]
        and len(set(names)) == len(names) == v["false"]
        and set(names) <= health.DIRECT_MEMBERS
        and 0 <= clock["minimum"] <= clock["mean"] <= clock["maximum"] <= 1
        and 0 <= v["joint"] <= v["supported"] <= v["calls"] <= 23
        and 0 <= v["exact"] <= 24
        and 0 <= v["clean"] <= 18 - v["false"],
        "invalid health sample",
    )
    r = v["routing"]
    health.check_routing(
        r, (4, 14, 23), (r["binding"]["calls"], r["other_direct"]["calls"], v["calls"])
    )
    require(r["binding"]["calls"] + r["other_direct"]["calls"] == v["false"], "false calls differ")
    totals = dict(direct=Counter(), required=Counter())
    for name, cell in v["paired"].items():
        task, family = name.split("/")
        n = cell["n"]
        require(
            n == cell["gains"] + cell["losses"] + cell["ties"]
            and 0 <= cell["before"] <= n
            and 0 <= cell["after"] <= n
            and 0 <= cell["gains"] <= min(cell["after"], n - cell["before"])
            and 0 <= cell["losses"] <= min(cell["before"], n - cell["after"])
            and cell["after"] - cell["before"] == cell["gains"] - cell["losses"],
            "unmatched outcome change",
        )
        totals[task].update(cell)
    for key, metric, expected in (("direct", "clean", 18), ("required", "joint", 23)):
        t = totals[key]
        require(
            t["n"] == expected and t["before"] == source[metric] and t["after"] == v[metric],
            "unmatched health margins",
        )


def early(rows, controls):
    """Retain the comparison requested during the first guard stop. Procedure prompts differ."""
    from scripts.iii_compositional_report import measured
    from scripts.deliberation import spec

    n = 52688 - spec.BASE
    require(rows[n - 1]["update"] == controls[n - 1]["update"] == 52688, "wrong stop boundary")
    return {
        model: [
            measured(records[start:end])
            for start, end in ((0, 1600), (1600, 3200), (3200, n), (0, n))
        ]
        for model, records in (("previous", controls), ("candidate", rows))
    }


def check_series(d):
    from math import isclose

    sequence = historical()
    previous = 49161
    for s in d["periodic"]:
        verify(s, sequence)
        require(
            previous < s["update"] < d["through"] and s["decoding"] > 0 and s["documents"] > 0,
            "out of order or untimed screen",
        )
        previous = s["update"]
    require(
        previous >= 51922 and d["periodic"][0]["update"] == 50365, "missing interim observation"
    )
    require(set(d["early"]) == {"previous", "candidate"}, "missing control")
    series = dict(d["early"])
    if "effective_early" in d:
        series["physical"] = d["effective_early"]
    for model, windows in series.items():
        for part, count in zip(windows, (1440, 1440, 294, 3174), strict=True):
            require(
                part["natural"]["n"] == 4096 * count
                and all(v["mean"] == v["nll"] / v["n"] for v in part.values()),
                "inconsistent interim measurements",
            )
        for k, v in windows[-1].items():
            require(
                sum(block[k]["n"] for block in windows[:-1]) == v["n"]
                and isclose(sum(block[k]["nll"] for block in windows[:-1]), v["nll"]),
                "inconsistent interim windows",
            )
            if model == ("physical" if "effective_early" in d else "candidate"):
                for i, part in enumerate(windows[:2]):
                    group = d["trends"][4 * i : 4 * i + 4]
                    require(
                        sum(item["losses"][k]["n"] for item in group) == part[k]["n"]
                        and isclose(
                            sum(item["losses"][k]["nll"] for item in group), part[k]["nll"]
                        ),
                        "interim losses changed",
                    )
