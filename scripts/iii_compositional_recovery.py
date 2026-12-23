"""Reconcile sealed work, the original timing record and the numerical training path."""

from collections import Counter
from math import isclose, isfinite, prod
from statistics import fmean

from cahokia.iii.artifacts import SHA, check, read_json
from cahokia.iii.config import fingerprint
from scripts import iii_compositional_report as report
from scripts import iii_compositional_progress as status, iii_compositional_health as health
from scripts.compositional import reconstitution as repair, release, teacher
from scripts.confluence_analysis import concentration, training
from scripts.deliberation import spec
from scripts.iii_compositional_report import require


def interim(x):
    """Freeze the first two screens and the original losses that informed the stop review."""
    n = repair.APPLIED - spec.BASE
    prefix = x.trail.rows[:n]
    old = x.frozen.trail.rows[:n]
    history = health.historical()
    screens = []
    for r in prefix:
        if r["health"]:
            path = x.folder / "periodic" / f"{r['ledger']}-{r['update'] - 1}.json"
            v = check(read_json(path), r["health"])["review"]
            screens.append(health.measure(v, history))
    for clock, screen in zip(report.timing.health_clocks(x.folder, prefix), screens, strict=True):
        require(clock["update"] == screen["update"], "unmatched screen")
        screen.update(report.select(clock, "documents", "decoding"))
    require(
        all(
            a["lr_fraction"] == b["lr_fraction"]
            and a["depth"] == b["depth"]
            and a["stream"] == b["stream"]
            and (a["work"] == b["work"]) == (a["stream"] == "text")
            for a, b in zip(prefix, old, strict=True)
        ),
        "different early work",
    )
    return dict(
        through=repair.APPLIED,
        periodic=screens,
        trends=report.trends(prefix),
        early=health.early(prefix, old),
    )


def interval(stage):
    return {"recovery": repair.PRESSURE, "power": repair.POWER}[stage]


def abandoned(folder, plan, failure):
    """A failed reconstruction has no scientific successor, even if its journal is long."""
    from cahokia.iii.manager import receipts

    section = repair.interval_for(plan)
    i = failure["ledger"]
    root = folder / "reexecution"
    path = root / "steps" / f"{i}.jsonl"
    before = list(receipts(folder / "steps" / f"{section.stop}.jsonl"))[
        -(section.applied - section.saved) :
    ]
    rows = list(receipts(path))
    sample = failure["latest_sample"]
    b = plan["boundary"]
    require(
        section == repair.POWER
        and failure["detail"] == "AC disconnected"
        and sample["on_ac"] is False
        and failure["samples"][-1]["at"] < sample["at"]
        and not (root / f"{i}.json").exists()
        and not (root / f"{i}-state.json").exists()
        and fingerprint(b) == section.boundary
        and b["tail"] == [r["identity"] for r in before]
        and fingerprint([r["work"] for r in before]) == section.work
        and path.resolve() == path
        and 0 < len(rows) < len(before)
        and rows[0]["previous"] == before[0]["previous"]
        and all(
            v["ledger"] == i
            and v["decision"] == plan["identity"]
            and v["original"] == before[j]["identity"]
            and v["update"] == section.saved + j + 1
            for j, v in enumerate(rows)
        ),
        "wrong interrupted physical journal",
    )
    summary = repair.compare_all(before[: len(rows)], rows, spec.config())
    return dict(
        through=rows[-1]["update"],
        journal=rows[-1]["identity"],
        count=len(rows),
        positions=0,
        work=section.work,
        on_ac=sample["on_ac"],
        synchronized=summary["synchronized"],
        streams=dict(Counter(v["stream"] for v in rows)),
        exact=summary["exact"],
        first_difference=summary["first_difference"],
        changes=summary["changed"],
    )


def verify_abandoned(row, prior):
    section = repair.POWER
    a = row["abandoned"]
    end = a["through"]
    n = end - section.saved
    text = status.position(end).text_steps - status.position(section.saved).text_steps
    require(
        row["fault"] == "AC disconnected"
        and row["job"] == "train"
        and row["start"] == row["applied"] == row["goal"] == section.applied
        and row["durable"] == section.saved
        and row["schedule"] == fingerprint([])
        and row["maximum"] == repair.SECONDS
        and row["serialized"] == []
        and row["periodic"] == []
        and row["restored"] == row["checkpoint"]
        and row["id"] > section.replay
        and prior["id"] == section.stop
        and all(prior[k] == row[k] for k in ("checkpoint", "continuity", "tail_digest", "pending"))
        and a["on_ac"] is False
        and a["positions"] == 0
        and 0 < n == a["count"] < row["pending"]
        and a["work"] == section.work
        and SHA.fullmatch(a["journal"])
        and a["streams"] == dict(text=text, event=n - text)
        and 0 < a["synchronized"] < row["seconds"]
        and set(a["changes"]) <= set(repair.NUMERICAL)
        and all(0 < k <= n - a["exact"] for k in a["changes"].values())
        and 0 <= a["exact"] <= n
        and n - a["exact"] <= sum(a["changes"].values())
        and (
            (not a["changes"] and a["first_difference"] is None)
            or (
                a["changes"]
                and section.saved < a["first_difference"] <= section.saved + a["exact"] + 1
            )
        ),
        "inconsistent interrupted reconstruction",
    )


def collect(x, section=repair.PRESSURE):
    actual = repair.audit(x, section)
    original = repair.original(x, section)
    ledger = actual[-1]["ledger"]
    p = x.history.attempts[ledger]
    d = release.evidence(ledger, p)["data"]
    record = check(read_json(x.folder / "reexecution" / f"{ledger}.json"), d["reconstitution"])
    # Reconstruct the objective and the global clipping policy for both records.
    for rows in (original, actual):
        training.gradients(rows)
        for r in rows:
            concentration.terms(r)
    pairs = []
    for v in record["probes"]:
        groups = Counter()
        for name, values in v["changed"].items():
            groups[name.split(".")[0]] += values["count"]
        pairs.append(
            dict(
                update=v["update"],
                seconds=v["seconds"],
                norms=v["norms"],
                groups=dict(groups),
                by_tensor=v["changed"],
                entries=sum(groups.values()),
                leaves=len(v["changed"]),
                maximum=max((q["maximum"] for q in v["changed"].values()), default=0),
            )
        )
    changes = {}
    for key in ("loss", "gradient_norm", "gradient_groups", "losses", "clip_multiplier"):
        changed = [
            prior["update"]
            for prior, new in zip(original, actual, strict=True)
            if prior[key] != new[key]
        ]
        changes[key] = dict(count=len(changed), first=min(changed, default=None))
    movement = []
    for a, b in zip(original, actual, strict=True):
        require(("movement" in a) == ("movement" in b), "displacement sample changed")
        if "movement" in a:
            movement.append(a["movement"] != b["movement"])
    groups = {}
    for stream in ("text", "event"):
        joined = [(a, b) for a, b in zip(original, actual, strict=True) if a["stream"] == stream]
        groups[stream] = {}
        for name in joined[0][0]["gradient_groups"]:
            diff = [abs(a["gradient_groups"][name] - b["gradient_groups"][name]) for a, b in joined]
            groups[stream][name] = dict(
                changed=sum(v > 0 for v in diff), maximum=max(diff), mean=fmean(diff)
            )
    intervals = []
    for j in range(0, len(actual), 50):
        a, b = original[j : j + 50], actual[j : j + 50]
        streams = {}
        for stream in ("text", "event"):
            diff = [
                abs(u["loss"] - v["loss"])
                for u, v in zip(a, b, strict=True)
                if u["stream"] == stream
            ]
            streams[stream] = dict(n=len(diff), mean_absolute=fmean(diff), maximum=max(diff))
        intervals.append(dict(first=a[0]["update"], last=a[-1]["update"], **streams))
    return ledger, dict(
        intervals=intervals,
        **(
            dict(interim=interim(x))
            if section == repair.PRESSURE
            else dict(recovery=report.public("recovery")["identity"])
        ),
        ledger=ledger,
        through=section.applied,
        prior=p["boundary"]["checkpoint"],
        checkpoint=d["checkpoint"],
        work=section.work,
        proof=record["identity"],
        chain=d["chain"],
        journal=record["journal"],
        summary=record["summary"],
        next=record["next"],
        tensors=record["tensors"],
        probes=pairs,
        changes=changes,
        movement=dict(n=len(movement), changed=sum(movement)),
        groups=groups,
        original=report.measured(original),
        actual=report.measured(actual),
        original_seconds=sum(v["synchronized_seconds"] for v in original),
        exposure=dict(sum((Counter(v["exposure"]) for v in actual), Counter())),
        natural=d["natural"],
        positions=0,
    )


def verify_first(d, rows):
    health.check_series(d["interim"])
    require(
        d["interim"]["through"] == repair.APPLIED
        and [v["update"] for v in d["interim"]["periodic"]] == [50365, 51922],
        "changed early screens",
    )
    old = rows[471]
    checks = report.public("progress")["stops"][:2]
    require(
        checks == [old, rows[472]]
        and [rows[i]["evidence"] for i in range(471, 475)] == list(repair.FAILURES)
        and [rows[i]["error"] for i in (473, 474)] == ["ArithmeticError"] * 2
        and all(
            rows[i]["checkpoint"] == d["prior"]
            and rows[i]["continuity"] == d["chain"]
            and rows[i]["tail_digest"] == old["tail_digest"]
            and rows[i]["pending"] == 381
            and rows[i]["applied"] == repair.APPLIED
            for i in range(471, 475)
        )
        and rows[475]["prior"] == repair.PREFIX,
        "different interrupted prefix",
    )


def verify_second(d, rows, accounting):
    prior = report.public("recovery")
    t = prior["accounting"]
    a = repair.POWER
    stop, replay = rows[a.stop], rows[a.replay]
    require(
        d["recovery"] == prior["identity"]
        and "interim" not in d
        and accounting["attempts"][: len(t["attempts"])] == t["attempts"]
        and stop["prior"] == t["after"]["digest"]
        and stop == next(v for v in report.public("progress")["stops"] if v["id"] == a.stop)
        and stop["fault"] == "AC disconnected"
        and stop["restored"] == prior["data"]["checkpoint"]
        and [stop["evidence"], replay["evidence"]] == list(repair.POWER_FAILURES)
        and replay["error"] == "ArithmeticError"
        and replay["serialized"] == []
        and replay["restored"] == d["prior"]
        and replay["start"] == a.applied
        and all(
            r["checkpoint"] == d["prior"]
            and r["continuity"] == d["chain"]
            and r["tail_digest"] == stop["tail_digest"]
            and r["applied"] == a.applied
            and r["durable"] == a.saved
            and r["pending"] == a.applied - a.saved
            for r in (stop, replay)
        )
        and rows[a.replay + 1]["prior"] == repair.POWER_PREFIX,
        "different power stop, predecessor or pending work",
    )


def verify(d, accounting, section=repair.PRESSURE):
    rows = {x["id"]: x for x in accounting["attempts"]}
    job = rows[d["ledger"]]
    if section == repair.PRESSURE:
        verify_first(d, rows)
    elif section == repair.POWER:
        verify_second(d, rows, accounting)
    else:
        raise ValueError("unknown interval")
    old = rows[section.stop]
    n = section.applied - section.saved
    require(
        job["reason"] == "reconstitution"
        and job["id"] == accounting["tail"]
        and job["maximum"] == repair.SECONDS
        and job["reserve"] == 22800
        and job["start"]
        == job["goal"]
        == job["durable"]
        == job["applied"]
        == d["through"]
        == section.applied
        and d["positions"] == 0
        and job["reconstructed"] == n
        and job["schedule"] == fingerprint([])
        and d["work"] == section.work
        and job["restored"] == d["prior"] == old["checkpoint"]
        and job["checkpoint"] == d["checkpoint"] != d["prior"]
        and len(job["saves"]) == 1
        and job["saves"][0] == [section.applied, job["save_seconds"]]
        and 0 < job["save_seconds"] < job["seconds"]
        and all(
            SHA.fullmatch(v)
            for v in [
                d["journal"],
                d["chain"],
                d["proof"],
                d["checkpoint"],
                d["next"]["work"],
                *d["tensors"].values(),
            ]
        )
        and d["journal"] != d["chain"]
        and d["natural"] == status.targets(section.applied)
        and d["next"]["schedule"] == list(status.position(section.applied).next(spec.config()))
        and d["next"]["fraction"] == 1
        and 0 < d["next"]["loss"] < float("inf"),
        "wrong reconstructed save",
    )
    v = d["exposure"]
    teacher.validate_counts(v)
    require(
        v["natural"] == (n - section.events) * 4096
        and v["rows"] == section.events * 16
        and {k: x["n"] for k, x in d["original"].items()}
        == {k: x["n"] for k, x in d["actual"].items()}
        and 0 <= d["movement"]["changed"] <= d["movement"]["n"],
        "unmatched reconstruction exposure",
    )
    for source in (d["original"], d["actual"]):
        for k, m in source.items():
            require(
                isfinite(m["nll"])
                and m["mean"] == (m["nll"] / m["n"] if m["n"] else None)
                and (k not in v or v[k] == m["n"]),
                "wrong loss denominator",
            )
    inventory = spec.config().model.inventory()
    limits = Counter()
    for k, shape in inventory.items():
        limits[k.split(".")[0]] += prod(shape)
    require([p["update"] for p in d["probes"]] == list(section.probes), "missing fixed-state test")
    for pair in d["probes"]:
        counts = Counter()
        for name, values in pair["by_tensor"].items():
            require(
                name in inventory
                and 0 < values["count"] <= prod(inventory[name])
                and 0 < values["maximum"] < float("inf"),
                "invalid gradient differences",
            )
            counts[name.split(".")[0]] += values["count"]
        require(
            counts == pair["groups"]
            and pair["leaves"] == len(pair["by_tensor"])
            and pair["maximum"]
            == max((u["maximum"] for u in pair["by_tensor"].values()), default=0),
            "unreconciled fixed-state differences",
        )
        require(
            pair["entries"] == sum(pair["groups"].values())
            and all(0 < n <= limits[k] for k, n in pair["groups"].items())
            and 0 <= pair["leaves"] <= min(len(inventory), pair["entries"])
            and 0 <= pair["maximum"] < float("inf")
            and (pair["maximum"] > 0) == (pair["leaves"] > 0) == bool(pair["entries"])
            and len(pair["norms"]) == 2
            and all(0 < v < float("inf") for v in pair["norms"])
            and (pair["entries"] or pair["norms"][0] == pair["norms"][1])
            and pair["seconds"] > 0,
            "unmatched repeated gradients",
        )
    summary = d["summary"]
    changed = {k: v["count"] for k, v in d["changes"].items() if v["count"]}
    require(
        set(d["changes"]) == set(repair.NUMERICAL)
        and summary["changed"] == changed
        and max(changed.values(), default=0) <= n - summary["exact"] <= sum(changed.values())
        and all(
            (v["first"] is None) == (v["count"] == 0)
            and (not v["count"] or section.saved < v["first"] <= section.applied - v["count"] + 1)
            for v in d["changes"].values()
        )
        and summary["first_difference"]
        == min((v["first"] for v in d["changes"].values() if v["count"]), default=None)
        and 0 < d["original_seconds"] < old["seconds"]
        and 0 < summary["synchronized"] < job["seconds"] - sum(v["seconds"] for v in d["probes"]),
        "incorrect timing or scientific mismatch count",
    )
    for j, group in zip(range(0, n, 50), d["intervals"], strict=True):
        first = section.saved + j + 1
        last = min(first + 49, section.applied)
        text = status.position(last).text_steps - status.position(first - 1).text_steps
        require(
            (group["first"], group["last"]) == (first, last)
            and group["text"]["n"] == text
            and group["event"]["n"] == last - first + 1 - text,
            "lost trajectory interval",
        )
    for stream, count in (("text", n - section.events), ("event", section.events)):
        part = summary["streams"][stream]
        require(
            part["n"] == count and 0 <= part["clip_switches"] <= part["multiplier"]["changed"],
            "incorrect stream or clipping count",
        )
        losses = [r[stream] for r in d["intervals"]]
        require(
            all(0 <= v["mean_absolute"] <= v["maximum"] for v in losses)
            and isclose(
                sum(v["n"] * v["mean_absolute"] for v in losses) / count,
                part["loss"]["mean_absolute"],
            )
            and max(v["maximum"] for v in losses) == part["loss"]["maximum"],
            "incorrect drift intervals",
        )
        for key in ("loss", "gradient", "multiplier"):
            diff = part[key]
            require(
                (0 <= diff["changed"] <= count)
                and (diff["changed"] > 0) == (diff["maximum"] > 0)
                and 0 <= diff["mean_absolute"] <= diff["maximum"] < float("inf")
                and abs(diff["after"] - diff["before"]) <= diff["mean_absolute"] + 1e-12,
                "inconsistent numerical differences",
            )
        for group in d["groups"][stream].values():
            require(
                0 <= group["changed"] <= count
                and 0 <= group["mean"] <= group["maximum"] < float("inf")
                and bool(group["changed"]) == (group["maximum"] > 0),
                "inconsistent component norms",
            )
    for k, name in (
        ("loss", "loss"),
        ("gradient_norm", "gradient"),
        ("clip_multiplier", "multiplier"),
    ):
        require(
            sum(v[name]["changed"] for v in summary["streams"].values()) == changed.get(k, 0),
            "unmatched total differences",
        )


def numerical_path(x, suffix):
    """Use actual lost-state replacement measurements, keeping the original timing per position."""
    output = list(suffix)
    for stage in ("recovery", "power"):
        section = interval(stage)
        if suffix[-1]["update"] <= section.saved:
            continue
        actual = repair.audit(x, section)
        data = report.public(stage)["data"]
        require(
            data["journal"] == actual[-1]["identity"]
            and data["actual"] == report.measured(actual)
            and data["original"] == report.measured(repair.original(x, section)),
            "numerical records changed",
        )
        for r in actual:
            i = r["update"] - spec.BASE - 1
            old = output[i]
            require(
                old.get("identity") == r["original"] and ("movement" in old) == ("movement" in r),
                "position differs or has been replaced twice",
            )
            # These combinations have no signed identity. Only used for summary statistics.
            values = {k: r[k] for k in (*repair.NUMERICAL, "movement") if k in r}
            observation = dict(old, **values)
            del observation["identity"]
            output[i] = observation
    return output


def link_restart(d, t, stage):
    section = interval(stage)
    prior = report.public(stage)
    a = prior["accounting"]["attempts"]
    r = prior["data"]
    tail = prior["accounting"]["tail"]
    saved = [s for s in d["publications"] if s["ledger"] == tail]
    first = next(m for m in d["restarts"] if m["ledger"] > tail)
    require(
        t["attempts"][: len(a)] == a
        and t["attempts"][len(a)]["prior"] == prior["accounting"]["after"]["digest"]
        and len(saved) == 1
        and saved[0]["state"] == r["checkpoint"]
        and saved[0]["chain"] == r["chain"]
        and saved[0]["update"] == section.applied
        and saved[0]["parent"] == r["prior"]
        and first["checkpoint"] == r["checkpoint"]
        and first["tensors"] == r["tensors"]
        and first["first"] == section.applied + 1
        and first["prior_chain"] == r["chain"]
        and first["scheduled"] == r["next"]
        and d[stage] == prior["identity"],
        "missing physical journal or fresh-process proof",
    )
    return r


def continued(d, t):
    link_restart(d, t, "power")
    r = link_restart(d, t, "recovery")
    require(
        d["early"] == r["interim"]["early"] and d["periodic"][:2] == r["interim"]["periodic"],
        "early loss or periodic record changed",
    )
    for k, old in d["early"]["candidate"][-1].items():
        before, after = r["original"][k], r["actual"][k]
        corrected = d["effective_early"][-1][k]
        require(
            corrected["n"] == old["n"]
            and isclose(corrected["nll"], old["nll"] - before["nll"] + after["nll"], abs_tol=1e-8)
            and corrected["mean"] == corrected["nll"] / corrected["n"],
            "original and physical loss records disagree",
        )
