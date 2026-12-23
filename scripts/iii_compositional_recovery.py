"""Reconcile sealed work, the original timing record and the numerical training path."""

from collections import Counter
from math import isclose, isfinite, prod
from statistics import fmean

from cahokia.iii.artifacts import SHA, check, read_json
from cahokia.iii.config import fingerprint
from scripts import iii_compositional_report as report
from scripts import iii_compositional_progress as status, iii_compositional_health as health
from scripts.compositional import reconstitution as repair, release, teacher, portable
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


def exposure_by_check(x):
    """Count only work already applied at each screen and each side of the interruption."""
    from scripts.compositional import curriculum

    a = repair.POWER
    first = x.trail.rows[: a.applied - spec.BASE]
    events = Counter()
    result = []
    cursor = spec.START
    slots = curriculum.plan()
    cfg = spec.config()
    totals = Counter()
    for i, step in enumerate(first):
        stream, offset, depth = cursor.next(cfg)
        require(
            step["update"] == spec.BASE + i + 1
            and step["work"] == x.prepared["work"][i]
            and step["stream"] == stream
            and step["depth"] == depth,
            "unmatched work before AC loss",
        )
        if stream == "event":
            require(
                fingerprint(step["exposure"]) == x.prepared["events"][offset - 2091],
                "changed batch",
            )
            for family, *_ in slots[offset]:
                events[family] += 4
        totals.update(step["exposure"])
        cursor = cursor.applied(cfg)
        step_id = step["update"]
        screen = i + 1 < len(first) and first[i + 1]["health"]
        if screen or step_id in (report.policy.COVER, a.saved, a.applied):
            teacher.validate_counts(totals)
            observed = Counter()
            for k, v in totals.items():
                if k.startswith("depth/"):
                    observed[k.rsplit("/", 1)[1]] += v
            require(observed == events, "rendered family slots disagree")
            result.append(
                dict(
                    update=step_id,
                    families=dict(observed),
                    bounded=[totals[f"bounded/{d}"] for d in (1, 2, 3)],
                    **report.select(totals, "natural", "rows", "calls", "routing", "fields"),
                )
            )
    return result


def verify_exposure_by_check(series, stops, suffix):
    from scripts.compositional import curriculum

    slots = curriculum.plan()
    first = report.published("recovery")["data"]["interim"]["periodic"]
    checkpoints = [s["update"] for s in first + stops["periodic"]]
    totals = Counter()
    offset = min(slots)
    last = Counter()
    prev = [0, 0, 0]
    for update, r in zip(
        (report.policy.COVER, *checkpoints, repair.POWER.saved, repair.POWER.applied),
        series,
        strict=True,
    ):
        cursor = status.position(update)
        while offset < cursor.event_steps - cursor.start_event:
            for family, *_ in slots[offset]:
                totals[family] += 4
            offset += 1
        require(
            r["update"] == update
            and r["families"] == dict(totals)
            and r["rows"]
            == sum(totals.values())
            == 16 * (cursor.event_steps - spec.START.event_steps)
            and r["natural"] == 4096 * (cursor.text_steps - spec.START.text_steps)
            and all(last[k] <= r[k] for k in ("routing", "fields", "calls"))
            and sum(r["bounded"]) <= r["calls"] <= r["routing"] <= r["rows"]
            and 3 * r["calls"] <= r["fields"] <= 24 * r["calls"]
            and len(r["bounded"]) == 3
            and all(a <= b for a, b in zip(prev, r["bounded"], strict=True)),
            "wrong exposure at health or save boundary",
        )
        prev, last = r["bounded"], r
    require(
        all(
            series[-1][k] - series[-2][k] == suffix[k]
            for k in ("natural", "rows", "calls", "routing", "fields")
        )
        and [a - b for a, b in zip(series[-1]["bounded"], series[-2]["bounded"], strict=True)]
        == [suffix.get(f"bounded/{d}", 0) for d in (1, 2, 3)],
        "wrong re-executed exposure",
    )


def covered(x):
    """Freeze losses through the last pre-disconnect save and the original timing record."""
    a = repair.POWER
    rows = x.trail.rows[: a.applied - spec.BASE]
    ctrl = x.frozen.trail.rows[: len(rows)]
    for actual, historical in zip(rows, ctrl, strict=True):
        require(
            all(actual[k] == historical[k] for k in ("update", "stream", "depth", "lr_fraction"))
            and (actual["work"] == historical["work"]) == (actual["stream"] == "text"),
            "different ordering from the frozen control",
        )
    n = a.saved - spec.BASE
    path = numerical_path(x, rows[:n])
    times = report.runtime.blocks(rows, x.origin["rate"]["rate"])
    return dict(
        screens=exposure_by_check(x),
        blocks=report.block_details(times, rows, ctrl),
        windows=[
            dict(
                start=spec.BASE + low + 1,
                end=spec.BASE + high,
                candidate=report.measured(path[low:high]),
                previous=report.measured(ctrl[low:high]),
            )
            for low, high in ((0, 1600), (1600, 3200), (3200, 4400), (4400, n), (0, n))
        ],
    )


def verify_covered(d, stop):
    verify_exposure_by_check(d["screens"], stop, d["exposure"])
    blocks = d["blocks"]
    observations = report.public("progress")["observations"]
    report.verify_blocks(blocks, observations[0]["reference"])
    require(
        len(blocks) == 12
        and all(
            blocks[o["blocks"] - 1]["rate"] == o["rate"]
            for o in observations
            if o["blocks"] and o["ledger"] <= stop["id"]
        ),
        "different recorded speeds",
    )
    for block in blocks:
        if block["diagnostic"]:
            cells = block["strata"]
            for stream, n in (("text", 360), ("event", 40)):
                report.prior.verify_strata(cells, stream, n, {"cold": block["cold_" + stream]})
            require(
                isclose(
                    sum(v["candidate"]["synchronized_seconds"] for v in cells.values()),
                    block["seconds"],
                ),
                "unreconciled diagnostic time",
            )
    previous = spec.BASE
    *parts, whole = d["windows"]
    require(
        [v["end"] for v in parts] == [50761, 52361, 53561, repair.POWER.saved]
        and whole["start"] == spec.BASE + 1
        and whole["end"] == repair.POWER.saved,
        "incorrect pre-disconnect comparison",
    )
    for window in parts:
        require(window["start"] == previous + 1, "overlapping loss intervals")
        previous = window["end"]
    for w in d["windows"]:
        before, after = status.position(w["start"] - 1), status.position(w["end"])
        for arm in ("candidate", "previous"):
            v = w[arm]
            require(
                v["natural"]["n"] == 4096 * (after.text_steps - before.text_steps)
                and v["termination"]["n"] == 16 * (after.event_steps - before.event_steps)
                and sum(v[k]["n"] for k in ("opcode", "left", "right")) == v["fields"]["n"]
                and all(
                    m["n"] > 0 and 0 <= m["nll"] < float("inf") and m["mean"] == m["nll"] / m["n"]
                    for m in v.values()
                ),
                "incorrect count or loss in covered windows",
            )
    for arm in ("candidate", "previous"):
        for k, t in whole[arm].items():
            require(
                sum(w[arm][k]["n"] for w in parts) == t["n"]
                and isclose(sum(w[arm][k]["nll"] for w in parts), t["nll"]),
                "pre-disconnect losses disagree",
            )
    require(
        whole["candidate"]["fields"]["n"] == d["screens"][-2]["fields"],
        "different supervised fields",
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
            else dict(recovery=report.public("recovery")["identity"], **covered(x))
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
    verify_covered(d, stop)
    # A guard may stop a rebuild before it publishes a state. Such rows must be
    # charged, preserved, and excluded from the numerical path used for losses.
    stopped = {s["id"]: s for s in report.public("progress")["stops"]}
    abandoned = [rows[i] for i in range(a.replay + 1, d["ledger"])]
    require(
        abandoned
        and all(
            stopped.get(r["id"]) == r
            and r["outcome"] == "failed"
            and r["abandoned"]["journal"] != d["journal"]
            and r["restored"] == d["prior"]
            and r["decision"] != rows[d["ledger"]]["decision"]
            for r in abandoned
        ),
        "missing or substituted interrupted re-execution",
    )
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


def numerical_path(x, suffix, replacements=None):
    """Use actual lost-state replacement measurements, keeping the original timing per position."""
    output = list(suffix)
    stages = {"recovery": repair.PRESSURE, "power": repair.POWER}
    for section in (*stages.values(), *portable.additional(x)):
        if suffix[-1]["update"] <= section.saved:
            continue
        actual = repair.audit(x, section)
        if section in stages.values():
            stage = next(k for k, v in stages.items() if section == v)
            data = report.public(stage)["data"]
        else:
            original = repair.original(x, section)
            ledger = actual[-1]["ledger"]
            closed = release.evidence(ledger)["data"]
            proof = check(
                read_json(x.folder / "reexecution" / f"{ledger}.json"), closed["reconstitution"]
            )
            for pair in (original, actual):
                for row in pair:
                    concentration.terms(row)
            data = dict(
                ledger=ledger,
                journal=proof["journal"],
                proof=proof["identity"],
                summary=proof["summary"],
                prior=x.history.attempts[ledger]["boundary"]["checkpoint"],
                checkpoint=closed["checkpoint"],
                next=proof["next"],
                tensors=proof["tensors"],
                screens_on_original=[r["update"] - 1 for r in original if r["health"]],
                original=report.measured(original),
                actual=report.measured(actual),
            )
            if replacements is not None:
                replacements.append(data)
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


def interrupted_rows(i, plan):
    from cahokia.iii.manager import receipts
    from scripts.compositional import custody

    root = custody.folder()
    section = repair.interval_for(plan)
    before = [
        v for v in receipts(root / "steps" / f"{section.stop}.jsonl") if v["update"] > section.saved
    ]
    path = root / "reexecution" / "steps" / f"{i}.jsonl"
    after = list(receipts(path)) if path.exists() else []
    require(
        len(after) <= len(before)
        and [r["identity"] for r in before] == plan["boundary"]["tail"]
        and (not after or after[0]["previous"] == before[0]["previous"])
        and all(
            r["ledger"] == i
            and r["decision"] == plan["identity"]
            and r["original"] == before[j]["identity"]
            for j, r in enumerate(after)
        ),
        "unbound interrupted physical journal",
    )
    exact = sum(not repair.compare(before[j], r, 1.0) for j, r in enumerate(after))
    return dict(
        n=len(after),
        through=section.saved + len(after),
        positions=0,
        exact=exact,
        journal=after[-1]["identity"] if after else None,
        seconds=sum(r["synchronized_seconds"] for r in after),
    )


def verify_replacement_authority(row, by_id):
    """An interval preserves its strict replay's registration across a device restart."""
    a = repair.Interval(**row["interval"], probes=())
    trial = by_id[a.replay]
    require(
        repair.portable_interval(a)
        and a.replay < row["id"]
        and a.previous == trial["window"] == report.executable(a.replay)[0]
        and row["window"] == report.executable(row["id"])[0]
        and row["supply"] == trial["supply"] == portable.SUPPLY,
        "wrong recovery registration",
    )
    last = trial
    for i in range(a.replay + 1, row["id"]):
        failed = by_id[i]
        require(
            failed["outcome"] == "failed"
            and failed.get("interval") == row["interval"]
            and failed["window"] == report.executable(i)[0]
            and failed["decision"] != last["decision"]
            and failed.get("supply") == portable.SUPPLY
            and failed["maximum"] == repair.SECONDS
            and failed["schedule"] == fingerprint([])
            and failed["restored"] == trial["restored"]
            and all(
                failed[k] == trial[k]
                for k in (
                    "checkpoint",
                    "continuity",
                    "tail_digest",
                    "durable",
                    "applied",
                    "pending",
                )
            )
            and (
                (failed["fault"] in portable.STOPS and failed["error"] == "LimitExceeded")
                or ("partial" in failed and failed["fault"] == "Metal command buffer reset")
            ),
            "abandoned recovery changed the original scope",
        )
        last = failed
    require(
        row["decision"] != last["decision"]
        and (
            row["window"] == trial["window"]
            or (
                trial["window"] == report.PORTABLE_WINDOW
                and row["window"] == report.DEVICE_WINDOW
                and a.replay < report.LAST_PORTABLE_TICKET < row["id"]
                and by_id[report.LAST_PORTABLE_TICKET].get("fault") == "Metal command buffer reset"
                and "partial" in by_id[report.LAST_PORTABLE_TICKET]
            )
        ),
        "missing device restart evidence or repeated decision",
    )
    return a


def verify_replacements(d, t):
    by_id = {a["id"]: a for a in t["attempts"]}
    for halted in by_id.values():
        if "partial" not in halted:
            continue
        failed = halted["partial"]
        trial = halted["interval"]
        require(
            halted["outcome"] == "failed"
            and halted["fault"] == "Metal command buffer reset"
            and halted["error"] == "RuntimeError"
            and not halted["serialized"]
            and halted["start"] == halted["goal"] == trial["applied"]
            and halted["durable"] == trial["saved"]
            and 0 <= failed["exact"] <= failed["n"] <= halted["pending"]
            and failed["through"] == trial["saved"] + failed["n"]
            and failed["positions"] == 0
            and 0 <= failed["seconds"] < halted["seconds"]
            and (SHA.fullmatch(failed["journal"]) if failed["n"] else failed["journal"] is None),
            "invalid abandoned physical journal",
        )
    expected = [a["id"] for a in by_id.values() if "interval" in a and a["outcome"] == "completed"]
    require([v["ledger"] for v in d["replacements"]] == expected, "missing numerical journal")
    prior = repair.POWER.applied
    for v in d["replacements"]:
        row = by_id[v["ledger"]]
        a = verify_replacement_authority(row, by_id)
        n = a.applied - a.saved
        orig, trial = by_id[a.stop], by_id[a.replay]
        (pub,) = [p for p in d["publications"] if p["ledger"] == v["ledger"]]
        restart = next(k for k in d["restarts"] if k["ledger"] > v["ledger"])
        require(
            prior <= a.saved
            and all(SHA.fullmatch(k) for k in (v["proof"], v["journal"], a.boundary, a.work))
            and orig["outcome"] == trial["outcome"] == "failed"
            and (
                (orig["fault"] in portable.STOPS and orig["error"] == "LimitExceeded")
                or (
                    orig["fault"] == "Metal command buffer reset"
                    and orig["error"] == "RuntimeError"
                )
            )
            and trial["error"] == "ArithmeticError"
            and trial["fault"] in {"interrupted replay mismatch in " + k for k in repair.NUMERICAL}
            and orig["applied"] == trial["applied"] == trial["start"] == a.applied
            and orig["durable"] == trial["durable"] == a.saved
            and orig["pending"] == trial["pending"] == row["reconstructed"] == n
            and orig["tail_digest"] == trial["tail_digest"]
            and row["maximum"] == repair.SECONDS
            and row["schedule"] == fingerprint([])
            and pub["parent"]
            == v["prior"]
            == orig["checkpoint"]
            == trial["restored"]
            == row["restored"]
            and row["start"] == row["goal"] == row["durable"] == pub["update"] == a.applied
            and row["checkpoint"] == v["checkpoint"] == pub["state"] == restart["checkpoint"]
            and pub["chain"] == orig["continuity"] == trial["continuity"] == restart["prior_chain"]
            and restart["first"] == a.applied + 1
            and restart["tensors"] == v["tensors"]
            and restart["scheduled"] == v["next"]
            and restart["work"] == v["next"]["work"]
            and v["screens_on_original"]
            == [s["update"] for s in d["periodic"] if a.saved <= s["update"] < a.applied],
            "broken portable recovery or continuation",
        )
        require(
            v["original"].keys() == v["actual"].keys()
            and all(
                v["original"][k]["n"] == y["n"]
                and isfinite(y["nll"])
                and y["mean"] == (y["nll"] / y["n"] if y["n"] else None)
                for k, y in v["actual"].items()
            ),
            "changed supervision or invalid loss",
        )
        s = v["summary"]
        different = n - s["exact"]
        require(
            0 <= different <= n
            and 0 < s["synchronized"] < row["seconds"]
            and (
                a.saved < s["first_difference"] <= a.applied
                if different
                else s["first_difference"] is None
            )
            and set(s["changed"]) <= set(repair.NUMERICAL)
            and all(0 < z <= different for z in s["changed"].values())
            and sum(s["changed"].values()) >= different
            and {k: w["n"] for k, w in s["streams"].items()}
            == {k: q for k, q in (("text", n - a.events), ("event", a.events)) if q}
            and status.position(a.applied).event_steps - status.position(a.saved).event_steps
            == a.events,
            "changed replay or exposure counts",
        )
        for key, field in (
            ("loss", "loss"),
            ("gradient_norm", "gradient"),
            ("clip_multiplier", "multiplier"),
        ):
            require(
                sum(w[field]["changed"] for w in s["streams"].values()) == s["changed"].get(key, 0),
                "changed numerical history",
            )
        prior = a.applied


def continued(d, t):
    verify_replacements(d, t)
    power = link_restart(d, t, "power")
    require(d["blocks"][:12] == power["blocks"], "pre-disconnect speed investigation changed")
    for w in power["windows"][:3]:
        start = (w["start"] - spec.BASE - 1) // 400
        end = (w["end"] - spec.BASE) // 400
        for arm, cells in (
            ("candidate", [u["losses"] for u in d["trends"]]),
            ("previous", d["previous_windows"]),
        ):
            for k, v in w[arm].items():
                require(
                    sum(a[k]["n"] for a in cells[start:end]) == v["n"]
                    and isclose(sum(a[k]["nll"] for a in cells[start:end]), v["nll"]),
                    "pre-disconnect objective changed",
                )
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
