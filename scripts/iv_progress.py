"""Read only committed Assembly work and publish aggregate training diagnostics.

No model loads or inference. Uncommitted applications do not enter exposure.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import statistics
import zlib

from cahokia.iii.config import fingerprint
from cahokia.iv.campaign import AUTHORITY, home, read, rows
from cahokia.iv.corpus import work, NATURAL
from cahokia.iv.schedule import Cursor, phases
from cahokia.iv.repair_material import BOUNDARY, ORIGINAL, REQUEST

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"
ZERO = "0" * 64
CHANGE = dict(
    after=BOUNDARY.update,
    revision="5d8e428e80dc8f9c199ceb9319bad6f0c65ef54f",
    parent="1a71b4998b93dcd3a0c3e27c9c04e113507ddc4877dd34c4ed9b8a476c6bfc1a",
    transition="7fc164a4e935e6cc1a51608d8057026ddf8d398ced35602e3a65ea4329ae1932",
    material="903212efba170135478a9aa5b39277c895b2895fed635b455c22d3529691304b",
    validation="1fb57aab9f4660d1d102db9212153c7e8e2d63ba6521a5eb5961513508b20626",
    first_job=58,
)


def executable(position):
    return CHANGE["revision"] if position > BOUNDARY.update else ORIGINAL


def checked(path, expected=None):
    d = read(path)
    h = d.pop("identity")
    if h != fingerprint(d) or expected and h != expected:
        raise ValueError("receipt mismatch")
    return dict(d, identity=h)


def stamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


class Window:
    """Keep only counts and sums. A public summary cannot reconstruct a prompt."""

    def __init__(self):
        self.rows = 0
        self.stats = Counter()
        self.labels = Counter()
        self.losses = Counter()
        self.signals = Counter()
        self.components = Counter()
        self.maxima = Counter()
        self.samples = Counter()
        self.displacement = Counter()
        self.depths = Counter()
        self.contexts = Counter()
        self.domains = Counter()
        self.timing = {}

    def observe(self, r):
        self.rows += 1
        self.labels.update(r["counts"])
        self.signals.update(r["signals"])
        self.depths[str(r["depth"])] += 1
        self.contexts[str(r["context"])] += 1
        shape = f"{r['context']}/depth-{r['depth']}"
        if "prefix_action" in r["counts"]:
            shape += "/generated-prefix"
        timing = self.timing.setdefault(shape, Counter())
        timing["applications"] += 1
        timing["cold"] += int(r["cold"])
        timing["seconds"] += r["synchronized"]
        timing["cold_seconds"] += r["synchronized"] * r["cold"]
        if r["domain"]:
            self.domains[r["domain"]] += 1
        s = self.stats
        s.update(
            {k: r[k] for k in ("loss", "optimizer", "synchronized", "cold", "preclip", "clip")}
        )
        s["clipped"] += int(r["clip"] < 1)
        s["cold_seconds"] += r["synchronized"] * r["cold"]
        s["max_norm"] = max(s["max_norm"], r["preclip"])
        s["peak"] = max(s["peak"], r["peak"])
        s["inactive"] += int(r.get("inactive_verified", False))
        for k, v in r["losses"].items():
            self.losses[k] += v * r["counts"][k]
        for k, v in r["gradients"].items():
            self.components[k] += (v / r["preclip"]) ** 2
            self.maxima[k] = max(self.maxima[k], v)
        for k, (norm, delta) in r.get("weight_delta", {}).items():
            if norm:
                self.displacement[k] += delta / norm
                self.samples[k] += 1

    def summary(self):
        n = self.rows
        if not n:
            raise ValueError("empty stream")
        s = self.stats
        counts = self.labels
        measures = {
            "recall": ("true_call", counts["calls"]),
            "false_call": ("false_call", counts["route"] - counts["calls"]),
            "saturation": ("route_saturated", counts["route"]),
            "token": ("token_correct", counts["answer"]),
            "first": ("first_correct", counts["calls"]),
            "write": ("action_correct", counts["action"]),
            "operation": ("operation_correct", counts["action"]),
            "eighth": ("last_write_correct", counts["eighth"]),
        }
        return dict(
            applications=n,
            by_shape=self.timing,
            counts=dict(counts),
            mean_loss=s["loss"] / n,
            losses={k: v / counts[k] for k, v in self.losses.items()},
            teacher={k: [int(self.signals[key]), den] for k, (key, den) in measures.items() if den},
            clipped=s["clipped"],
            mean_clip=s["clip"] / n,
            preclip_mean=s["preclip"] / n,
            max_preclip=s["max_norm"],
            mean_squared_gradient_share={k: v / n for k, v in self.components.items()},
            gradient_maximum=dict(self.maxima),
            sampled_relative_motion={
                k: dict(mean=v / self.samples[k], samples=self.samples[k])
                for k, v in self.displacement.items()
            },
            synchronized=s["synchronized"],
            optimizer=s["optimizer"],
            cold=s["cold"],
            warm_seconds=(s["synchronized"] - s["cold_seconds"]) / (n - s["cold"])
            if n > s["cold"]
            else None,
        )


def aggregate(db, state, line, root, origin_utc, observe=None):
    streams = {"text": Window(), "event": Window()}
    corrected = Window()
    n = state["update"]
    width = 128 if n <= 1024 else 2048
    blocks = []
    timing = defaultdict(Counter)
    starts = {}

    def record_interval(position, duration):
        lane = timing[(position - 1) // 400]
        lane["elapsed"] += duration
        lane["gaps_over_15s"] += int(duration > 15)
        lane["longest_interval"] = max(lane["longest_interval"], duration)

    health = []
    checks = {}
    for p in (root / "health").glob("*.json"):
        q = read(p)
        if q["update"] <= n:
            checks[q["update"], q["job"]] = q["language"]
    first = second = None
    block = []
    later = None
    for r, utc in history(db, state, line, timestamps=True):
        if observe is not None:
            observe(r)
        i = r["update"]
        # Newest first. Keep the first committed work of each training process.
        starts[r["job"]] = (i, utc, r["synchronized"], r["work"])
        streams[r["stream"]].observe(r)
        if i > BOUNDARY.update and r["stream"] == "event":
            corrected.observe(r)
        key = i, r["job"]
        if key in checks:
            health.append(dict(update=i, language=checks[key]))
        if r["stream"] == "event":
            first, second = r, first
        # The trailing partial block stays separate from equal-window comparisons.
        block.append(r)
        if i % width == 1:
            blocks.append(compact(block[::-1]))
            block.clear()
        # A UTC interval includes suspension, saves and any reviews or restarts.
        # Charge only via the ledger. Keep the synchronized optimizer timer separate.
        if later is not None:
            record_interval(i + 1, later - utc)
        later = utc
        lane = timing[(i - 1) // 400]
        lane["labels"] += r["counts"].get("natural", 0)
        lane["synchronized"] += r["synchronized"]
    if block or not first or not second:
        raise ValueError("incomplete aggregation")
    record_interval(1, later - origin_utc)
    windows = [dict(timing[i]) for i in range(n // 400)]
    speeds = [w["labels"] / w["synchronized"] for w in windows]
    totals = Counter()
    for stat in streams.values():
        totals.update(stat.labels)
    if dict(totals) != state["run"]["totals"]:
        raise ValueError("label accounting")
    a, b = streams["text"], streams["event"]
    synced = a.stats["synchronized"] + b.stats["synchronized"]
    labels = totals["natural"]
    return dict(
        position=n,
        starts=starts,
        clocks=state["clocks"],
        labels=labels,
        totals=dict(totals),
        domains=dict(a.domains),
        depths={k: dict(v.depths) for k, v in streams.items()},
        contexts={k: dict(v.contexts) for k, v in streams.items()},
        text=a.summary(),
        events=b.summary(),
        **(dict(grounded_events=corrected.summary()) if corrected.rows else {}),
        clipping=a.stats["clipped"] + b.stats["clipped"],
        peak=max(a.stats["peak"], b.stats["peak"]),
        application_seconds=synced,
        cold_seconds=a.stats["cold_seconds"] + b.stats["cold_seconds"],
        targets_per_second=labels / synced,
        blocks_of_400=dict(
            count=len(speeds),
            windows=windows,
            partial=dict(timing[n // 400]) if n % 400 else None,
            first=speeds[0] if speeds else None,
            last=speeds[-1] if speeds else None,
            minimum=min(speeds, default=None),
            median=statistics.median(speeds) if speeds else None,
        ),
        event_gain=[first["gradients"]["answer.gain"], second["gradients"]["answer.gain"]],
        event_projection=[
            first["gradients"]["answer.output"],
            second["gradients"]["answer.output"],
        ],
        inactive_verified=a.stats["inactive"],
        health=health[::-1],
        block_size=width,
        blocks=blocks[::-1][: n // width],
        partial=blocks[0] if n % width else None,
    )


def compact(records):
    """Compare nonoverlapping equal spans with identical counting and weighting."""
    counts = Counter()
    losses = Counter()
    signals = Counter()
    for r in records:
        counts.update(r["counts"])
        signals.update(r["signals"])
        for k, v in r["losses"].items():
            losses[k] += v * r["counts"][k]
    return dict(
        first=records[0]["update"],
        last=records[-1]["update"],
        text=counts["natural"],
        event=counts["presentations"],
        synchronized=sum(r["synchronized"] for r in records),
        clipped=sum(r["clip"] < 1 for r in records),
        counts=dict(counts),
        losses={k: v / counts[k] for k, v in losses.items()},
        operation_correct=[int(signals["operation_correct"]), counts["action"]],
        eighth_correct=[int(signals["last_write_correct"]), counts["eighth"]],
        saturated=[int(signals["route_saturated"]), counts["route"]],
        event_clipped=sum(r["clip"] < 1 and r["stream"] == "event" for r in records),
        clip_sum={
            key: sum(r["clip"] for r in records if r["stream"] == key) for key in ("event", "text")
        },
        route_recall=[int(signals["true_call"]), counts["calls"]],
        false_calls=[int(signals["false_call"]), counts["route"] - counts["calls"]],
        first_correct=[int(signals["first_correct"]), counts["calls"]],
        write_correct=[int(signals["action_correct"]), counts["action"]],
        token_correct=[int(signals["token_correct"]), counts["answer"]],
    )


def history(db, state, line, *, timestamps=False):
    ident, digest = state["journal"]
    cursor = Cursor(**state["cursor"])
    if cursor.update != state["update"] or state["clocks"] != cursor.clocks:
        raise ValueError("head cursor")
    if cursor.replay or cursor.instruction:
        raise ValueError("pretraining reporter only")
    while cursor.update:
        # Individual short-lived reads. Do not hold a read transaction over an owner's write.
        position, parent, h, raw, job, utc = db.execute(
            "select position,parent,identity,detail,job,utc from work where id=?", (ident,)
        ).fetchone()
        r = json.loads(zlib.decompress(raw))
        if (
            h != digest
            or h != fingerprint(r)
            or cursor.update != position
            or r["update"] != position
            or r["parent"] != parent
            or r["job"] != job
            or (job >= CHANGE["first_job"]) != (position > BOUNDARY.update)
            or r.get("repair") != (CHANGE["material"] if position > BOUNDARY.update else None)
            or cursor.clocks != r["clocks"]
            or (r["text"], r["events"]) != (cursor.text, cursor.events)
        ):
            raise ValueError("journal discontinuity")
        text = r["stream"] == "text"
        cursor = Cursor(cursor.text - int(text), cursor.events - int(not text))
        item = cursor.next(state["run"]["target"], long_context=line["capacity"])
        if (
            (item.phase, item.index, item.stream, item.depth)
            != (r["phase"], r["index"], r["stream"], r["depth"])
            or not (item.context == r["context"] or (item.context, r["context"]) == (4096, 8192))
            or text
            and r["domain"] != work(item.index)[0]
            or item.prefix != ("prefix_action" in r["counts"])
            or r["preclip"] <= 0
            or not math.isclose(min(1, 1 / r["preclip"]), r["clip"])
            or len(r["work"]) != 64
        ):
            raise ValueError("wrong work or optimizer")
        yield (r, utc) if timestamps else r
        ident, digest = parent, r["previous"]
    if (ident, digest) != (0, ZERO):
        raise ValueError("wrong start")


def samples(path, jobs, until):
    """Only observations in training jobs, no device identifiers or job metadata."""
    identifiers = {r["id"] for r in jobs}
    high = {}
    low = {}
    count = warnings = battery = 0
    swap = {}
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                raise ValueError("unfinished telemetry append, retry after publication")
            row = json.loads(line)
            if row["job"] not in identifiers or row["at"] > until:
                continue
            count += 1
            used = row["swap_used_mib"]
            s = swap.setdefault(str(row["job"]), dict(baseline=used, peak=used))
            s["peak"] = max(s["peak"], used)
            warnings += int(row["thermal_warning"])
            battery += int(not row["on_ac"])
            for field in (
                "cpu_speed_limit",
                "memory_free_percent",
                "free_disk_gib",
                "swap_used_mib",
                "battery_percent",
            ):
                low[field] = min(row[field], low.get(field, row[field]))
                high[field] = max(row[field], high.get(field, row[field]))
    if count == 0:
        raise ValueError("missing telemetry")
    return dict(
        samples=count,
        minimum=low,
        maximum=high,
        on_battery=battery,
        thermal_warnings=warnings,
        swap_mib_by_job=swap,
    )


def measurement(through=None, *, observe=None):
    root = home()
    line = checked(root / "lineage.json")
    head = checked(root / "head.json")
    if line["authority"] != fingerprint(AUTHORITY) or head["lineage"] != line["identity"]:
        raise ValueError("wrong authority")
    for key in (head["current"], head["previous"]):
        if not key or len(key) != 64 or not set(key) <= set("0123456789abcdef"):
            raise ValueError("bad generation")
        state = checked(root / "rolls" / key / "state.json", key)
        if through in (None, state["update"]):
            break
    else:
        raise ValueError("requested milestone has rotated")
    if not state["update"] or state["lineage"] != line["identity"]:
        raise ValueError("uncommitted training")
    with closing(sqlite3.connect((root / "work.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        save = db.execute("select id,utc from saves where generation=?", (key,)).fetchone()
        if not save:
            raise ValueError("checkpoint publication not completed")
        ident, at = save
        commits = db.execute(
            "select job,position,generation from saves where id<=? order by id", (ident,)
        ).fetchall()
        if commits[-1] != (state["job"], state["update"], key):
            raise ValueError("nonmatching checkpoint row")
        cost = db.execute(
            "select count(*),sum(seconds),max(seconds) from saves where id<=?", (ident,)
        ).fetchone()
        (origin_utc,) = db.execute(
            "select utc from saves where generation=? and position=0", (commits[1][2],)
        ).fetchone()
        stats = aggregate(db, state, line, root, origin_utc, observe)
        # An immediately following work attempt may attest to restoration. Its
        # metrics, time and exposure are outside the requested boundary.
        next_row = db.execute(
            "select job,identity,detail from work where id>? order by id limit 1",
            (state["journal"][0],),
        ).fetchone()
        continuation = None
        if next_row and state["next"]:
            job, digest, detail = next_row
            attempt = json.loads(zlib.decompress(detail))
            if [attempt["parent"], attempt["previous"]] == state["journal"]:
                if (
                    attempt["work"] != state["next"]["work"]
                    or fingerprint(attempt) != digest
                    or attempt["update"] != state["update"] + 1
                    or attempt["job"] != job
                ):
                    raise ValueError("continuation mismatch")
                continuation = dict(
                    position=attempt["update"],
                    work=attempt["work"],
                    job=job,
                    clocks=attempt["clocks"],
                )
        attempts = db.execute(
            "select count(*) from work where id<=?", (state["journal"][0],)
        ).fetchone()[0]
        # A later worker's updates cannot enter an earlier job's stop record.
        stops = db.execute(
            """select job,reason,position,generation,
                      (select max(position) from work where work.job=saves.job)
               from saves where id<=? and reason in ('managed SIGTERM','managed SIGINT')
               order by id""",
            (ident,),
        ).fetchall()
        if attempts < state["update"]:
            raise ValueError("missing attempts")
    ledger = rows()[: state["job"]]
    if ledger[-1]["id"] != state["job"] or any(r["authority"] != line["authority"] for r in ledger):
        raise ValueError("wrong ledger")
    if any(r["end"] is None for r in ledger[:-1]):
        raise ValueError("unclosed earlier job")
    live = ledger[-1]
    ended = live["end"] is not None and live["end"] - at < 2
    pauses = []
    for job, reason, durable, generation, applied in stops:
        i = commits.index((job, durable, generation))
        if not i or ledger[job - 1]["outcome"] != "paused" or applied != durable:
            raise ValueError("pause disagrees with journal or ledger")
        if generation == key and commits[i - 1][2] != state["parent"]:
            raise ValueError("pause disagrees with rolling parent")
        pauses.append(
            dict(
                job=job, reason=reason, applied=applied, durable=durable, previous=commits[i - 1][1]
            )
        )
    # Ledger-only charges are exact for closed jobs. For an active job the preceding
    # heartbeat may lag the save, so give the observed ledger position explicitly.
    charge = sum(r["seconds"] for r in ledger)
    jobs = [r for r in ledger if r["phase"] == "mixed-training"]
    amended = state["job"] >= CHANGE["first_job"]
    if amended:
        record = checked(root / "repair.json", CHANGE["validation"])
        change = record["scope"]
        prior = checked(root / "pins" / "before-repair" / "state.json", CHANGE["parent"])
        if (
            prior["lineage"] != line["identity"]
            or prior["update"] != BOUNDARY.update
            or change["lineage"] != line["identity"]
            or change["request"] != REQUEST
            or change["parent"] != prior["identity"]
            or change["revision"] != CHANGE["revision"]
            or change["repair"] != CHANGE["material"]
            or state["run"]["repair"] != change["repair"]
            or state["run"]["validation"] != record["identity"]
            or state["revision"] != change["revision"]
            or (CHANGE["first_job"], BOUNDARY.update, CHANGE["transition"]) not in commits
        ):
            raise ValueError("unverified mid-course change")
    if not jobs or any(
        r["dirty"]
        or r["revision"] != (CHANGE["revision"] if r["id"] >= CHANGE["first_job"] else ORIGINAL)
        for r in jobs
    ):
        raise ValueError("unreconciled executable")
    starts = stats.pop("starts")
    restored = []
    for job in jobs:
        j = job["id"]
        if j not in starts or starts[j][0] == 1:
            continue
        first, utc, seconds, work_id = starts[j]
        # UTC includes verification, scheduler and first-use costs, not only loading.
        restored.append(
            dict(
                job=j,
                first=first,
                work=work_id,
                to_first_append=utc - job["start"],
                step_seconds=seconds,
            )
        )
    train = sum(r["seconds"] for r in jobs)
    origin = checked(root / "origin.json")
    if (
        origin["lineage"] != line["identity"]
        or origin["update"]
        or origin["identity"] != commits[1][2]
        or line["origin"] != "fresh"
        or line["revision"] != jobs[0]["revision"]
    ):
        raise ValueError("origin mismatch")
    labels = stats["labels"]
    initial = checked(root / "engineering.json", line["engineering"])
    target = state["run"]["target"]
    qualified = state["run"]["qualified"]
    qualification = checked(root / "exposure.json") if qualified else None
    if qualified and (
        qualification["target"] != target or qualification["lineage"] != line["identity"]
    ):
        raise ValueError("exposure drift")
    return dict(
        version=2,
        revision=line["revision"],  # The historical initialization source.
        **(dict(treatment=CHANGE.copy()) if amended else {}),
        lineage=line["identity"],
        corpus=line["corpus"],
        material=line["material"],
        instruction=line["instruction"],
        generation=key,
        previous=state["parent"],
        updated=stamp(at),
        ledger_row=state["job"],
        **(dict(managed_pauses=pauses) if pauses else {}),
        next_attempt=continuation,
        job_count=len(jobs),
        resumptions=restored,
        fresh=True,
        origin=origin["identity"],
        initial_model=origin["files"]["model.safetensors"],
        resource_readings=samples(root / "readings.jsonl", jobs, at),
        qualified=qualified,
        **stats,
        attempts=attempts,
        abandoned=attempts - stats["position"],
        target=target * NATURAL,
        planned_events=sum(phases(target)),
        remaining_schedule_seconds=qualification["remaining"] if qualified else None,
        planning_seconds=qualification["mean_planning_seconds"] if qualified else None,
        qualification={
            k: qualification[k]
            for k in (
                "labels",
                "phases",
                "source",
                "text_seconds",
                "event_seconds",
                "early_loss",
                "late_loss",
                "event_early",
                "event_late",
                "clipped",
                "application_seconds",
                "peak",
            )
        }
        if qualified
        else None,
        ledger=dict(
            closed_at_boundary=ended,
            as_of=stamp(live["heartbeat"]),
            campaign_seconds=charge,
            training_seconds=train,
            charged_targets_per_second=labels / train if ended else None,
            elapsed_wall_to_save=at - AUTHORITY["received"],
            phase_seconds={
                phase: sum(r["seconds"] for r in ledger if r["phase"] == phase)
                for phase in sorted({r["phase"] for r in ledger})
            },
        ),
        saves=dict(
            count=cost[0],
            seconds=cost[1],
            longest=cost[2],
            through_qualification=[[n, h] for job, n, h in commits if n <= line["qualification"]],
        ),
        baseline=initial["initial"],
    )


def check(data):
    """Recompute the exposure arithmetic and cross-check published material and timings."""

    def demand(value, reason):
        if not value:
            raise ValueError(reason)

    def near(a, b):
        return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)

    natural = read(FIGURES / "iv-corpus.json")
    events = read(FIGURES / "iv-events.json")
    initial = read(FIGURES / "iv-engineering.json")
    for name, source in (("corpus", natural), ("material", events)):
        demand(data[name] == initial[name] == source["identity"], name)
    demand(data["baseline"] == initial["initial"], "baseline")
    demand(
        data["instruction"] == initial["instruction"] == natural["instruction"]["identity"], "SFT"
    )
    n = data["position"]
    demand(data["revision"] == ORIGINAL, "initial production revision")
    if n > BOUNDARY.update or "treatment" in data:
        demand(
            data.get("treatment") == CHANGE
            and n >= BOUNDARY.update
            and data["ledger_row"] >= CHANGE["first_job"],
            "treatment revision",
        )
    t = data["text"]
    p = data["events"]
    counts = data["totals"]
    clock = Cursor(t["applications"], p["applications"])
    demand(data["clocks"] == clock.clocks and n == clock.update, "optimizer groups")
    demand(data["attempts"] == n + data["abandoned"] and data["abandoned"] >= 0, "attempts")
    demand(data["labels"] == clock.labels == counts["natural"], "natural labels")
    demand(data["target"] % NATURAL == 0 and data["target"] >= clock.labels, "target")
    target = data["target"] // NATURAL
    demand(data["planned_events"] == sum(phases(target)), "planned events")
    item = clock.next(target)
    continuation = data["next_attempt"]
    if continuation:
        demand(
            item
            and continuation["position"] == n + 1
            and continuation["clocks"] == clock.advance(item).clocks
            and len(continuation["work"]) == 64,
            "continuation",
        )
    expected = Counter(t["counts"])
    expected.update(p["counts"])
    demand(counts == dict(expected), "loss denominators")
    demand(
        counts["route"] + counts["supplied"] == counts["presentations"] == 16 * clock.events,
        "event masks",
    )
    demand(counts["halt"] + counts["eighth"] == counts["action"], "halts")
    demand(all(0 <= a <= b and b > 0 for a, b in p["teacher"].values()), "diagnostic range")
    for name, field in (
        ("first", "calls"),
        ("recall", "calls"),
        ("write", "action"),
        ("token", "answer"),
        ("eighth", "eighth"),
    ):
        demand(p["teacher"].get(name, [0, 0])[1] == counts[field], "teacher denominators")
    demand(p["teacher"]["false_call"][1] == counts["route"] - counts["calls"], "no-call")
    for k, w in (("text", t), ("event", p)):
        demand(
            sum(data["depths"][k].values())
            == sum(data["contexts"][k].values())
            == w["applications"],
            "geometry",
        )
        demand(
            abs(sum(w["mean_squared_gradient_share"].values()) - 1) < 0.00001
            and 0 < w["mean_clip"] <= 1
            and w["clipped"] <= w["applications"],
            "clipping",
        )
    if clock.events > BOUNDARY.events:
        after = data["grounded_events"]
        new = after["counts"]
        demand(
            after["applications"] == clock.events - BOUNDARY.events
            and new["presentations"] == after["applications"] * 16
            and new["route"] + new["supplied"] == new["presentations"]
            and new["linked"] + new["singleton_or_first"] == new["previous"]
            and (new["revised"] + new["unchanged"]) * 2 == new["version"]
            and new["action"] == new["eighth"] + new["halt"]
            and new["read_ok"] + new["unavailable"] + new["invalid"]
            == new["supplied"] + new["calls"]
            and all(0 <= v <= counts[k] for k, v in new.items())
            and after["synchronized"] <= p["synchronized"]
            and after["optimizer"] <= p["optimizer"],
            "corrected exposure",
        )
        shapes = after["by_shape"]
        demand(
            sum(s["applications"] for s in shapes.values()) == after["applications"]
            and sum(s["cold"] for s in shapes.values()) == after["cold"]
            and near(sum(s["seconds"] for s in shapes.values()), after["synchronized"])
            and all(
                0 <= s["cold"] <= s["applications"] <= p["by_shape"][k]["applications"]
                and 0 <= s["cold_seconds"] <= s["seconds"] <= p["by_shape"][k]["seconds"]
                for k, s in shapes.items()
            ),
            "corrected shape timings",
        )
    demand(data["clipping"] == t["clipped"] + p["clipped"], "clipped total")
    demand(
        data["inactive_verified"] > 0
        and data["event_projection"][0] == 0
        and data["event_projection"][1] > 0
        and min(data["event_gain"]) > 0,
        "gradient transition",
    )
    demand(0 < data["peak"] <= 11 << 30, "device limit")
    tele = data["resource_readings"]
    demand(
        0 <= tele["on_battery"] <= tele["samples"]
        and 0 <= tele["thermal_warnings"] <= tele["samples"],
        "readings",
    )
    demand(all(value <= tele["maximum"][k] for k, value in tele["minimum"].items()), "extrema")
    if "resumptions" in data:
        resumes = data["resumptions"]
        demand(len(resumes) < data["job_count"], "resume count")
        demand(
            [v["first"] for v in resumes] == sorted({v["first"] for v in resumes}), "resume cursor"
        )
        for item in resumes:
            demand(
                1 < item["first"] <= n
                and 0 < item["step_seconds"] <= item["to_first_append"]
                and len(item["work"]) == 64
                and item["job"] <= data["ledger_row"],
                "first application",
            )
        swap = tele["swap_mib_by_job"]
        demand(
            0 < len(swap) <= data["job_count"]
            and all(0 <= v["baseline"] <= v["peak"] for v in swap.values())
            and max(v["peak"] for v in swap.values()) == tele["maximum"]["swap_used_mib"],
            "swap growth",
        )
    commits = data["saves"]["through_qualification"]
    demand(
        commits[1] == [0, data["origin"]]
        and data["fresh"]
        and len(commits) <= data["saves"]["count"],
        "origin",
    )
    if data["qualified"]:
        demand(
            n >= 512 and commits[-1][0] == 512 and data["health"][0]["update"] == 512,
            "qualification",
        )
        if n == 512:
            demand(
                commits[-1][1] == data["generation"] and commits[-2][1] == data["previous"],
                "generation",
            )
    for field in ("origin", "initial_model", "generation", "previous", "lineage", "revision"):
        value = data[field]
        demand(
            len(value) == (40 if field == "revision" else 64)
            and set(value) <= set("0123456789abcdef"),
            "digest",
        )
    demand(
        data["domains"] == dict(Counter(work(i)[0] for i in range(clock.text))), "domain exposure"
    )
    duration = data["application_seconds"]
    demand(
        near(t["synchronized"] + p["synchronized"], duration)
        and near(duration * data["targets_per_second"], clock.labels),
        "synchronized speed",
    )
    timing = data["blocks_of_400"]
    demand(timing["count"] == n // 400, "speed blocks")
    ledger = data["ledger"]
    if "windows" in timing:
        complete = timing["windows"]
        tail = timing["partial"]
        demand(len(complete) == n // 400 and bool(tail) == bool(n % 400), "speed windows")
        series = complete + ([tail] if tail else [])
        for i, w in enumerate(series):
            size = min(400, n - 400 * i)
            largest = w["longest_interval"]
            demand(
                0 <= w["labels"] <= size * NATURAL
                and w["labels"] % NATURAL == 0
                and w["synchronized"] > 0
                and 0 < largest <= w["elapsed"]
                and 0 <= w["gaps_over_15s"] <= size
                and bool(w["gaps_over_15s"]) == (largest > 15),
                "timing interval",
            )
        demand(
            sum(w["labels"] for w in series) == clock.labels
            and near(sum(w["synchronized"] for w in series), duration)
            and sum(w["elapsed"] for w in series) <= ledger["elapsed_wall_to_save"],
            "timing totals",
        )
        if complete:
            speeds = [w["labels"] / w["synchronized"] for w in complete]
            for name, v in (
                ("first", speeds[0]),
                ("last", speeds[-1]),
                ("minimum", min(speeds)),
                ("median", statistics.median(speeds)),
            ):
                demand(near(timing[name], v), "speed summary")
    phases_cost = ledger["phase_seconds"]
    demand(
        near(sum(phases_cost.values()), ledger["campaign_seconds"])
        and phases_cost["mixed-training"] == ledger["training_seconds"]
        and ledger["campaign_seconds"] <= AUTHORITY["seconds"],
        "charged time",
    )
    last_job = 0
    for stop in data.get("managed_pauses", []):
        demand(
            set(stop) == {"job", "reason", "applied", "durable", "previous"}
            and stop["reason"] in ("managed SIGTERM", "managed SIGINT")
            and last_job < stop["job"] <= data["ledger_row"]
            and 0 <= stop["previous"] <= stop["durable"] == stop["applied"] <= n,
            "managed stop",
        )
        last_job = stop["job"]
        if last_job == data["ledger_row"]:
            demand(stop["durable"] == n and ledger["closed_at_boundary"], "managed stop")
    if ledger["closed_at_boundary"]:
        demand(
            near(ledger["charged_targets_per_second"] * ledger["training_seconds"], clock.labels),
            "charged speed",
        )
    else:
        demand(ledger["charged_targets_per_second"] is None, "open job")
    width = data["block_size"]
    blocks = data["blocks"]
    demand(len(blocks) == n // width, "loss blocks")
    for i, b in enumerate(blocks):
        demand(
            b["first"] == i * width + 1
            and b["last"] == (i + 1) * width
            and b["text"] // NATURAL + b["event"] // 16 == width,
            "block bounds",
        )
    if data["version"] == 2:
        partial = data["partial"]
        demand((partial is not None) == bool(n % width), "missing tail")
        if partial:
            demand(
                partial["first"] == n // width * width + 1 and partial["last"] == n,
                "partial window",
            )
        blocks = blocks + ([partial] if partial else [])
        table = {
            "route_recall": "recall",
            "false_calls": "false_call",
            "first_correct": "first",
            "write_correct": "write",
            "operation_correct": "operation",
            "eighth_correct": "eighth",
            "saturated": "saturation",
            "token_correct": "token",
        }
        combined = Counter()
        sums = Counter()
        for b in blocks:
            c = b["counts"]
            combined.update(c)
            demand(
                b["text"] == c.get("natural", 0)
                and b["event"] == c.get("presentations", 0)
                and b["text"] % NATURAL == b["event"] % 16 == 0
                and b["text"] // NATURAL + b["event"] // 16 == b["last"] - b["first"] + 1,
                "window geometry",
            )
            for key, v in b["losses"].items():
                demand(math.isfinite(v) and v >= -1e-5 and c[key] > 0, "loss value")
                sums[key] += v * c[key]
            demand(
                all(0 <= b[key][0] <= b[key][1] for key in table)
                and b["write_correct"][0] <= b["operation_correct"][0]
                and b["write_correct"][1] == b["operation_correct"][1] == c.get("action", 0)
                and b["first_correct"][1] == b["route_recall"][1] == c.get("calls", 0)
                and b["first_correct"][0] <= b["write_correct"][0]
                and b["eighth_correct"][1] == c.get("eighth", 0)
                and b["saturated"][1]
                == b["false_calls"][1] + b["route_recall"][1]
                == c.get("route", 0)
                and b["token_correct"][1] == c.get("answer", 0),
                "window diagnostics",
            )
        demand(
            combined == Counter(counts)
            and sum(b["clipped"] for b in blocks) == data["clipping"]
            and sum(b["event_clipped"] for b in blocks) == p["clipped"],
            "window labels",
        )
        for key, metric in table.items():
            demand(
                [sum(b[key][i] for b in blocks) for i in (0, 1)]
                == p["teacher"].get(metric, [0, 0]),
                "diagnostic sum",
            )
        for key, stream in (("text", t), ("event", p)):
            timing = list(stream["by_shape"].values())
            demand(
                sum(v["applications"] for v in timing) == stream["applications"]
                and sum(v["cold"] for v in timing) == stream["cold"]
                and near(sum(v["seconds"] for v in timing), stream["synchronized"])
                and near(
                    sum(b["clip_sum"][key] for b in blocks),
                    stream["mean_clip"] * stream["applications"],
                ),
                "stream totals",
            )
            for term, v in stream["losses"].items():
                demand(near(sums[term], v * counts[term]), "loss sum")
    else:
        demand(data["version"] == 1, "report format")
    if n % width == 0 or data["version"] == 2:
        demand(
            sum(x["text"] for x in blocks) == clock.labels
            and sum(x["event"] for x in blocks) == counts["presentations"]
            and near(sum(x["synchronized"] for x in blocks), duration),
            "block totals",
        )
    if data["qualified"]:
        q = data["qualification"]
        demand(
            q["labels"] == data["target"]
            and q["phases"] == list(phases(target))
            and q["source"] == 512,
            "exposure decision",
        )
        demand(
            q["early_loss"] > q["late_loss"] or q["event_early"] > q["event_late"],
            "initial learning",
        )
        if n == 512:
            demand(
                near(q["application_seconds"], duration)
                and q["clipped"] == data["clipping"]
                and q["peak"] == data["peak"],
                "qualification diagnostics",
            )
    for value in (data["baseline"], *[entry["language"] for entry in data["health"]]):
        demand(
            all(value[k] == data["baseline"][k] for k in ("bytes", "context", "depth", "split")),
            "language sample",
        )
        for k, v in value["domains"].items():
            demand(
                v["bytes"] == data["baseline"]["domains"][k]["bytes"]
                and near(v["nll"], v["bpb"] * v["bytes"] * math.log(2)),
                "language domain",
            )
        domains = list(value["domains"].values())
        demand(
            sum(d["bytes"] for d in domains) == value["bytes"]
            and near(sum(d["nll"] for d in domains), value["bpb"] * value["bytes"] * math.log(2)),
            "held-out byte denominator",
        )
    return n


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--live", action="store_true", help="assemble a committed summary from the local journal"
    )
    args.add_argument("--through", type=int, help="require a specific retained generation position")
    args.add_argument("--check", type=Path, default=FIGURES / "iv-qualification.json")
    choice = args.parse_args()
    if choice.live:
        data = measurement(through=choice.through)
        check(data)
        print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
    else:
        data = json.loads(choice.check.read_bytes())
        print("Verified committed optimizer applications", check(data))


if __name__ == "__main__":
    main()
