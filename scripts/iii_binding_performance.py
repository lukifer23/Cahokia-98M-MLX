"""Render the public matched training trajectory and its cost ledger."""

import argparse
from datetime import datetime
import json
from math import ceil, floor
from statistics import median

from cahokia.iii.artifacts import sign
from scripts import iii_binding_telemetry as telemetry
from scripts import iii_binding_training as training
from scripts import iii_extension_training as history
from scripts.retention.figures import Chart, INK, GRID, CALLED, CONTROL, MUTED, RUST
from scripts.retention.trajectory import table

FIGURES = training.base.FIGURES
PAGE = FIGURES.parent / "iii" / "BINDING_TRAINING.md"
PLOT = FIGURES / (training.NAME + ".svg")
SPEED = FIGURES / "iii-binding-speed.json"


def chart(x, old):
    """Align at the same applied updates, including the partial inherited block."""
    new = x["blocks"]
    control = old["blocks"][: len(new)]
    if not new or any(a["end"] != b["end"] for a, b in zip(new, control, strict=True)):
        raise ValueError("mismatched blocks")
    c = Chart(
        "BINDING AND STATE CORRECTION     /     TRAINING",
        f"Matched training through update {x['update']:,}",
        "Each observation spans the same optimizer updates. Both arms use the same natural batches and depth schedule.",
        812,
    )
    c.legend(35, 157, "Binding", CALLED)
    c.legend(163, 157, "Control", CONTROL)
    c.label(1104, 157, "Synchronized time includes cold calls", 16, MUTED, 500, "end")

    def panel(col, row, title, note, read, step, fmt, threshold=False):
        x0 = 34 + 552 * col
        y0 = 202 + 284 * row
        left = x0 + 69
        top = y0 + 59
        width, height = 426, 147
        c.label(x0, y0, title, 21, INK, 680)
        c.label(x0, y0 + 26, note, 15, MUTED)
        lines = [
            ([read(b) for b in group], color)
            for group, color in ((control, CONTROL), (new, CALLED))
        ]
        rules = [x["control_rate"] * scale for scale in (0.95, 0.9)] if threshold else []
        values = lines[0][0] + lines[1][0] + rules
        low = step * floor(min(values) / step)
        high = step * ceil(max(values) / step)
        if high - low < 2 * step:
            low = max(0, low - step)
            high += step

        def tx(j):
            return left + width * j / (len(new) - 1)

        def ty(v):
            return top + height * (high - v) / (high - low)

        for tick in (low, (low + high) / 2, high):
            c.bar(left, ty(tick), width, 1, GRID, 0)
            c.label(left - 9, ty(tick) + 5, format(tick, fmt), 14, MUTED, 450, "end")
        for j in (0, round((len(new) - 1) / 3), round((len(new) - 1) * 2 / 3), len(new) - 1):
            c.label(tx(j), top + height + 26, f"{new[j]['end']:,}", 14, MUTED, 450, "middle")
        for v in rules:
            c.out.append(
                f'<path d="M{left} {ty(v):.1f}h{width}" stroke="{RUST}" stroke-width="1.5" stroke-dasharray="6 4"/>'
            )
        for values, color in lines:
            points = " ".join(f"{tx(j):.1f},{ty(v):.1f}" for j, v in enumerate(values))
            c.out.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="2.1" stroke-linejoin="round" fill="none"/>'
            )
            for j, v in enumerate(values):
                c.out.append(f'<circle cx="{tx(j):.1f}" cy="{ty(v):.1f}" r="2.3" fill="{color}"/>')

    panel(
        0,
        0,
        "Natural loss",
        "Nats per target on matched text",
        lambda b: b["text"]["loss"],
        0.05,
        ".3f",
    )
    panel(
        1,
        0,
        "Procedural loss",
        "Objectives use different procedural examples",
        lambda b: b["event"]["loss"],
        0.05,
        ".3f",
    )
    panel(
        0,
        1,
        "Natural targets per second",
        "Dashed lines mark 95% and 90% of the reference",
        lambda b: b["rate"],
        50,
        ",.0f",
        True,
    )
    panel(
        1,
        1,
        "Procedural batches clipped",
        "Percentage of batches with a norm above one",
        lambda b: 100 * b["event"]["clipped"] / b["event"]["n"],
        10,
        ".0f",
    )
    return c.finish(
        "Each speed block spans 400 updates. The first includes 136 inherited updates. Loss and clipping cover new batches only."
    )


def difference(cell, key="synchronized_seconds"):
    return cell["candidate"][key] - cell["control"][key]


def timing_table(x):
    names = (
        "preparation_seconds",
        "forward_backward_seconds",
        "reduction_seconds",
        "optimizer_seconds",
        "synchronized_seconds",
        "active_seconds",
    )

    def entry(k, v):
        return [k, f"{v['n']:,}", *[f"{v[t]:,.3f}" for t in names]]

    rows = []
    for k, v in sorted(x["timing"].items()):
        for temp in ("cold", "warm"):
            rows.append(entry(k + " " + temp, v[temp]))
    for stream, group in x["streams"].items():
        rows.append(entry(stream + " total", dict(n=group["n"], **group["times"])))
    return table(
        [
            "Stream / depth",
            "Batches",
            "Prep s",
            "Forward + backward s",
            "Reduction s",
            "Optimizer s",
            "Sync s",
            "Application s",
        ],
        rows,
    )


def paired_timing(x):
    out = [
        "The two columns of synchronized time cover the same updates. A cold pair includes a first call to that stream and depth in at least one arm. The remaining rows are warm in both. Positive differences mean Binding took longer.",
        "",
    ]
    rows = []
    for name, cell in sorted(x["paired_timing"].items()):
        k, temp = name.split("/")
        rows.append(
            [
                k + (" cold in either" if temp == "cold_either" else " warm in both"),
                f"{cell['n']:,}",
                *[f"{cell[arm]['synchronized_seconds']:,.3f}" for arm in ("control", "candidate")],
                *[
                    f"{difference(cell, key):+,.3f}"
                    for key in (
                        "forward_backward_seconds",
                        "optimizer_seconds",
                        "synchronized_seconds",
                    )
                ],
            ]
        )
    out += table(
        [
            "Paired updates",
            "N",
            "Control s",
            "Binding s",
            "Δ gradient s",
            "Δ optimizer s",
            "Δ sync s",
        ],
        rows,
    )
    if x["diagnostics"]:
        out += [
            "### Speed flags",
            "",
            "The table partitions the synchronized time difference from the matched control over each flagged block. The 95% test uses the higher historical reference. The warm and cold partitions describe elapsed cost. They do not identify the cause of a slowdown.",
            "",
        ]
        flags = {b["end"]: b for b in x["blocks"]}
        rows = []
        for v in x["diagnostics"]:
            b = flags[v["end"]]
            strata = v["strata"]

            def delta(*, prefix="", suffix=""):
                return sum(
                    difference(a)
                    for k, a in strata.items()
                    if k.startswith(prefix) and k.endswith(suffix)
                )

            rows.append(
                [
                    f"{b['end']:,}",
                    f"{b['rate']:,.2f}",
                    f"{b['rate'] / x['control_rate']:.2%}",
                    f"{delta(suffix='/cold_either'):+.3f}",
                    f"{delta(suffix='/warm_both'):+.3f}",
                    f"{delta(prefix='text/'):+.3f}",
                    f"{delta(prefix='event/'):+.3f}",
                    f"{delta():+.3f}",
                ]
            )
        out += table(
            [
                "Through",
                "Targets/s",
                "Reference",
                "Δ cold s",
                "Δ warm s",
                "Δ text s",
                "Δ event s",
                "Total Δ s",
            ],
            rows,
        )
        out += [
            "Cold plus warm and text plus event give the same total separately. The first interval includes identical inherited time, which cancels in this difference.",
            "",
        ]
    return out


def optimization(x):
    out = ["## Exposure and gradients", ""]
    v = x["counts"]
    out += [
        f"The matched schedule delivered {v['natural']:,} additional natural targets and {v['rows']:,} procedural presentations. Of {v['routing']:,} route labels, {v['calls']:,} required computation. The journal contains {v['assistant']:,} assistant labels, {v['fields']:,} program fields and {v['places']:,} numerical place labels.",
        "",
    ]
    out += table(
        [
            "Stream / depth",
            "Applications",
            "Warm median ms",
            "Loss",
            "Median preclip norm",
            "Clipped",
        ],
        [
            [
                name,
                f"{a['n']:,}",
                f"{a['ms']:.2f}",
                f"{a['loss']:.5f}",
                f"{a['median_norm']:.4f}",
                f"{a['clipped']:,} ({a['clipped'] / a['n']:.2%})",
            ]
            for name, a in sorted(x["depths"].items())
        ],
    )
    out += [
        "Training assigns different batches to different depths. Compare inference at fixed inputs to assess the effect of additional recurrent passes.",
        "",
    ]
    out += history.concentration(x)
    rows = []
    for k in sorted(x["streams"]["event"]["components"]):

        def stream(s):
            a = x["streams"][s]["components"][k]
            return [f"{a['nonzero']:,}", f"{a['mean_squared_share']:.6%}"]

        rows.append([k, *stream("text"), *stream("event")])
    out += [
        "### Parameter groups",
        "",
        "Each share averages the fraction of squared preclip norm attributable to a parameter group on each step. Different sizes, normalization and optimizer rules limit comparisons across groups.",
        "",
    ]
    out += table(["Group", "Text nonzero", "Text share", "Event nonzero", "Event share"], rows)
    out += [
        f"The worker measured {x['movement']['samples']} procedural applications at the prescribed 32-event cadence. Each value divides the norm of the change by the incoming parameter norm for the same tensor. These samples do not give the total path length.",
        "",
    ]
    out += table(
        ["Sampled tensor", "Nonzero", "Median relative step", "Maximum relative step"],
        [
            [k, v["nonzero"], f"{v['median']:.7f}", f"{v['maximum']:.7f}"]
            for k, v in sorted(x["movement"]["relative"].items())
        ],
    )
    return out


def speed(x, old):
    """Derive a small public ledger of complete registered intervals and ticket costs."""
    blocks = x["blocks"]
    control = {b["end"]: b for b in old["blocks"]}

    def summary(records):
        rates = [b["rate"] for b in records]
        if not rates:
            return dict(n=0)
        return dict(
            n=len(records),
            minimum=min(rates),
            median=median(rates),
            latest=rates[-1],
            diagnostic=sum(b["diagnostic"] for b in records),
            slow=sum(b["slow"] for b in records),
            cold_text=sum(b["cold_text"] for b in records),
            cold_event=sum(b["cold_event"] for b in records),
            cold_seconds=sum(b["cold_seconds"] for b in records),
            matched_ratio=median(b["rate"] / control[b["end"]]["rate"] for b in records),
            slower_than_matched=sum(b["rate"] < control[b["end"]]["rate"] for b in records),
        )

    warm = [b for b in blocks if b["kind"] == "within" and not (b["cold_text"] or b["cold_event"])]
    groups = {
        kind: summary([b for b in blocks if b["kind"] == kind])
        for kind in ("inherited", "crossing", "within")
    }
    attempts = x["attempts"]
    at = datetime.fromisoformat(attempts[-1]["finish_utc"]).timestamp()
    remaining = (283398144 - x["targets"]) / x["charged_rate"]
    seal = training.development.publication(training.pause.NAME)["attempts"][0]["charged"]
    items = []
    for a in attempts:
        items.append(
            dict(
                **training.base.select(a, "ledger", "applied", "charged", "memory", "resources"),
                saves=len(a["saves"]),
                save_seconds=sum(v for _, v in a["saves"]),
            )
        )
    return sign(
        dict(
            version=SPEED.stem,
            source=x["identity"],
            control=old["identity"],
            observations=telemetry.verify(training.development.publication(telemetry.NAME), x)[
                "tickets"
            ],
            update=x["update"],
            ledger=x["budget"]["tail"],
            reference=x["control_rate"],
            cutoff=x["deadline"],
            charged=x["charged"],
            charged_rate=x["charged_rate"],
            synchronized_rate=x["synchronized_rate"],
            remaining_at_close=dict(
                wall_seconds=x["deadline"] - at,
                charged_seconds=x["active_limit"] - seal - x["charged"],
                disposition=x["disposition"],
                binding_seconds_authorized=0,
                estimated_successor_text_seconds_at_prior_rate=remaining,
            ),
            tickets=items,
            checkpoint_seconds=sum(a["save_seconds"] for a in items),
            complete=summary(blocks),
            groups=groups,
            warm=summary(warm),
            warm_first=summary(warm[: len(warm) // 2]),
            warm_last=summary(warm[len(warm) // 2 :]),
            edges=x["edges"],
            intervals=[
                dict(
                    **training.base.select(
                        b,
                        "start",
                        "end",
                        "ledgers",
                        "inherited",
                        "kind",
                        "rate",
                        "cold_text",
                        "cold_event",
                        "cold_seconds",
                        "diagnostic",
                        "slow",
                    ),
                    control_rate=control[b["end"]]["rate"],
                )
                for b in blocks
            ],
        )
    )


def persistent_timing(x, old):
    """Match both the work positions and the enclosing ledger horizons."""
    out = [
        "### Warm timing by depth",
        "",
        "Each entry is the median difference in milliseconds per matched application, Binding minus control. Each pair is warm in both processes. The final column counts strictly longer synchronized steps. Text pairs share inputs. Event pairs share positions and depths but may differ in content and length.",
        "",
    ]
    out += table(
        [
            "Stream / depth",
            "N",
            "Δ prep",
            "Δ fwd + bwd",
            "Δ reduction",
            "Δ optimizer",
            "Δ sync",
            "Δ application",
            "Slower",
        ],
        [
            [
                k,
                f"{v['n']:,}",
                *[f"{1e3 * v['times'][t]['median_delta']:+.3f}" for t in training.TIMES],
                f"{v['times']['synchronized_seconds']['slower'] / v['n']:.1%}",
            ]
            for k, v in sorted(x["warm_pairs"].items())
        ],
    )
    rows = []
    for arm in ("control", "candidate"):
        data = (
            [a["closure"] for a in old["attempts"] if a["start"] < x["update"]]
            if arm == "control"
            else x["attempts"]
        )
        if (
            not data
            or data[-1]["applied"] < x["update"]
            or (arm == "candidate" and data[-1]["applied"] != x["update"])
        ):
            raise ValueError("incomplete ledger horizon")
        aligned = data[-1]["applied"] == x["update"]
        charged = sum(a["charged"] for a in data) if aligned else None
        saves = [t for a in data for u, t in a["saves"] if u <= x["update"]]
        active = sum(v[arm]["active_seconds"] for v in x["paired_timing"].values())
        h = x["health_clocks"][arm]
        docs, decode = (sum(v[k] for v in h) for k in ("documents", "decoding"))
        rest = charged - active - sum(saves) - docs - decode if aligned else None
        if aligned and rest < 0:
            raise ValueError("overlapping clocks")
        rows.append(
            [
                "Control" if arm == "control" else "Binding",
                len(data),
                f"{charged:,.3f}" if aligned else "—",
                f"{active:,.3f}",
                len(saves),
                f"{sum(saves):.3f}",
                f"{median(saves):.3f}",
                len(h),
                f"{docs:.3f}",
                f"{decode:.3f}",
                f"{rest:.3f}" if aligned else "—",
            ]
        )
    out += ["### Costs outside applications", ""]
    out += table(
        [
            "Arm",
            "Tickets",
            "Charged s",
            "Applications s",
            "Saves",
            "Save s",
            "Median save s",
            "Checks",
            "Documents s",
            "Decoding s",
            "Other s",
        ],
        rows,
    )
    out += [
        "The control ticket continued beyond the cut. Count its applications, actual saves and health checks up to the same update. Its partial charge and remainder are unknown. Documents and decoding sum the recorded portions of periodic health checks. Other time includes restoration, health setup, untimed checks, journal and resource work, and closure. The receipts do not isolate every component. The extra qualification and pause boundaries add overhead to the Binding arm.",
        "",
    ]
    return out


def speed_table(x, old):
    v = speed(x, old)
    rows = []
    for name, cell in (
        ("Complete", v["complete"]),
        ("Includes parent", v["groups"]["inherited"]),
        ("Later ticket changes", v["groups"]["crossing"]),
        ("One ticket", v["groups"]["within"]),
        ("One ticket, all warm", v["warm"]),
        ("Warm first half", v["warm_first"]),
        ("Warm second half", v["warm_last"]),
    ):
        if not cell["n"]:
            continue
        rows.append(
            [
                name,
                cell["n"],
                *[f"{cell[k]:,.2f}" for k in ("minimum", "median", "latest")],
                cell["diagnostic"],
                cell["slow"],
                cell["cold_text"],
                cell["cold_event"],
                f"{cell['matched_ratio']:.2%}",
                cell["slower_than_matched"],
            ]
        )
    text = table(
        [
            "Window",
            "Blocks",
            "Min/s",
            "Median/s",
            "Latest/s",
            "≤95%",
            "≤90%",
            "Cold text",
            "Cold event",
            "Median vs control",
            "Below control",
        ],
        rows,
    )
    text += [
        "The [compact speed ledger](../figures/iii-binding-speed.json) lists every complete block with its contributing Binding tickets. The first block spans the parent, both qualifications and the first training ticket. Later ticket changes exclude that block. The one-ticket rows overlap. The two warm halves split chronologically, assigning any extra block to the second half.",
        "",
        "The last two columns compare each block with the identical interval in the completed extension. The 95% and 90% counts use the fixed registered reference. Cold calls are first uses of a stream and depth in that process. All calls still count toward the guard.",
        "",
    ]
    r = v["remaining_at_close"]
    text += [
        f"The operator ended Binding at this point. The nominal unused balance of {r['charged_seconds']:,.0f} charged and {r['wall_seconds']:,.0f} elapsed seconds cannot fund more Binding work. At the measured charged rate, the same text distance to the 30% milestone would take {r['estimated_successor_text_seconds_at_prior_rate'] / 3600:.2f} training hours. The III.2 architecture, assessments and idle time can change the actual duration.",
        "",
    ]
    return text


def observed_resources(x):
    data = telemetry.verify(training.development.publication(telemetry.NAME), x)
    out = [
        "### Resource observations",
        "",
        "The [sample ledger](../figures/iii-binding-telemetry.json) covers distinct archived training statuses checked against the closed journal and durable saves. Counts reflect irregular sampling after observation began. The worker polls its own guards more often. Each sampled value uses the latest guard reading available at that update. Ranges describe these observations only.",
        "",
    ]

    def bounds(s, k, scale=1, places=2):
        cell = s[k]
        if not cell["n"]:
            return "unavailable"
        return "–".join(f"{cell[t] / scale:.{places}f}" for t in ("minimum", "maximum"))

    out += table(
        [
            "Row",
            "Samples",
            "Applied range",
            "AC",
            "Thermal warnings",
            "Free memory %",
            "Swap MiB",
            "Free disk GiB",
            "MLX active GiB",
            "Cache GiB",
            "GPU use %",
        ],
        [
            [
                i,
                v["n"],
                f"{v['first']:,}–{v['last']:,}",
                v["on_ac"],
                v["thermal"],
                bounds(v, "memory_free_percent", places=0),
                bounds(v, "swap_used_mib"),
                bounds(v, "free_disk_gib"),
                bounds(v, "active", 2**30),
                bounds(v, "cache", 2**30),
                bounds(v, "gpu_device_utilization_percent", places=0),
            ]
            for i, v in sorted(data["tickets"].items())
        ],
    )
    out += [
        "Swap and free space are system-wide. MLX memory and cache are process readings. The closing observations above and the campaign inventory cover separate times.",
        "",
    ]
    return out


def markdown(x):
    attempts = x["attempts"]
    counts = x["counts"]
    text, event = (x["streams"][k] for k in ("text", "event"))
    saved = sum(t for a in attempts for _, t in a["saves"])
    active = sum(v["times"]["active_seconds"] for v in (text, event))
    speed = [r["rate"] for r in x["blocks"]]
    slow = sum(r["slow"] for r in x["blocks"])
    peak = max(a["memory"]["peak"] for a in attempts)
    carried = x["update"] - x["blocks"][-1]["end"]
    out = [
        "# Binding and State Correction training",
        "",
        f"**{x['update']:,} applied and durable** · {x['update'] - training.START:,} of 35,586 updates · {x['targets']:,} cumulative natural targets.",
        "",
        "**Deliberate conclusion during the first segment.** Row 453 closed this comparison by operator direction. The 76,369 Binding endpoint was never measured. No pass or failure was assigned. The final checkpoint supplies the [Deliberation transition](DELIBERATION.md).",
        "",
        f"The [independent fork](BINDING.md) has consumed {text['n']:,} text and {event['n']:,} event batches since revised 40,783. The text batches, stream positions and depths match the corresponding prefix of the [historical extension](EXTENSION_TRAINING.md). The intervention changed {x['changed']:,} of these event batches, retaining the other {event['n'] - x['changed']:,}.",
        "",
        f"The [aggregate](../figures/{training.NAME}.json) binds checkpoint `{x['checkpoint']}` to {len(x['publications'])} confirmed publications, the [two qualification tickets](../figures/iii-binding-qualification.json) and every later training decision through ledger row {x['budget']['tail']}. The journal contains {counts['natural']:,} additional natural targets.",
        "",
        f"![Matched training losses, clipping and throughput](../figures/{PLOT.name})",
        "",
        "## Cost on the M3 Pro",
        "",
        f"Including qualification, {x['synchronized_seconds']:,.3f} synchronized seconds yielded **{x['synchronized_rate']:,.2f} natural targets/s**. The training ledger charged **{x['charged']:,.3f} seconds** or {x['charged_rate']:,.2f} targets/s. Both rates include procedural work. The separate material seal and all post-training assessment time are excluded.",
        "",
        f"Peak MLX allocation reached {peak / 2**30:.3f} GiB. Applications used {active:,.3f} seconds. The worker spent {saved:,.3f} seconds ({saved / x['charged']:.2%} of training charges) on covering, rolling and closing saves. The remaining {x['charged'] - saved - active:,.3f} seconds include restoration, monitoring, periodic validation and closure. The cost breakdown below separates measured portions of these checks.",
        "",
    ]
    out += table(
        [
            "Row",
            "Job",
            "From",
            "Through",
            "Charged s",
            "Save s",
            "Peak GiB",
            "Cache at close GiB",
            "Free GiB",
            "Swap MiB",
            "AC",
        ],
        [
            [
                a["ledger"],
                a["job"],
                f"{a['start']:,}",
                f"{a['applied']:,}",
                f"{a['charged']:,.3f}",
                f"{sum(t for _, t in a['saves']):.3f}",
                f"{a['memory']['peak'] / 2**30:.3f}",
                f"{a['memory']['cache'] / 2**30:.3f}",
                f"{a['resources']['free_disk_gib']:.2f}",
                f"{a['resources']['swap_used_mib']:.2f}",
                "yes" if a["resources"]["on_ac"] else "no",
            ]
            for a in attempts
        ],
    )
    out += [
        "Each ticket restored an exact saved model, optimizer and next-work proof. The first new application received a covering save. Resource columns other than peak are closing observations.",
        "",
    ]
    out += observed_resources(x)
    out += timing_table(x)
    out += [
        "Repeated calls after the first stream and depth combination within a process are warm. The synchronized and application clocks overlap. The latter includes preparation, sampled displacement and host work. Component clocks need not sum exactly to either total.",
        "",
        "## Matched speed",
        "",
        f"The {len(speed)} complete 400-update blocks ranged from {min(speed):,.2f} to {max(speed):,.2f} targets/s, with median {median(speed):,.2f}. The reference was {x['control_rate']:,.3f}. The 95% diagnostic threshold flagged {len(x['diagnostics'])} blocks and {slow} reached the 90% threshold. Two consecutive blocks at or below 90% force a stop.",
        "",
        f"The first interval starts at 40,648 with 136 inherited applications. Its loss and clipping summaries use only new batches. The overall throughput and exposure figures include the last {carried} updates after the final complete block.",
        "",
    ]
    old = training.base.verify(training.development.publication(training.base.NAME))
    out += speed_table(x, old)
    out += paired_timing(x)
    out += persistent_timing(x, old)
    out += optimization(x)
    out += [
        "## Repeated health checks",
        "",
        "These fixed 14 document groups and 12 procedural roots monitor the same small samples throughout training. They cannot select the endpoint. The time and record measurements each use a single root per check.",
        "",
    ]
    out += table(
        [
            "Update",
            "Pooled BPB",
            "Python BPB",
            "Clean /18",
            "False calls",
            "Required calls /23",
            "Supported exact /23",
            "Verified /24",
            "Clock transition",
            "Both record reads",
        ],
        [
            [
                f"{p['update']:,}",
                f"{p['pooled']:.5f}",
                f"{p['python']:.5f}",
                p["clean"],
                p["false"],
                p["calls"],
                p["joint"],
                p["exact"],
                p["clock"]["transition"],
                p["records"]["both"],
            ]
            for p in x["health"]
        ],
    )
    out += [
        "### Routing on the same health roots",
        "",
        "Each cell reports calls, mean marker probability and mean margin against the strongest alternative.",
        "",
    ]
    out += history.routing_table([(f"{p['update']:,}", p["routing"]) for p in x["health"]])
    out += [
        "[Replay instructions](OPERATIONS.md#binding-and-state-correction) · [Performance record](PERFORMANCE.md#binding-qualification) · [Qualification evidence](../figures/iii-binding-qualification.json)",
        "",
    ]
    return "\n".join(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    public = training.development.publication
    x = training.verify(public(training.NAME))
    old = training.base.verify(public(training.base.NAME))
    report = json.dumps(speed(x, old), indent=2, sort_keys=True, allow_nan=False) + "\n"
    for path, text in ((PAGE, markdown(x)), (PLOT, chart(x, old)), (SPEED, report)):
        if args.write:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError(f"stale {path.name}")
        print(path.name, len(text.encode()))


if __name__ == "__main__":
    main()
