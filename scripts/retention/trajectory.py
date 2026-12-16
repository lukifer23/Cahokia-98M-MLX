"""Render the last reported training prefix from the public journal aggregates."""

import argparse
from math import ceil, floor
from statistics import fmean
from cahokia.iii.artifacts import read_json
from cahokia.iii.schedule import BANDS, Cursor
from scripts.confluence_next import recipe
from scripts.confluence_analysis.repair_result import aggregate
from . import progress, report
from .figures import Chart, GRID, INK, MUTED, CALLED, CONTROL, SUPPLIED, RUST
from .material import BASE, END


def blocks(x):
    """The control and candidate curves line up on identical text update boundaries."""
    a = x["blocks"]
    n = len(a)
    b = aggregate("elementary-progress")["blocks"][:n]
    if not n or any(
        any(v[k] != u[k] for k in ("start", "end", "streams", "control"))
        for v, u in zip(a, b, strict=True)
    ):
        raise ValueError("different progress intervals")
    c = Chart(
        "ELEMENTARY RETENTION   /   TRAINING",
        f"{n*400:,} updates on the same natural schedule",
        "Each point covers 360 text batches and 40 event batches. The two recipes have different procedural examples.",
        810,
    )
    c.legend(35, 151, "Retention curriculum", CALLED)
    c.legend(278, 151, "Original elementary", CONTROL)
    c.label(1103, 151, f'Through update {a[-1]["end"]:,}', 16, MUTED, 550, "end")

    def panel(col, row, title, subtitle, get, unit, fmt, ref=False):
        x0 = 34 + 553 * col
        y0 = 202 + 282 * row
        c.label(x0, y0, title, 21, INK, 680)
        c.label(x0, y0 + 28, subtitle, 15, MUTED)
        left = x0 + 65
        width = 434
        top = y0 + 59
        height = 145
        lines = [([get(p) for p in v], color) for v, color in ((b, CONTROL), (a, CALLED))]
        vals = lines[0][0] + lines[1][0]
        rules = [a[0]["control"] * t for t in (0.95, 0.90)] if ref else []
        lo = max(0, floor(min(vals + rules) / unit) * unit)
        hi = ceil(max(vals + rules) / unit) * unit
        if hi - lo < unit * 2:
            lo = max(0, lo - unit)
            hi += unit

        def tx(i):
            return left + width * (i / (n - 1) if n > 1 else 0.5)

        def ty(v):
            return top + height * (hi - v) / (hi - lo)

        for value in [lo, (lo + hi) / 2, hi]:
            c.bar(left, ty(value), width, 1, GRID, 0)
            c.label(left - 10, ty(value) + 5, format(value, fmt), 14, MUTED, 450, "end")
        for rule in rules:
            c.out.append(
                f'<path d="M{left} {ty(rule):.2f}h{width}" stroke="{MUTED}" stroke-width="1.4" stroke-dasharray="6 5"/>'
            )
        for i in sorted({round(z * (n - 1) / 4) for z in range(5)}):
            c.label(tx(i), top + height + 24, i + 1, 14, MUTED, 450, "middle")
        for values, tint in lines:
            pts = " ".join(f"{tx(i):.1f},{ty(v):.1f}" for i, v in enumerate(values))
            c.out.append(
                f'<polyline points="{pts}" stroke="{tint}" stroke-width="2.4" stroke-linejoin="round" fill="none"/>'
            )
            for i, val in enumerate(values):
                c.out.append(f'<circle cx="{tx(i):.1f}" cy="{ty(val):.1f}" r="3.6" fill="{tint}"/>')

    panel(
        0,
        0,
        "Natural text loss",
        "Mean negative log likelihood in nats per target",
        lambda z: z["nll"],
        0.02,
        ".3f",
    )
    panel(
        1,
        0,
        "Procedural loss",
        "Mean objective per event update in its own mixture",
        lambda z: z["event_loss"],
        0.05,
        ".3f",
    )
    panel(
        0,
        1,
        "Synchronized natural targets per second",
        "Dashed rules mark 95% and 90% of control A speed",
        lambda z: z["rate"],
        50,
        ",.0f",
        True,
    )
    panel(
        1,
        1,
        "Event gradient norm",
        "Median per block before clipping at 1.0",
        lambda z: z["gradients"]["event"]["pre"],
        0.5,
        ".2f",
    )
    return c.finish(
        f'Horizontal axes show 400-update blocks. The remaining {x["tail"]} applications through {x["update"]:,} count toward exposure.'
    )


def table(header, rows):
    def line(row):
        if len(row) != len(header):
            raise ValueError("invalid report table")
        return "| " + " | ".join(map(str, row)) + " |"

    return [line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows), ""]


def scores(name, arm):
    v = arm["counts"]
    f = arm["families"]

    def hits(k, stat="joint"):
        row = f[k]
        denominator = "required" if stat == "joint" else "direct"
        return f"{row[stat]}/{row[denominator]}"

    return (
        name,
        f'{v["clean"]}/{v["direct"]}',
        v["false"],
        f'{v["joint"]}/{v["required"]}',
        hits("records", "clean"),
        hits("records"),
        hits("time", "clean"),
        hits("edit"),
        f'{arm["language"]["pooled"]["bpb"]:.4f}',
        f'{arm["language"]["python"]["bpb"]:.4f}',
    )


def checks(x):
    steps = x["intermediate"]
    if len(steps) != 3:
        raise ValueError("need all three registered checks")
    base = steps[0]["groups"]
    arms = [
        ("Correction", base["corrected"], SUPPLIED),
        ("Old endpoint", base["elementary"], CONTROL),
    ]
    arms.extend((f"{25*j}%", g["groups"]["candidate"], CALLED) for j, g in enumerate(steps, 1))
    c = Chart(
        "RETENTION    /    FIXED DEVELOPMENT SAMPLE",
        "How the same 96 scenarios changed during training",
        "Eight roots per family. Each column uses the same requests. The last three show the revised curriculum.",
        768,
    )
    for j, (title, g, tint) in enumerate(arms):
        x0 = 341 + 164 * j
        c.label(x0, 165, title, 17, tint, 650, "middle")
        c.label(x0, 188, f'{g["update"]:,}', 14, MUTED, 500, "middle")
    measures = [
        ("Clean direct", 152, lambda g: g["counts"]["clean"]),
        ("Joint computation", 176, lambda g: g["counts"]["joint"]),
        ("Both record replies", 8, lambda g: g["records"]["both"]),
        ("Record computation", 16, lambda g: g["families"]["records"]["joint"]),
        ("Register computation", 32, lambda g: g["families"]["register"]["joint"]),
        ("Program edits", 32, lambda g: g["families"]["edit"]["joint"]),
        ("Clock transitions", 8, lambda g: g["clock"]["transition"]),
        ("Missing clock correct", 8, lambda g: g["clock"]["missing"]),
        ("False calls", 152, lambda g: g["counts"]["false"]),
    ]
    for j, (title, n, get) in enumerate(measures):
        y = 228 + 56 * j
        c.label(34, y + 8, title, 17, INK, 600)
        for i, (_, a, tint) in enumerate(arms):
            left = 282 + 164 * i
            v = get(a)
            color = RUST if title == "False calls" and v else tint
            c.label(left + 59, y, f"{v}/{n}", 16, color, 620, "middle")
            c.bar(left, y + 9, 118, 8, GRID)
            c.bar(left, y + 9, 118 * v / n, 8, color)
    c.label(
        34,
        716,
        "Transition requires correct replies before, at and after the threshold. Fewer false calls are better.",
        15,
        MUTED,
    )
    return c.finish(
        "The historical endpoint uses more training than any quarter check. Only the comparison at 40,783 matches exposure."
    )


def observations(x, fixed):
    checks = x["intermediate" if fixed else "timed"]
    if not checks:
        return []
    base = checks[0]["groups"]
    lines = ["## Fixed quarter checks" if fixed else "## Timed health checks", ""]
    if fixed and len(checks) == 3:
        lines += [
            "![Measurements on the same fixed sample](../figures/iii-retention-checks.svg)",
            "",
        ]
    roots = 8 if fixed else 1
    groups = base["candidate"]["language"]
    lines += [
        f'Each row uses {12*roots} development roots, {groups["pooled"]["groups"]} document groups and {groups["python"]["groups"]} Python groups. Independent scenarios per family are limited to {roots}. A single root can account for several requests. Both references use this same subset of their completed reviews.',
        "",
    ]
    rows = [scores("Corrected", base["corrected"]), scores("Old elementary", base["elementary"])]
    for check in checks:
        current = check["groups"]
        if any(current[k] != base[k] for k in ("corrected", "elementary")):
            raise ValueError("unpaired interim panel")
        u = current["candidate"]
        rows.append(scores(f'{u["update"]:,}', u))
    lines += table(
        [
            "Arm or update",
            "Clean",
            "False calls",
            "Joint",
            "Record direct",
            "Record joint",
            "Time direct",
            "Edit joint",
            "Pooled BPB",
            "Python BPB",
        ],
        rows,
    )

    def execution(label, group):
        a = group["counts"]
        return (
            label,
            f'{a["called"]}/{a["required"]}',
            a["valid"],
            a["wrong_value"],
            a["accidental"],
            a["supported"],
            a["joint"],
            f'{group["verified"]["exact"]}/{group["verified"]["total"]}',
        )

    conditions = [
        execution("Corrected", base["corrected"]),
        execution("Old elementary", base["elementary"]),
    ]
    for entry in checks:
        u = entry["groups"]["candidate"]
        conditions.append(execution(f'{u["update"]:,}', u))
    lines += [
        "The first six measures concern requests requiring computation. The last column supplies a verified numerical return and scores exact output separately.",
        "",
    ]
    lines += table(
        [
            "Arm or update",
            "Called",
            "Valid",
            "Wrong value",
            "Accidental",
            "Supported",
            "Joint",
            "Verified exact",
        ],
        conditions,
    )
    misses = []
    for entry in checks:
        m = entry["verified_misses"]
        if m:
            u = entry["groups"]["candidate"]["update"]
            misses.append(
                (
                    f"{u:,}",
                    m["n"],
                    m["sign"],
                    m["length"],
                    m["magnitude"],
                    m["terminated"],
                    f'{m["places"]}/{m["digits"]}',
                )
            )
    if misses:
        lines += [
            "For checks with verified-return errors, this table scores only those errors. The last column counts correct place selections across target digits.",
            "",
        ]
        lines += table(
            [
                "Update",
                "Errors",
                "Sign correct",
                "Width correct",
                "Magnitude correct",
                "Terminated",
                "Places",
            ],
            misses,
        )
    if fixed:
        comparisons = [("Corrected", base["corrected"]), ("Old elementary", base["elementary"])]
        widths = [("Corrected", checks[0]["long_widths"]["corrected"])]
        for check in checks:
            group = check["groups"]["candidate"]
            label = f'{group["update"]:,}'
            comparisons.append((label, group))
            if check["long_widths"]["corrected"] != widths[0][1]:
                raise ValueError("different numerical reference")
            widths.append((label, check["long_widths"]["candidate"]))
        lines += [
            "The two direct requests ask for the same key. One revision changes that key and the other changes its neighbor. Each scenario also tests two calculations. The operation and address columns score the first instruction among autonomous calls. Structurally equivalent programs are a subset of joint successes, including sums with exchanged operand order. The marker column supplies dispatch. The verified column supplies the answer payload.",
            "",
        ]
        lines += table(
            ["Arm or update", "Key changed", "Neighbor changed", "Both", "Newest twice"],
            [
                (
                    name,
                    *(f'{g["records"][k]}/8' for k in ("changed", "other", "both", "newest_twice")),
                )
                for name, g in comparisons
            ],
        )
        lines += table(
            [
                "Arm or update",
                "Request",
                "Called",
                "Right opcode",
                "Ordered addresses",
                "Joint",
                "Of which structurally equivalent",
                "Marker joint",
                "Verified exact",
            ],
            [
                (
                    name,
                    k,
                    f'{r["called"]}/8',
                    *(
                        r[z]
                        for z in (
                            "opcode",
                            "ordered",
                            "joint",
                            "structurally_equivalent",
                            "marker",
                            "verified",
                        )
                    ),
                )
                for name, g in comparisons
                for k in ("sum", "difference")
                for r in (g["records"][k],)
            ],
        )
        lines += [
            "Each of eight time scenarios uses identical text before, at and after the boundary. A transition requires all three replies correct. The last column counts false calls on a separate set of eight integrated requests that lack the elapsed time needed to compute.",
            "",
        ]
        lines += table(
            [
                "Arm or update",
                "Constant",
                "Changed at boundary",
                "Transition",
                "Missing correct",
                "Integrated false calls",
            ],
            [
                (
                    name,
                    *(
                        f'{r["clock"][k]}/8'
                        for k in (
                            "constant",
                            "boundary",
                            "transition",
                            "missing",
                            "integrated_missing_calls",
                        )
                    ),
                )
                for name, r in comparisons
            ],
        )
        lines += [
            "The extra 16 independent crossed roots alternate five and six digits. The verified condition supplies the correct result. Neither panel controls the stopping point.",
            "",
        ]
        lines += table(
            [
                "Arm or update",
                "Digits",
                "Supported",
                "Joint",
                "Verified sign",
                "Verified width",
                "Verified stop",
                "Verified exact",
            ],
            [
                (
                    label,
                    k,
                    *(
                        f"{row[q]}/8"
                        for q in (
                            "supported",
                            "joint",
                            "polarity",
                            "width",
                            "terminated",
                            "verified",
                        )
                    ),
                )
                for label, by_width in widths
                for k, row in by_width.items()
            ],
        )
    return lines


def matched_objectives(old, revised):
    """Each complete block has exactly 40 event and 360 natural steps."""
    lines = [
        "### Matched blocks",
        "",
        f"The next two tables compare only the first {len(revised)*400:,} steps of each arm. Each average weights event steps equally. Both arms use the same objective definitions. Their program lengths, requests and target distributions differ.",
        "",
    ]

    def summary(name, blocks):
        clipped = [sum(r["clipped"][s] for r in blocks) for s in ("text", "event")]
        terms = [
            f'{fmean(r["event_terms"][s] for r in blocks):.5f}'
            for s in ("reply", "routing", "fields", "places")
        ]
        return (
            name,
            f"{clipped[0]:,}/{len(blocks)*360:,}",
            f"{clipped[1]:,}/{len(blocks)*40:,}",
            *terms,
        )

    arms = (("Old elementary", old), ("Retention", revised))
    lines += table(
        ["Arm", "Text clipped", "Events clipped", "Reply", "Routing", "Fields", "Places"],
        [summary(name, b) for name, b in arms],
    )
    lines += table(
        [
            "Arm",
            "Calls",
            "Assistant",
            "Fields",
            "Places",
            "Writer share",
            "Selector share",
            "Reader share",
        ],
        [
            (
                name,
                *(
                    f'{sum(r["counts"][s] for r in b):,}'
                    for s in ("calls", "assistant", "fields", "places")
                ),
                *(
                    f'{fmean(r["gradients"]["event"]["share"][s] for r in b):.3%}'
                    for s in ("writer", "selector", "reader")
                ),
            )
            for name, b in arms
        ],
    )
    lines += [
        "Shares are mean fractions of squared event gradient norm. A pathway can receive gradients from multiple objectives. These fractions cannot attribute the loss difference to individual components.",
        "",
    ]
    return lines


def band_projection():
    """First whole natural batch in the 30% band with the stage-one cadence intact."""
    material = report.verify(read_json(report.FIGURES / (report.NAME + ".json")))
    cfg = recipe.config()
    start = Cursor(**material["cursor"]).validate(cfg)
    total = material["inputs"]["targets"]
    batch = cfg.training.text_targets
    frequency = cfg.training.event_intervals[start.stage]
    if start.stage != 1 or start.in_band(cfg, total):
        raise ValueError("different starting band")
    unit = 100 * batch
    needed = (BANDS[start.stage][0] * total + unit - 1) // unit
    # A trailing event at a cycle boundary comes after the final natural update.
    event_steps = start.start_event + (needed - start.start_text - 1) // (frequency - 1)

    def at(text):
        return Cursor(start.stage, text, event_steps, start.start_text, start.start_event).validate(
            cfg
        )

    before, first = at(needed - 1), at(needed)
    if (
        before.in_band(cfg, total)
        or not first.in_band(cfg, total)
        or before.applied(cfg) != first
        or start.next(cfg) != ("text", 11283, 3)
    ):
        raise ValueError("inconsistent band projection")
    return dict(
        natural=needed - start.text_steps,
        events=event_steps - start.event_steps,
        more=(needed - start.text_steps) * batch,
        targets=needed * batch,
        steps=first.update - start.update,
        update=END + first.update - start.update,
    )


def markdown(x):
    n = x["update"] - BASE
    t = x["streams"]
    v = x["counts"]
    w = x["proof"]
    prior = aggregate("elementary-progress")["blocks"][: len(x["blocks"])]
    gaps = [abs(u["nll"] - v["nll"]) for u, v in zip(x["blocks"], prior, strict=True)]
    lines = [
        "# Matched elementary training record",
        "",
        f'**{n:,} of {END-BASE:,} applications** through update **{x["update"]:,}**. The [registered comparison](RETENTION.md) keeps the corrected parent, all natural batches and the optimizer fixed. Only the event curriculum changes. The [previous elementary run](ELEMENTARY_RESULTS.md) is the equal-exposure control.',
        "",
        f'This publication accounts for {v["natural"]:,} new natural targets and {v["rows"]:,} event presentations. Cumulative natural exposure is {106000384+v["natural"]:,} of 944,656,384. The last included checkpoint is `{x["checkpoint"]}`. Its [public record](../figures/iii-retention-progress.json) includes every preceding publication hash.',
        "",
        "## Performance and losses",
        "",
        "![Matched elementary training blocks](../figures/iii-retention-blocks.svg)",
        "",
        f"The largest absolute gap between matched natural loss averages is {max(gaps):.6f} nats per target. The two curves can overlap at this scale. Event loss is sensitive to the different requests and label counts. Only the common evaluation can measure retention.",
        "",
        f'The synchronized rate is **{x["synchronized_rate"]:,.2f} natural targets/s**, including cold kernels and the first-step comparison. Of {len(x["blocks"])} complete blocks, {sum(z["diagnostic"] for z in x["blocks"])} reached the slowdown warning threshold and {sum(z["slow"] for z in x["blocks"])} fell to 90% of control A speed or lower. The registered stop requires two such blocks in succession.',
        "",
    ]
    if x["charged"]:
        lines += [
            f'Including failed qualifications, training cost {x["charged"]:,.3f} seconds or **{x["charged_rate"]:,.2f} natural targets/s**. Preparation, the pre-training review and the separate diagnostic are additional campaign charges.',
            "",
        ]
    else:
        lines += [
            "The continuation had no closing receipt at this publication. Its final charge includes restoration, health checks and checkpoint serialization.",
            "",
        ]
    lines += table(
        [
            "Stream",
            "Updates",
            "Clipped",
            "Median norm",
            "After clipping",
            "Median multiplier",
            "Mean loss",
            "Work prep (s)",
        ],
        [
            (
                k,
                f'{r["n"]:,}',
                f'{r["clipped"]:,}',
                *(f'{r[z]["median"]:.4f}' for z in ("pre", "post", "multiplier")),
                f'{r["mean_loss"]:.4f}',
                f'{r["times"]["preparation_seconds"]:.3f}',
            )
            for k, r in t.items()
        ],
    )
    lines += [
        "Mean event objective contributions include the registered normalization and 0.25 place weight. The routing term is separated from the rest of the assistant objective.",
        "",
    ]
    parts = t["event"]["objective"]
    lines += table(
        ["Reply", "Routing", "Fields", "Places"],
        [tuple(f"{parts[k]:.5f}" for k in ("reply", "routing", "fields", "places"))],
    )
    lines += matched_objectives(prior, x["blocks"])
    lines += [
        "## Delivered supervision",
        "",
        f'Of {v["routing"]:,} routing labels, {v["calls"]:,} ({v["calls"]/v["routing"]:.2%}) require computation. The stream also supplied {v["returns"]-v["calls"]:,} results. Totals were {v["assistant"]:,} assistant labels, {v["fields"]:,} writer fields and {v["places"]:,} numerical labels.',
        "",
    ]
    labels = read_json(report.FIGURES / (report.NAME + ".json"))["exposure"]["labels"]
    families = []
    for k, d in labels.items():
        by = [v.get(f"depth/{j}/{k}", 0) for j in (1, 2, 3)]
        families.append((k, f'{d["rows"]:,}', f"{sum(by):,}", *by))
    lines += table(["Family", "Plan", "Applied", "Depth 1", "Depth 2", "Depth 3"], families)
    lines += table(
        ["Width", "One", "Two", "Three", "Four", "Five", "Six"],
        [("Results", *[f'{v.get("length/"+str(j),0):,}' for j in range(1, 7)])],
    )
    lines += [
        "## Pathway activity",
        "",
        "The table gives the number of event updates with a nonzero component norm and its average fraction of the squared global norm. Each update has equal weight. The after-clipping fraction is unchanged because clipping applies one scalar.",
        "",
    ]
    lines += table(
        ["Group", "Active", "Mean share"],
        [
            (k, f'{z["nonzero"]:,}', f'{100*z["mean_squared_share"]:.5g}%')
            for k, z in t["event"]["components"].items()
        ],
    )
    movement = x["movement"]
    if movement["observations"]:
        lines += [
            f'For {movement["observations"]} sampled event steps the worker measured the L2 norm of the actual parameter change divided by the pre-step weight norm. Each sample includes optimizer momentum. Net displacement over the window is a separate quantity.',
            "",
        ]
        lines += table(
            ["Tensor", "P10", "Median", "P90"],
            [
                (f"`{name}`", *(f"{r[q]:.5%}" for q in ("p10", "median", "p90")))
                for name, r in movement["relative"].items()
            ],
        )
    if x["timed"] or x["intermediate"]:
        lines += [
            "Clean means a correct direct answer without a call. Joint means the autonomous model called, executed a supported computation and generated the exact terminated answer. These small samples only track health.",
            "",
        ]
    lines += observations(x, True) + observations(x, False)
    forecast = band_projection()
    lines += [
        "## Exposure needed after the matched comparison",
        "",
        f'The first whole text update inside the 30% band would be update {forecast["update"]:,}, at {forecast["targets"]:,} cumulative natural targets. Under the registered cadence this requires {forecast["more"]:,} more targets beyond 40,783 across {forecast["natural"]:,} text and {forecast["events"]:,} event applications. It also requires separate scientific eligibility and authorization.',
        "",
    ]
    if x["complete"]:
        hours = forecast["more"] / x["charged_rate"] / 3600
        lines += [
            f"At the measured charged training rate the projection is {hours:.2f} active training hours, excluding separate assessments and preparation. Sustained throughput on new material remains uncertain.",
            "",
        ]
    lines += [
        "## Opening and provenance",
        "",
        f'The [first state](PERFORMANCE.md#retention-qualification-on-metal) matched the original control checkpoint at {w["update"]:,} after {w["projections"]} native gradient projections. The next eight steps also matched the control’s recorded scientific fields. The control retained no tensor image at step nine. The first different event arrived at {w["first_changed"]:,}.',
        "",
        "The [reader](../../scripts/retention/progress.py) checks the recorded work and publication chain. Reproduce this page and both plots with `uv run --frozen python -m scripts.retention.trajectory`. See [private verification](OPERATIONS.md#retention-training-evidence) for custody requirements.",
        "",
    ]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    x = progress.verify(read_json(report.FIGURES / (progress.NAME + ".json")))
    for path, value in (
        (report.FIGURES / "iii-retention-blocks.svg", blocks(x)),
        (report.FIGURES / "iii-retention-checks.svg", checks(x)),
        (report.FIGURES.parent / "iii" / "RETENTION_TRAINING.md", markdown(x)),
    ):
        if a.write:
            path.write_text(value)
        if path.read_text() != value:
            raise ValueError("inconsistent " + path.name)
        print(path.name)


if __name__ == "__main__":
    main()
