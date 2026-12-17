"""Build the elementary extension training page and trajectory from public records only."""

import argparse
from math import floor, ceil
from statistics import median

from scripts import iii_extension_report as report
from scripts.retention.figures import Chart, INK, GRID, CALLED, CONTROL, MUTED, RUST, SUPPLIED
from scripts.retention.trajectory import table

FIGURES = report.FIGURES
PAGE = FIGURES.parent / "iii" / "EXTENSION_TRAINING.md"
PLOT = FIGURES / (report.NAME + ".svg")


def chart(x):
    groups = x["blocks"]
    samples = x["health"]
    c = Chart(
        "ELEMENTARY EXTENSION     /     STAGE ONE",
        f'Training through update {x["update"]:,}',
        "The horizontal axes show optimizer updates. Health checks reuse 14 document groups, including just two Python groups.",
        795,
    )

    def panel(col, row, title, description, data, unit, fmt, reference=None):
        left = 34 + 552 * col
        top = 167 + 301 * row
        c.label(left, top, title, 21, INK, 680)
        c.label(left, top + 26, description, 15, MUTED)
        values = [v for series, _ in data for u, v in series]
        if reference:
            values.append(reference)
        lo = max(0, unit * floor(min(values) / unit))
        hi = unit * ceil(max(values) / unit)
        if hi - lo < 2 * unit:
            lo = max(0, lo - unit)
            hi += unit

        def tx(u):
            return left + 68 + 424 * (u - report.START) / (x["update"] - report.START)

        def ty(v):
            return top + 54 + 161 * (hi - v) / (hi - lo)

        for tick in (lo, (hi + lo) / 2, hi):
            c.bar(left + 68, ty(tick), 424, 1, GRID, 0)
            c.label(left + 58, ty(tick) + 5, format(tick, fmt), 14, MUTED, 450, "end")
        for j in range(5):
            u = report.START + round(j * (x["update"] - report.START) / 4)
            c.label(tx(u), top + 242, f"{u:,}", 14, MUTED, 450, "middle")
        if reference:
            c.out.append(
                f'<path d="M{left+68} {ty(reference):.2f}h424" stroke="{RUST}" stroke-width="1.6" stroke-dasharray="6 5"/>'
            )
        for series, tint in data:
            points = " ".join(f"{tx(u):.1f},{ty(v):.1f}" for u, v in series)
            if len(series) >= 2:
                c.out.append(
                    f'<polyline points="{points}" stroke="{tint}" stroke-width="2.3" stroke-linejoin="round" fill="none"/>'
                )
            for u, v in series:
                c.out.append(f'<circle cx="{tx(u):.1f}" cy="{ty(v):.1f}" r="3" fill="{tint}"/>')

    panel(
        0,
        0,
        "Natural training loss",
        "Mean nats per target in each completed block",
        [([(g["end"], g["text"]["loss"]) for g in groups], CONTROL)],
        0.05,
        ".3f",
    )
    panel(
        1,
        0,
        "Procedural training loss",
        "Mean weighted objective per procedural batch",
        [([(g["end"], g["event"]["loss"]) for g in groups], SUPPLIED)],
        0.05,
        ".3f",
    )
    panel(
        0,
        1,
        "Synchronized targets per second",
        "The dashed line marks the 95% diagnostic threshold",
        [([(g["end"], g["rate"]) for g in groups], CALLED)],
        50,
        ",.0f",
        x["control_rate"] * 0.95,
    )
    panel(
        1,
        1,
        "Validation bits per byte",
        "Repeated health subset · lower is better",
        [
            ([(g["update"], g[k]) for g in samples], t)
            for k, t in (("pooled", CONTROL), ("python", RUST))
        ],
        0.05,
        ".3f",
    )
    c.legend(910, 494, "Pooled", CONTROL)
    c.legend(1015, 494, "Python", RUST)
    return c.finish(
        "Blocks cover 400 updates. The first rate includes 136 inherited updates. Losses only include new work. See the table for all updates."
    )


def concentration(x):
    out = [
        "## Clipping and objective concentration",
        "",
        "Rank batches within each stream by gradient norm before clipping. The upper group contains the largest one eighth, rounded down. Shares below sum the squared norms in that group and divide by the stream total at each point. They measure gradients before any parameter-specific optimizer transform.",
        "",
    ]
    summary = []
    for name, groups in x["rank"].items():
        high = groups["upper"]

        def share(when):
            return sum(high[when].values()) / sum(sum(q[when].values()) for q in groups.values())

        summary.append(
            (
                name,
                f'{high["n"]:,}',
                f'{high["low"]:.3f}',
                f'{high["high"]:.3f}',
                f'{share("pre"):.2%}',
                f'{share("post"):.2%}',
            )
        )
    out += table(
        ["Stream", "Upper group", "Minimum norm", "Maximum norm", "Before clip", "After clip"],
        summary,
    )
    out += [
        "Mean contributions to the logged procedural loss follow the production normalization. Routing is separated from the other assistant labels. An association between loss and norm cannot assign individual gradient contributions to the objectives.",
        "",
    ]
    out += table(
        ["Event group", "Batches", "Reply", "Routing", "Writer fields", "Reader places", "Total"],
        [
            (
                label,
                f'{q["n"]:,}',
                *[f'{q["objective"][k]:.6f}' for k in ("reply", "routing", "fields", "places")],
                f'{q["loss"]:.6f}',
            )
            for key, label in (("upper", "Largest norms"), ("rest", "Remaining events"))
            for q in [x["rank"]["event"][key]]
        ],
    )
    return out


def routing_table(checks):
    """Compare the fixed health controls or corresponding full panels."""

    def values(v):
        return f'{v["calls"]}/{v["n"]} · {v["probability"]:.4f} · {v["margin"]:+.3f}'

    return table(
        ["Observation", "Binding", "Other direct", "Required"],
        [
            (name, *(values(d[k]) for k in ("binding", "other_direct", "required")))
            for name, d in checks
        ],
    )


def markdown(x):
    _, s = report.reference()
    v = x["counts"]
    n = x["update"] - report.START
    t = x["streams"]
    a = t["text"]
    b = t["event"]
    rows = x["attempts"]
    checks = x["health"]
    blocks = x["blocks"]
    duration = sum(u["times"]["active_seconds"] for u in t.values())
    new = x["targets"]
    pct = new / s["targets"]
    rates = [z["rate"] for z in blocks]
    cumulative = x["charged"]
    heading = f'**{x["update"]:,} durable** · {n:,} of {s["steps"]:,} new applications · {new:,} natural targets ({pct:.4%} of plan).'
    out = [
        "# Extended elementary training",
        "",
        heading,
        "",
        f'The [revised checkpoint](RETENTION_RESULTS.md) at 40,783 resumed with its optimizer, event offset and validation clock intact. The [schedule](MASTER_PLAN.md#elementary-work-after-40783) ends at 76,369. This record covers {a["n"]:,} new text batches and {b["n"]:,} procedural batches. The {len(x["publications"])} verified publications begin with the first covering save.',
        "",
        f'Latest included checkpoint `{x["checkpoint"]}`. The [machine-readable record](../figures/{report.NAME}.json) links each save to the preceding checkpoint and the last included journal entry. The worker verifies tensors before publishing. The reporting process reads only metadata, journals and evaluation records.',
        "",
        "## Training time",
        "",
        f'The synchronized rate was **{x["synchronized_rate"]:,.2f} natural targets/s** over {x["synchronized_seconds"]:,.2f} seconds, including cold calls. Application time including batch preparation and sampled movement was {duration:,.2f} seconds.',
        "",
    ]
    if cumulative is not None:
        saves = sum(t for a in rows for _, t in a["closure"].get("saves", []))
        out.extend(
            [
                f'Training cost **{cumulative:,.3f} charged seconds** at {x["charged_rate"]:,.2f} targets/s. Save calls accounted for {saves:,.2f} seconds. The other {cumulative-duration-saves:,.2f} seconds outside applications and saves include admission work inside the charged session, restoration, validation, monitoring and closure. The worker does not isolate all of those costs.',
                "",
            ]
        )
    else:
        out.extend(
            [
                "This snapshot ends during an open ticket. A cumulative charged rate requires closure of every included ticket.",
                "",
            ]
        )
    out += table(
        [
            "Ledger",
            "From",
            "Through in report",
            "Ticket end",
            "Fresh proof",
            "Charged s",
            "Peak GiB",
        ],
        [
            (
                r["ledger"],
                f'{r["start"]:,}',
                f'{(rows[i+1]["start"] if i+1<len(rows) else x["update"]):,}',
                f'{r["end"]:,}',
                "yes" if "restored" in r else "absent",
                f'{r["closure"]["charged"]:,.3f}' if "closure" in r else "open at cutoff",
                (
                    f'{r["closure"]["peak"]/2**30:.3f}'
                    if "peak" in r.get("closure", {})
                    else "unreported"
                ),
            )
            for i, r in enumerate(rows)
        ],
    )
    out.extend(
        [
            f'Across {len(blocks)} complete 400-update blocks, the minimum, median and maximum synchronized rates were {min(rates):,.1f}, {median(rates):,.1f} and {max(rates):,.1f} targets/s. {sum(g["diagnostic"] for g in blocks)} reached the diagnostic threshold of 95% of {x["control_rate"]:,.2f} targets/s. {sum(g["slow"] for g in blocks)} reached 90% or below. Two consecutive such blocks trigger the registered stop.',
            "",
            f"![Loss, synchronized throughput and fixed validation subset](../figures/{PLOT.name})",
            "",
            f'The first guard interval spans updates {blocks[0]["start"]:,}–{blocks[0]["end"]:,}. Its timing includes 136 prior applications. Its loss and gradient summaries cover the 264 new applications. Overall totals also include the {x["update"]-blocks[-1]["end"]} applications after the last complete block.',
            "",
            "## Exposure and optimization",
            "",
            f'The journal matches the prepared work IDs and labels for {v["natural"]:,} new natural targets and {v["rows"]:,} procedural presentations. The {v["routing"]:,} routing decisions include {v["calls"]:,} required calls ({v["calls"]/v["routing"]:.2%}). Training delivered {v["assistant"]:,} assistant labels, {v["fields"]:,} writer fields and {v["places"]:,} place labels.',
            "",
        ]
    )
    out += table(
        ["Family", "Depth 1", "Depth 2", "Depth 3", "Delivered", "Full plan"],
        [
            (f, *[f"{q:,}" for q in ns], f"{sum(ns):,}", f'{s["labels"][f]["rows"]:,}')
            for f in s["labels"]
            for ns in [[v.get(f"depth/{j}/{f}", 0) for j in (1, 2, 3)]]
        ],
    )
    out += table(
        ["Numerical supervision", "1 digit", "2", "3", "4", "5", "6", "All"],
        [
            (name, *[f'{g.get(f"length/{j}",0):,}' for j in range(1, 7)], f'{g["returns"]:,}')
            for name, g in (("Delivered", v), ("Full plan", s["counts"]))
        ],
    )
    out += table(
        [
            "Stream",
            "Batches",
            "Mean loss",
            "Median norm",
            "After clip",
            "Clipped",
            "Median multiplier",
        ],
        [
            (
                k,
                f'{r["n"]:,}',
                f'{r["mean_loss"]:.5f}',
                f'{r["pre"]["median"]:.4f}',
                f'{r["post"]["median"]:.4f}',
                f'{r["clipped"]:,} ({r["clipped"]/r["n"]:.2%})',
                f'{r["multiplier"]["median"]:.4f}',
            )
            for k, r in t.items()
        ],
    )
    out += table(
        ["Stream / depth", "Updates", "Warm median ms", "Mean loss", "Median norm", "Clipped"],
        [
            (
                k,
                f'{r["n"]:,}',
                f'{r["ms"]:.1f}',
                f'{r["loss"]:.5f}',
                f'{r["median_norm"]:.4f}',
                f'{r["clipped"]/r["n"]:.2%}',
            )
            for k, r in x["depths"].items()
        ],
    )
    out.extend(
        [
            "The depth schedule is counterbalanced over different batches. These timings describe computational cost. Training loss at different depths does not isolate the effect of an extra recurrent pass.",
            "",
        ]
    )
    out += concentration(x)
    out += table(
        [
            "Gradient group",
            "Active text batches",
            "Mean squared share",
            "Active event batches",
            "Mean squared share",
        ],
        [
            (
                k,
                *[
                    entry
                    for item in (a, b)
                    for d in [item["components"][k]]
                    for entry in (f'{d["nonzero"]:,}', f'{100*d["mean_squared_share"]:.5g}%')
                ],
            )
            for k in b["components"]
        ],
    )
    out.extend(
        [
            f'The journal samples parameter movement every 32nd event on the inherited event clock. Each ratio below divides the change in a named tensor by its norm immediately before the update. The sample covers {x["movement"]["samples"]} events. It does not estimate cumulative drift.',
            "",
        ]
    )
    out += table(
        ["Tensor", "Nonzero samples", "Median relative change", "Maximum"],
        [
            (f"`{k}`", r["nonzero"], f'{r["median"]:.5%}', f'{r["maximum"]:.5%}')
            for k, r in x["movement"]["relative"].items()
        ],
    )
    out.extend(
        [
            "## Repeated health observations",
            "",
            "Each row reuses one scenario per family, 14 document groups and two Python groups. A transition requires all three answers before, at and after the threshold. Missing time uses the direct time question. The integrated task also has a missing-clock control. The affected controls column identifies every direct question that triggered an unnecessary call. These observations cannot substitute for independent endpoint comparisons.",
            "",
        ]
    )
    out += table(
        [
            "Update",
            "Clean /18",
            "False /18",
            "Affected controls",
            "Calls /23",
            "Supported /23",
            "Joint /23",
            "Verified /24",
            "Transition /1",
            "Missing /1",
            "Pooled BPB",
            "Python BPB",
        ],
        [
            (
                f'{c["update"]:,}',
                c["clean"],
                c["false"],
                ", ".join(c["false_cases"]) or "—",
                c["calls"],
                c["supported"],
                c["joint"],
                c["exact"],
                c["clock"]["transition"],
                c["clock"]["missing"],
                f'{c["pooled"]:.5f}',
                f'{c["python"]:.5f}',
            )
            for c in checks
        ],
    )
    out += [
        "### First-token routing",
        "",
        "Each cell shows calls, mean call probability and mean logit margin over the strongest alternative. The model chose freely over its vocabulary. These are descriptive post hoc comparisons. Binding is separated here because all four questions on one shared scenario triggered calls at 69,782. The printed probabilities are rounded.",
        "",
        *routing_table([(f'{c["update"]:,}', c["routing"]) for c in checks]),
        "## Reproduction",
        "",
        "Run `uv run --frozen python -m scripts.iii_extension_training` to verify the public aggregate and reproduce this page and plot. See [custody and replay](OPERATIONS.md#extension-training-evidence) for the private receipt procedure.",
        "",
    ]
    return "\n".join(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    x = report.verify(report.dev.publication(report.NAME))
    for path, content in ((PAGE, markdown(x)), (PLOT, chart(x))):
        if opts.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f"stale {path.name}")
    print(x["update"], x["identity"])


if __name__ == "__main__":
    main()
