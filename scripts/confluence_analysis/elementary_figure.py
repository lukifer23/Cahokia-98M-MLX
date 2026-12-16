"""Regenerate elementary training and health figures from checked public counts."""

import argparse
from html import escape
from math import ceil, floor
from xml.etree import ElementTree

from . import elementary_progress as progress, figures, report
from .repair_result import aggregate


def health(x, anchor):
    series = [anchor["health"]] + [z["sample"] for z in x["checks"]]
    if len(series) < 2:
        raise ValueError("missing longitudinal observations")
    return figures.chart(
        "Elementary health on the same 41 requests",
        "The first row uses the corresponding subset of the qualified foundation. Each later row is a scheduled observation.",
        [(f'{s["update"]:,}', s["counts"], s["verified"]) for s in series],
        "Each family has one scenario. Several requests share the same facts. Only a full development review checks eligibility.",
        colors=[figures.COLORS[3]] + [figures.COLORS[1]] * (len(series) - 1),
        category="ELEMENTARY   /   HEALTH",
    )


def graph(x):
    blocks = x["blocks"]
    n = len(blocks)
    if not n:
        raise ValueError("no complete interval")
    control = blocks[0]["control"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1190 815" role="img" aria-labelledby="title desc">',
        f'<title id="title">Cahokia III.1 elementary training through update {blocks[-1]["end"]:,}</title>',
        '<desc id="desc">Natural negative log likelihood, procedural objective, synchronized throughput and gradient clipping by disjoint 400-update block. The final partial block is excluded.</desc>',
        '<rect width="1190" height="815" rx="16" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]
    ink = "#132944"
    grey = "#415e77"
    grid = "#d7e2ed"
    teal = "#00796c"
    purple = "#6847b2"
    rust = "#af491d"

    def label(x, y, s, size=16, c=ink, weight=450, anchor="start"):
        out.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    def line(x, y, x1, y1, c, w=1, dashed=False):
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        out.append(
            f'<path d="M{x:.2f} {y:.2f}L{x1:.2f} {y1:.2f}" stroke="{c}" stroke-width="{w}"{dash}/>'
        )

    label(32, 37, "CAHOKIA   /   III.1     •     ELEMENTARY TRAINING", 15, grey, 675)
    label(32, 84, f"{400*n:,} updates across {n} complete blocks", 32, ink, 725)
    label(1154, 81, f'Through update {blocks[-1]["end"]:,}', 19, teal, 675, "end")
    label(
        32,
        122,
        "Each block contains 1,474,560 natural targets and 640 procedural presentations. Horizontal axes give the block number.",
        17,
        grey,
    )

    def panel(col, row, title, subtitle, values, unit, fmt, reference=(), fixed=None):
        x0, y0 = 32 + 580 * col, 175 + 287 * row
        width = 455
        height = 149
        left, top = x0 + 70, y0 + 70
        label(x0, y0, title, 21, ink, 685)
        label(x0, y0 + 28, subtitle, 15, grey)
        all_values = [v for seq, _ in values for v in seq] + [v for v, _ in reference]
        if fixed:
            lo, hi = fixed
        else:
            lo = floor(min(all_values) / unit) * unit
            hi = ceil(max(all_values) / unit) * unit
            if hi - lo < unit * 2:
                lo = max(0, lo - unit)
                hi += unit

        def tx(i):
            return left + width * (i / (n - 1) if n > 1 else 0.5)

        def ty(v):
            return top + height * (hi - v) / (hi - lo)

        for v in (lo, (lo + hi) / 2, hi):
            y = ty(v)
            label(left - 14, y + 5, format(v, fmt), 14, grey, 450, "end")
            line(left, y, left + width, y, grid)
        for v, c in reference:
            line(left, ty(v), left + width, ty(v), c, 1.6, True)
        for i in sorted({round(m * (n - 1) / 4) for m in range(5)}):
            label(tx(i), top + height + 26, i + 1, 14, grey, 500, "middle")
        for seq, c in values:
            points = [(tx(i), ty(v)) for i, v in enumerate(seq)]
            path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            out.append(
                f'<polyline points="{path}" stroke="{c}" stroke-width="2.4" fill="none" stroke-linejoin="round"/>'
            )
            for x, y in points:
                out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.6" fill="{c}"/>')

    panel(
        0,
        0,
        "Natural text loss",
        "Negative log likelihood in nats per target",
        [([b["nll"] for b in blocks], teal)],
        0.02,
        ".3f",
    )
    panel(
        1,
        0,
        "Procedural loss",
        "Mean combined objective per event update",
        [([b["event_loss"] for b in blocks], purple)],
        0.01,
        ".3f",
    )
    panel(
        0,
        1,
        "Synchronized natural targets per second",
        f"Dashes at 95% and 90% of control A ({control:,.0f} targets/s)",
        [([b["rate"] for b in blocks], teal)],
        50,
        ",.0f",
        [(control * 0.95, grey), (control * 0.90, rust)],
    )
    panel(
        1,
        1,
        "Updates clipped at unit norm",
        "Share of updates within each stream (%)",
        [
            ([100 * b["clipped"][s] / b["streams"][s] for b in blocks], c)
            for s, c in (("text", teal), ("event", purple))
        ],
        10,
        ".0f",
        fixed=(0, 100),
    )
    label(946, 490, "● Text", 15, teal, 650)
    label(1035, 490, "● Event", 15, purple, 650)
    line(32, 738, 1158, 738, grid, 1.5)
    label(
        32,
        768,
        "Timing includes compilation. The reference used a different event fraction. Two successive blocks at or below 90% stop training.",
        15,
        grey,
    )
    label(
        32,
        794,
        f'The publication at {x["update"]:,} covers {x["tail"]:,} additional updates beyond the plotted intervals. Losses use different objectives.',
        15,
        grey,
    )
    result = "\n".join(out + ["</g>", "</svg>", ""])
    ElementTree.fromstring(result)
    return result


def changes(matrix, key):
    incoming = outgoing = 0
    for pair, n in matrix.items():
        a, b = pair.split("/")
        if a != b:
            incoming += n * (b == key)
            outgoing += n * (a == key)
    return f"{incoming} / {outgoing}"


def markdown(x, anchor):
    from .tables import headers, row, cell

    n = x["update"] - progress.ORIGIN
    c = x["counts"]
    last = x["publications"][-1]
    prior = anchor["acceptance"]["source"]
    blocks = x["blocks"]
    rate = sum(v["counts"]["natural"] for v in blocks) / sum(
        v["synchronized_seconds"] for v in blocks
    )
    lines = [
        "# III.1 elementary training record",
        "",
        f'Through update **{x["update"]:,}** the corrected model completed {n:,} elementary updates, adding {c["natural"]:,} natural targets and {c["rows"]:,} procedural presentations. The absolute cursor reached {x["cursor"]["text_steps"]*4096:,} natural targets. [Transition](CONFLUENCE.md#elementary-transition) · [Measurements](../figures/iii-confluence-elementary-progress.json) · [Verified handoff](PROGRESS.md)',
        "",
        f'The chain starts at `{prior["checkpoint"]}` and reaches `{last["state"]}` on row {last["ledger"]}. Counts cover all published applications, including the trailing {x["tail"]} outside the full blocks. See [operations](OPERATIONS.md#elementary-admission-and-recovery) for live ownership and the latest durable head.',
        "",
        "## Fixed health requests",
        "",
        "The first row restricts the corrected foundation review to the same requests and documents as each later health observation. There are 23 required and 18 direct requests from 12 scenarios. The 24 supplied returns bypass program construction. Language uses 14 document groups, including two Python groups. Repeated checks share inputs. Their variation does not measure independent generalization.",
        "",
        "![Autonomous calls, supported results and direct responses](../figures/iii-confluence-elementary-health.svg)",
        "",
        *headers(
            "Update",
            [
                "Called / valid",
                "Supported / joint",
                "Wrong / accidental",
                "Clean / false",
                "Verified exact",
                "Pooled BPB",
                "Python BPB",
            ],
        ),
    ]
    for item in [anchor["health"]] + [z["sample"] for z in x["checks"]]:
        a = item["counts"]
        lines.append(
            row(
                f'{item["update"]:,}',
                cell(a, "called", "valid"),
                cell(a, "supported", "joint"),
                cell(a, "wrong_value", "accidental"),
                cell(a, "clean", "false"),
                item["verified"]["exact"],
                *[f'{item["language"][k]["bpb"]:.5f}' for k in ("pooled", "python")],
            )
        )
    families = sorted(k for k, v in x["checks"][0]["families"].items() if v["direct"])
    lines += [
        "",
        "### False calls by family",
        "",
        "Each column gives the number of false calls among the indicated direct requests. The corrected foundation made no false calls on these requests.",
        "",
        *headers(
            "Update",
            [
                f'{k.title()} · {x["checks"][0]["families"][k]["direct"]}'
                for k in families
            ],
        ),
    ]
    for obs in x["checks"]:
        lines.append(
            row(
                f'{obs["sample"]["update"]:,}',
                *[obs["families"][k]["false"] for k in families],
            )
        )
    if len(x["checks"]) > 1:
        lines += [
            "",
            "### Changes on identical requests",
            "",
            "Each row compares two consecutive scheduled checks. The first three counts track the earlier false calls. A direct miss is an incorrect reply without a call. Gains and losses count requests. Several requests can share a scenario.",
            "",
            *headers(
                "From → to",
                [
                    "False → clean",
                    "False → direct miss",
                    "False again",
                    "New false calls",
                    "Clean gained / lost",
                    "Joint gained / lost",
                ],
            ),
        ]
        for a, b in zip(x["checks"][:-1], x["checks"][1:], strict=True):
            matrix = b["from_previous"]
            retained = matrix.get("false/false", 0)
            lines.append(
                row(
                    f'{a["sample"]["update"]:,} → {b["sample"]["update"]:,}',
                    matrix.get("false/clean", 0),
                    matrix.get("false/miss", 0),
                    retained,
                    b["sample"]["counts"]["false"] - retained,
                    changes(matrix, "clean"),
                    changes(matrix, "joint"),
                )
            )
    lines += [
        "",
        "## Disjoint training blocks",
        "",
        f"Each block contains 360 text updates and 40 event updates. Across all {len(blocks)} complete blocks the synchronized rate was **{rate:,.1f} natural targets/s**. This includes cold starts. Training rate relative to the original control is a hardware check. The stage changed the task mix. The [control trajectory](PERFORMANCE.md#aligned-training-blocks) ended at 28,247.",
        "",
        "![Natural and procedural training losses, throughput and clipping](../figures/iii-confluence-elementary-blocks.svg)",
        "",
        "Text loss is mean negative log likelihood in nats per target. Event loss is the mean of the native combined objective. Preparation and optimization times are milliseconds per application. The diagnostic threshold is 95% of control and the two-block stop threshold is 90%.",
        "",
        *headers(
            "Block",
            [
                "Through",
                "Targets/s",
                "Of control",
                "Text loss",
                "Event loss",
                "Prep ms",
                "Optimizer ms",
                "Threshold",
            ],
        ),
    ]
    for i, b in enumerate(blocks, 1):
        lines.append(
            row(
                i,
                f'{b["end"]:,}',
                f'{b["rate"]:,.1f}',
                f'{b["relative"]:.2%}',
                f'{b["nll"]:.4f}',
                f'{b["event_loss"]:.4f}',
                f'{b["preparation_seconds"]*1000/400:.2f}',
                f'{b["optimizer_seconds"]*1000/400:.1f}',
                "≤90%" if b["slow"] else "≤95%" if b["diagnostic"] else "—",
            )
        )
    lines += [
        "",
        "## Gradient activity",
        "",
        "Clipping applies to the full gradient at unit norm. Each pair of columns gives the count clipped and the median norm before clipping. The last columns count event updates with at least one supervised call, then updates with a nonzero writer, selector or blend gradient. A supplied echo alone has no writer loss.",
        "",
        *headers(
            "Block",
            [
                "Text clipped / 360",
                "Text norm",
                "Event clipped / 40",
                "Event norm",
                "Call batches",
                "Writer",
                "Selector",
                "Blend",
            ],
        ),
    ]
    for i, b in enumerate(blocks, 1):
        lines.append(
            row(
                i,
                *[
                    v
                    for s in ("text", "event")
                    for v in (b["clipped"][s], f'{b["gradients"][s]["pre"]:.3f}')
                ],
                b["writer_batches"],
                *[b["event_nonzero"][k] for k in ("writer", "selector", "blend")],
            )
        )
    lines += [
        "",
        "## Reproduction",
        "",
        "The [metadata reader](../../scripts/confluence_analysis/elementary_progress.py) verifies journal links, fresh restore receipts, publication ancestry, material digests, per-stream label counts and scheduled health inputs. Full tensor and material checks run separately under exclusive ownership.",
        "",
        "Run `uv run --frozen python -m scripts.confluence_analysis.elementary_progress` and `uv run --frozen python -m scripts.confluence_analysis.elementary_figure` to verify the published aggregate, figures and tables. The latter accepts `--write` to regenerate the presentation from the public counts.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    x = aggregate("elementary-progress")
    anchor = aggregate("promotion")
    progress.verify(x, anchor)
    for target, rendered in (
        (report.FIGURES / "iii-confluence-elementary-health.svg", health(x, anchor)),
        (report.FIGURES / "iii-confluence-elementary-blocks.svg", graph(x)),
        (report.FIGURES.parent / "iii" / "ELEMENTARY_RESULTS.md", markdown(x, anchor)),
    ):
        if args.write:
            target.write_text(rendered)
        if target.read_text() != rendered:
            raise ValueError("changed elementary publication")
        print(target.name)


if __name__ == "__main__":
    main()
