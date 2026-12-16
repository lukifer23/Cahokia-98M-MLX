"""Render the measured blocks only, using control A as the matched reference."""

import argparse
from html import escape
from math import ceil, floor
from xml.etree import ElementTree

from cahokia.iii.artifacts import read_json
from . import report, trajectory


def graph(data):
    blocks = data["blocks"]
    n = len(blocks)
    control = data["control_rate"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 846" role="img" aria-labelledby="title desc">',
        f'<title id="title">Cahokia III.1 training comparison through update {blocks[-1]["end"]:,}</title>',
        '<desc id="desc">Natural training loss changes from control A, synchronized throughput relative to its registered rate, natural clipping, and median procedural gradient norms. Each block matches 352 natural batches and 32 procedural steps, including cold starts.</desc>',
        '<rect width="1200" height="846" rx="18" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    def label(x, y, s, size=16, color="#1d3b56", weight=450, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def line(x, y, dx, dy, color, w, dashed=False):
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        out.append(
            f'<path d="M{x:.2f} {y:.2f}l{dx:.2f} {dy:.2f}" stroke="{color}" stroke-width="{w}"{dash}/>'
        )

    arms = dict(
        control=("Control A", "#617086"),
        confluence=("III.1", "#b14a19"),
        repair=("Correction", "#00695d"),
    )

    def mark(key, x, y, c):
        if key == "control":
            out.append(
                f'<rect x="{x-5:.2f}" y="{y-5:.2f}" width="10" height="10" fill="{c}"/>'
            )
        if key == "confluence":
            out.append(f'<path d="M{x:.2f} {y-6:.2f}l6 11h-12Z" fill="{c}"/>')
        if key == "repair":
            out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{c}"/>')

    label(32, 39, "CAHOKIA   /   III.1      •      MATCHED TRAINING", 15, weight=650)
    label(
        32,
        87,
        f"{384*n:,} updates across {n} matched block{'s' if n != 1 else ''}",
        33,
        weight=750,
    )
    for i, (key, (title, color)) in enumerate(arms.items()):
        x = 714 + i * 155
        mark(key, x, 76, color)
        label(x + 15, 82, title, 17, color, 650)
    label(
        32,
        129,
        f"Each block has 1,441,792 natural targets and 512 procedural examples. All three runs start from the same III checkpoint.",
        17,
    )
    plots = [
        (
            "Natural loss relative to A",
            "Nats per target  ·  lower is better",
            lambda a, c: a["natural_nll"] - c["natural_nll"],
            0.05,
            2,
            0,
        ),
        (
            "Synchronized throughput",
            f"Percent of A’s registered {control:,.0f} targets/s  ·  includes cold starts",
            lambda a, c: 100 * a["rate"] / control,
            5,
            0,
            95,
        ),
        (
            "Natural steps clipped",
            "Steps per block  ·  352 possible",
            lambda a, c: a["clipped"]["text"],
            40,
            0,
            None,
        ),
        (
            "Event gradients",
            "Median global norm before clipping  ·  unit clip",
            lambda a, c: a["gradient"]["event"]["median"],
            1,
            0,
            1,
        ),
    ]
    for index, (title, subtitle, measure, step, places, ref) in enumerate(plots):
        x = 32 + 584 * (index % 2)
        y = 183 + 291 * (index // 2)
        label(x, y, title, 22, weight=670)
        label(x, y + 27, subtitle, 15)
        values = {
            k: [measure(b["arms"][k], b["arms"]["control"]) for b in blocks]
            for k in arms
        }
        observed = sum(values.values(), []) + ([] if ref is None else [ref])
        low = floor(min(observed) / step)
        high = ceil(max(observed) / step)
        while high - low < 3:
            if index == 0:
                low -= 1
            else:
                high += 1

        def ordinate(v):
            return y + 51 + (high - v / step) / (high - low) * 163

        def column(j):
            return x + 62 + 484 * (j + 0.5) / n

        for t in range(low, high + 1):
            v = t * step
            py = ordinate(v)
            label(x + 51, py + 5, f"{v:.{places}f}", 14, anchor="end")
            line(
                x + 62, py, 484, 0, "#879baf" if ref == v else "#d4dee6", 1.4, ref == v
            )
        for j, b in enumerate(blocks):
            label(column(j), y + 240, f'{b["end"]:,}', 13, anchor="middle")
        for key, series in values.items():
            color = arms[key][1]
            for j, v in enumerate(series):
                px, py = column(j), ordinate(v)
                if j:
                    line(
                        column(j - 1),
                        ordinate(series[j - 1]),
                        px - column(j - 1),
                        py - ordinate(series[j - 1]),
                        color,
                        2.7,
                    )
                mark(key, px, py, color)
    line(32, 743, 1136, 0, "#c7d5e1", 1.5)
    label(
        32,
        781,
        "Horizontal axes give the last applied update in each block. A dashed guide at 95% marks the throughput review threshold.",
        16,
    )
    label(
        32,
        812,
        "The loss comparison uses identical natural batches. Event targets differ between recipes. Development scores are reported separately.",
        16,
    )
    svg = "\n".join([*out, "</g>", "</svg>", ""])
    ElementTree.fromstring(svg)
    return svg


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = read_json(report.FIGURES / "iii-confluence-repair-blocks.json")
    material = read_json(report.FIGURES / "iii-confluence-repair-material.json")
    trajectory.verify(data, material)
    svg = graph(data)
    path = report.FIGURES / "iii-confluence-repair-blocks.svg"
    if args.write:
        path.write_text(svg)
    if path.read_text() != svg:
        raise ValueError("different training figure")
    print(path.name)


if __name__ == "__main__":
    main()
