"""Paired gains, denominators and uncertainty from checked public comparison counts."""

import argparse
from html import escape
from math import ceil
from xml.etree import ElementTree

from cahokia.iii.artifacts import read_json
from . import figures, report


def native(results):
    labels = {
        "parent": "III  25,175",
        "control": "A  28,247",
        "confluence": "III.1  28,247",
    }
    arms = results["standard"]
    return figures.chart(
        "From autonomous calls to exact answers",
        "Standard development at depth two. Each column uses identical requests across all three checkpoints.",
        [
            (label, arms[k]["counts"]["total"], arms[k]["conditions"]["verified"])
            for k, label in labels.items()
        ],
        "Control A and III.1 share all 2,816 natural updates. The false-call column counts errors on direct requests.",
    )


def paired(results):
    arms = results["paired"]
    metrics = {
        "required/called": "Required calls",
        "required/robust": "Supported execution",
        "required/supported_exact": "Supported exact answers",
        "direct/clean": "Clean direct answers",
        "direct/called": "False calls",
        "marker/supported_exact": "Supplied marker, exact¹",
        "verified/exact": "Verified return, exact",
    }
    endpoints = ("parent", "control")
    vals = [
        v
        for ref in endpoints
        for m in metrics
        for v in arms[ref]["rates"][m]["interval"]
    ]
    bound = max(5, 5 * ceil(max(abs(x) for x in vals) * 20))
    width = 1140
    height = 772
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">III.1 rate differences against the original foundation and control A</title>',
        '<desc id="desc">Dots show III.1 minus each reference in percentage points. Lines mark paired 95 percent intervals, resampling whole scenarios within family.</desc>',
        f'<rect width="{width}" height="{height}" fill="#f6f8fa" rx="14"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    def label(x, y, text, size=16, color="#173150", bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{650 if bold else 450}" fill="{color}">{escape(text)}</text>'
        )

    def segment(x, y, a, b, color="#ccd8e2", size=1):
        svg.append(
            f'<path d="M{x} {y}L{a} {b}" stroke="{color}" stroke-width="{size}" stroke-linecap="round"/>'
        )

    def pos(p):
        return 555 + 260 * p * 100 / bound

    def points(v):
        return f"{100*v:+.1f}" if abs(v) >= 0.0005 else "0.0"

    colors = figures.COLORS[:2]
    label(
        32,
        36,
        "CAHOKIA    /    III.1      •      PAIRED DEVELOPMENT",
        15,
        "#45617b",
        True,
    )
    label(32, 80, "How did III.1 change on the same scenarios?", 32, bold=True)
    label(
        32,
        115,
        "Each point shows III.1 minus the reference in percentage points. Horizontal lines show 95% paired intervals.",
        17,
    )
    for i, text in enumerate(("Against III at 25,175", "Against control A at 28,247")):
        x = 32 + 240 * i
        label(x, 152, text, 17, colors[i], True)
    label(32, 196, "Measure", 17, bold=True)
    label(881, 196, "Change", 16, bold=True)
    label(960, 196, "95% interval", 16, bold=True)
    for j in (-1, -0.5, 0, 0.5, 1):
        x = pos(j * bound / 100)
        label(x, 196, f"{bound*j:+g}" if j else "0", 15, "#45617b", True, "middle")
        segment(x, 206, x, 665, "#8f9fb0" if not j else "#d8e2ed", 2 if not j else 1)
    for i, (k, name) in enumerate(metrics.items()):
        y = 239 + 65 * i
        label(32, y + 6, name, 17, bold=True)
        for j, ref in enumerate(endpoints):
            v = arms[ref]["rates"][k]
            a, b = v["interval"]
            u = y + 11 * (2 * j - 1)
            color = colors[j]
            segment(pos(a), u, pos(b), u, color, 3)
            svg.append(
                f'<circle cx="{pos(v["delta"]):.2f}" cy="{u}" r="5" fill="{color}"/>'
            )
            label(933, u + 5, points(v["delta"]), 16, color, True, "end")
            label(960, u + 5, f"{points(a)} to {points(b)}", 16, color)
    segment(32, 675, 1108, 675)
    label(
        32,
        704,
        "2,000 draws resample independent scenarios within each family. Repeated presentations stay together.",
        16,
    )
    label(
        32,
        731,
        "Higher false-call rates are worse. A higher call rate does not guarantee a correct execution.",
        16,
    )
    label(
        32,
        756,
        "¹ Requires supported execution and an exact terminated answer after supplying the call marker.",
        15,
        "#45617b",
    )
    out = "\n".join([*svg, "</g>", "</svg>", ""])
    ElementTree.fromstring(out)
    return out


def graphs(results):
    report.verify(results)
    return {"standard": native(results), "paired": paired(results)}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--render", action="store_true")
    args = cli.parse_args()
    obj = read_json(report.FIGURES / "iii-confluence-matched.json")
    for k, svg in graphs(obj).items():
        path = report.FIGURES / ("iii-confluence-" + k + ".svg")
        if args.render:
            path.write_text(svg)
        elif path.read_text() != svg:
            raise ValueError("mismatched graph " + k)
        print(path.name)


if __name__ == "__main__":
    main()
