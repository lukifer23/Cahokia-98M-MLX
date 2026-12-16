"""Render the exact accepted arithmetic and supervision cells of both sealed arms."""

from html import escape
from xml.etree import ElementTree
from cahokia.iii.artifacts import read_json
from . import report, repair_material


def chart(before, after):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 708" role="img" aria-labelledby="title desc">',
        '<title id="title">Signed arithmetic and routing targets in the two Confluence curricula</title>',
        '<desc id="desc">The original visible generator taught addition only with positive or zero results and subtraction only with negative or zero results. The corrected material uses identical sign counts for both. The lower panel shows routing supervision across the full 4096 presentations.</desc>',
        '<rect width="1140" height="708" rx="16" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    def text(x, y, s, size=16, color="#1d3b56", weight=450, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def box(x, y, w, h, c, r=3):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    def legend(x, y, items):
        for name, color in items:
            box(x, y - 13, 15, 15, color)
            text(x + 22, y, name, 15)
            x += 136

    def bar(y, name, values, n, colors):
        if sum(values) != n:
            raise ValueError("changed geometry")
        text(34, y + 26, name, 17, weight=600)
        x = 250
        for v, c in zip(values, colors, strict=True):
            if v == 0:
                continue
            w = 850 * v / n
            box(x, y, w, 40, c, 1)
            if w < 32:
                text(x + w - 1, y - 6, str(v), 14, c, 650, "end")
            else:
                text(x + w / 2, y + 26, f"{v:,}", 17, "white", 700, "middle")
            x += w

    sign = ("#006f63", "#92450d", "#596780")
    route = ("#24508b", "#754693", "#536372")
    text(
        34,
        35,
        "CAHOKIA   /   III.1      •      SEALED TRAINING MATERIAL",
        15,
        weight=650,
    )
    text(34, 78, "What changed in the accepted examples?", 32, weight=740)
    text(34, 126, "Visible results by operation", 22, weight=650)
    legend(708, 125, zip(("Positive", "Negative", "Zero"), sign))
    text(
        34,
        156,
        "Each bar covers 256 presentations. Counts include replacements after all filters.",
        16,
    )
    datasets = (before["distributions"]["confluence"], after["distribution"])
    for i, (label, d) in enumerate(zip(("III.1", "Correction"), datasets, strict=True)):
        for j, (op, name) in enumerate((("2", "addition"), ("3", "subtraction"))):
            t = d["tables"]["operation_sign/visible"][op]
            bar(
                180 + 121 * i + 59 * j,
                label + "  ·  " + name,
                [t.get(k, 0) for k in ("pos", "neg", "zero")],
                256,
                sign,
            )
    svg.append('<path d="M34 428H1104" stroke="#c4d2e1"/>')
    text(34, 474, "Supervision across all families", 22, weight=650)
    legend(708, 473, zip(("Direct", "Required", "Supplied"), route))
    text(
        34,
        505,
        "Each bar covers 4,096 presentations. A supplied return carries no call or writer label.",
        16,
    )
    for i, (label, d) in enumerate(zip(("III.1", "Correction"), datasets, strict=True)):
        c = d["counts"]
        bar(
            532 + 58 * i,
            label,
            [c["routing"] - c["calls"], c["calls"], c["rows"] - c["routing"]],
            4096,
            route,
        )
    text(
        34,
        675,
        "Both arms use the same 2,816 natural batches. Accuracy is assessed separately on development data.",
        16,
    )
    out = "\n".join([*svg, "</g>", "</svg>", ""])
    ElementTree.fromstring(out)
    return out


def main():
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    options = cli.parse_args()
    before, after = (
        read_json(report.FIGURES / f"iii-confluence-{tag}.json")
        for tag in ("matched", "repair-material")
    )
    repair_material.verify(after, before)
    svg = chart(before, after)
    dest = report.FIGURES / "iii-confluence-repair-material.svg"
    if options.write:
        dest.write_text(svg)
    if dest.read_text() != svg:
        raise ValueError("different material figure")
    print(dest.name)


if __name__ == "__main__":
    main()
