"""A reproducible comparison of the long reader and the operand selector."""

from html import escape
from xml.etree import ElementTree
from cahokia.iii.artifacts import read_json
from . import report, supplement
from .figures import COLORS


def chart(data, *, corrected=None):
    arms = [data["arms"][k] for k in ("parent", "control", "confluence")]
    labels = ("III  25,175", "A  28,247", "III.1  28,247")
    shift = 0
    count = "three"
    if corrected is not None:
        arms.append(corrected)
        labels += ("Correction",)
        shift = 57
        count = "four"
    height = 778 + 2 * shift
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">Decimal reading and first-instruction role accuracy across the {count} endpoints</title>',
        '<desc id="desc">The first panel compares exact terminated answers by verified result width. The second compares both ordered addresses after supplying a marker for the diagnostic cases.</desc>',
        f'<rect width="1140" height="{height}" rx="14" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    def label(x, y, s, size=16, color="#173150", weight=450):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def panel(y, title, columns):
        label(32, y, title, 25, weight=700)
        for i, (name, color) in enumerate(zip(labels, COLORS)):
            label(32, y + 100 + 57 * i, name, 17, color, 650)
        for j, (key, lookup) in enumerate(columns):
            x = 194 + 154 * j
            label(x, y + 37, key, 16, weight=650)
            values = [lookup(a) for a in arms]
            n = values[0][1]
            label(x, y + 59, f"of {n:,}", 15, "#536783")
            for i, (count, total) in enumerate(values):
                if not 0 <= count <= n or total != n or n <= 0:
                    raise ValueError("unmatched graph cells")
                color = COLORS[i]
                top = y + 94 + i * 57
                label(x, top, f"{count:,}   ·   {count/n:.0%}", 16, color, 600)
                for length, fill in ((130, "#dce5ef"), (130 * count / n, color)):
                    if length:
                        svg.append(
                            f'<rect x="{x}" y="{top+8}" width="{length:.2f}" height="10" rx="3" fill="{fill}"/>'
                        )

    label(
        32,
        38,
        "CAHOKIA    /    III.1      •      DEVELOPMENT DIAGNOSTICS",
        15,
        "#45617b",
        650,
    )
    label(32, 78, "Where generation and operand selection break down", 32, weight=700)

    def reading(w):
        def cell(a):
            t = a["arithmetic"]["counts"][f"verified/width/{w}"]
            return t["exact"], t["n"]

        return cell

    panel(
        133,
        "Exact terminated answer after a verified return",
        [(f"{w} digit" + ("s" if w > 1 else ""), reading(w)) for w in range(1, 7)],
    )
    label(
        32,
        399 + shift,
        "All 896 requests come from 64 magnitude groups. The decoder can emit any token in its vocabulary.",
        16,
        "#43566a",
    )
    svg.append(f'<path d="M32 {424+shift}H1108" stroke="#bbcbd9"/>')

    def roles(k):
        def cell(a):
            t = a["roles"][k]["marker"]["counts"]
            return t["ordered"], t["n"]

        return cell

    names = (
        ("Ordinary", "ordinary"),
        ("Renamed", "ordinary_renamed"),
        ("Deducted", "deducted"),
        ("Deducted + IDs", "deducted_renamed"),
        ("Away", "away"),
        ("Equal values", "equal"),
    )
    panel(
        468 + shift,
        "Both first-instruction addresses correct with a supplied marker",
        [(label, roles(key)) for label, key in names],
    )
    label(
        32,
        734 + 2 * shift,
        "Each column uses 32 fact groups. “Deducted + IDs” changes both wording and identifiers. Equal values use distinct keys.",
        16,
        "#43566a",
    )
    out = "\n".join([*svg, "</g>", "</svg>", ""])
    ElementTree.fromstring(out)
    return out


def main():
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = read_json(report.FIGURES / "iii-confluence-probes.json")
    supplement.verify(data, read_json(report.FIGURES / "iii-confluence-matched.json"))
    svg = chart(data)
    path = report.FIGURES / "iii-confluence-probes.svg"
    if args.write:
        path.write_text(svg)
    if path.read_text() != svg:
        raise ValueError("different diagnostic graph")
    print(path.name)


if __name__ == "__main__":
    main()
