"""Render common-denominator comparisons from public counts only."""

from html import escape
from xml.etree import ElementTree

from cahokia.iii.artifacts import read_json
from scripts.confluence_analysis.health import PATH, verify

COLORS = ("#536783", "#167268", "#b05a26", "#6a46b1", "#006398")


def chart(title, subtitle, arms, footer, *, colors=COLORS, category="DEVELOPMENT"):
    """Each column uses the same denominator at every checkpoint."""
    n = len(arms)
    if not 1 <= n <= len(colors):
        raise ValueError("missing series or color")
    width = 1140
    height = 280 + n * 76
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(subtitle)} {escape(footer)}</desc>',
        f'<rect width="{width}" height="{height}" fill="#f6f8fa" rx="14"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif" fill="#132944">',
    ]

    def label(x, y, text, size=16, color="#132944", weight=450):
        svg.append(
            f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" '
            f'fill="{color}">{escape(str(text))}</text>'
        )

    label(32, 37, "CAHOKIA    /    III.1      •      " + category, 15, "#45617b", 650)
    label(32, 82, title, 32, weight=700)
    label(32, 115, subtitle, 17, "#43566a")
    label(32, 167, "Checkpoint", 17, weight=650)
    data = []
    for name, c, v in arms:
        data.append(
            (
                name,
                [
                    ("Called", c["called"], c["required"]),
                    ("Valid", c["valid"], c["required"]),
                    ("Supported", c["supported"], c["required"]),
                    ("Joint exact", c["joint"], c["required"]),
                    ("Clean direct", c["clean"], c["direct"]),
                    ("False calls", c["false"], c["direct"]),
                    (
                        "Verified exact",
                        v["exact"],
                        v["total"] if "total" in v else v["n"],
                    ),
                ],
            )
        )
    for j, (name, _, total) in enumerate(data[0][1]):
        x = 205 + j * 132
        label(x, 167, name, 16, weight=650)
        label(x, 191, f"of {total:,}", 15, "#51647b")
        for i, (arm, values) in enumerate(data):
            if values[j][2] != total or not 0 <= values[j][1] <= total:
                raise ValueError("changed figure denominator")
            y = 227 + 76 * i
            color = colors[i]
            if j == 0:
                label(32, y + 10, arm, 17, color, 650)
            value = values[j][1]
            label(x, y, f"{value:,}", 18, color, 650)
            for length, fill in ((112, "#d8e2ed"), (112 * value / total, color)):
                if length:
                    svg.append(
                        f'<rect x="{x}" y="{y+12}" width="{length:.2f}" height="11" '
                        f'rx="3" fill="{fill}"/>'
                    )
    for x in (717, 981):
        svg.append(f'<path d="M{x} 146V{height - 99}" stroke="#bbcbd9"/>')
    label(
        32,
        height - 56,
        "Joint exact requires a supported computation and an exact terminated answer. Verified uses a supplied return.",
        16,
    )
    label(32, height - 25, footer, 16, "#43566a")
    out = "\n".join([*svg, "</g>", "</svg>", ""])
    ElementTree.fromstring(out)
    return out


def health_chart():
    data = read_json(PATH)
    verify(data)
    reference = read_json(PATH.with_name("iii-confluence.json"))["health"][0]
    sample = [reference["parent"], reference["control"], *data["samples"]]
    labels = ["III", "Control A", "III.1", "III.1"]
    return chart(
        "Required calls held steady as supported answers rose",
        "Two Confluence checks on the same 41 autonomous requests. One independent scenario per family.",
        [
            (f'{name}  {s["update"]:,}', s["counts"], s["verified"])
            for name, s in zip(labels, sample, strict=True)
        ],
        "At 26,881, seven valid calls still returned a wrong value. A full Standard review is required for a decision.",
    )


if __name__ == "__main__":
    PATH.with_name("iii-confluence-trajectory.svg").write_text(health_chart())
