"""Regenerate the public display comparison from aggregates, or verify it on the study host."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape

BASE = Path(__file__).resolve().parents[1] / "docs/figures/iii-three-record"
REPORT = "15feedf2c8e4ec5026f15a55dc04e3b222b88674cc7d221af7a6bab2a31d8368"
AGGREGATE = "5883f4dd73eea6bb5d84acff07b5f3d9e1398c167f219d8f3add8c8af33f66b4"
SIDES = ("control", "triple")
BARS = (
    ("Forward execution", "forward", 384),
    ("Reverse execution", "reverse", 384),
    ("Complete pairs", "pairs", 768),
)


def extract():
    from cahokia.iii.artifacts import check
    from scripts.iii_route.study import triple

    report = check(triple.evidence("report-triple"), REPORT)
    data = report["choices"]
    result = dict(report=REPORT, roots=data["pairs"]["n"], interval=data["pairs"]["interval"])
    for arm in SIDES:
        stats = data[arm]
        matrix = [[stats.get(f"chosen/{x}/{y}", 0) for y in range(3)] for x in range(3)]
        if (
            sum(map(sum, matrix)) != 768
            or stats["opcode"] != 768
            or stats["calls"] != 768
            or stats.get("chosen/other", 0)
        ):
            raise ValueError("display programs incomplete or outside the literal inventory")
        result[arm] = dict(
            matrix=matrix, both=stats["marker_both"], **{key: stats[key] for _, key, _ in BARS}
        )
    return result


def draw(data):
    ink, muted = "#122b40", "#466072"
    colors = ("#166395", "#98330c")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 590" role="img">',
        "<title>Ordered record selections and supported execution across all display orders</title>",
        '<rect width="1150" height="590" fill="#f7fafc"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, label, size=18, color=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" '
            f'font-size="{size}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="4" fill="{color}"/>')

    text(
        38, 40, "CAHOKIA III     /     STANDARD     /     THREE-RECORD SUBTRACTION", 16, muted, 700
    )
    text(38, 83, "The writer changed which position it favored", 32, ink, 700)
    text(
        38,
        117,
        f'{data["roots"]} fact sets  ×  6 display orders  ×  2 query directions. Both models called and selected subtraction every time.',
        18,
        muted,
    )
    rect(35, 145, 560, 330, "#ffffff")
    rect(611, 145, 503, 330, "#ffffff")
    text(54, 178, "Chosen addresses · counts", 21, ink, 700)
    text(54, 205, "Rows = left operand     /     Columns = right operand", 17, muted)
    text(636, 178, "Supported execution and complete pairs", 21, ink, 700)
    for side, (key, title) in enumerate(zip(SIDES, ("Control A", "Insertion"))):
        x = 92 + side * 270
        color = colors[side]
        text(x + 78, 237, title, 19, color, 700, "middle")
        rect(637 + side * 165, 193, 14, 14, color)
        text(658 + side * 165, 206, title, 17, color, 700)
        for i in range(3):
            text(x + 27 + 56 * i, 265, i + 1, 16, muted, 700, "middle")
            text(x - 21, 301 + 56 * i, i + 1, 16, muted, 700, "middle")
            for j, n in enumerate(data[key]["matrix"][i]):
                xx, yy = x + 56 * j, 271 + 56 * i
                rect(xx, yy, 53, 53, "#eaf0f5")
                if n:
                    svg.append(f'<g opacity="{0.12+0.88*n/768:.4f}">')
                    rect(xx, yy, 53, 53, color)
                    svg.append("</g>")
                text(xx + 26.5, yy + 33, n, 19, "white" if n >= 400 else ink, 700, "middle")
    for i, (label, k, n) in enumerate(BARS):
        y = 243 + 78 * i
        text(636, y, label, 17, ink, 700)
        for j, key in enumerate(SIDES):
            count = data[key][k]
            rect(636, y + 9 + 21 * j, 356, 15, "#eaf0f5")
            rect(636, y + 9 + 21 * j, 356 * count / n, 15, colors[j])
            text(1090, y + 23 + 21 * j, f"{count}/{n}", 17, colors[j], 700, "end")
    lo, hi = data["interval"]
    delta = (data["triple"]["pairs"] - data["control"]["pairs"]) / 768
    text(
        38,
        511,
        f"Complete pair change   {100*delta:+.2f} percentage points"
        + f"     ·     95% paired interval [{100*lo:.2f}, {100*hi:.2f}]",
        21,
        ink,
        700,
    )
    text(
        38,
        543,
        "Forward means the requested left key appears earlier. A complete pair needs clean retrieval and a supported exact reply.",
        17,
        muted,
    )
    text(
        38,
        569,
        f'Both directions solved on the same display     /     Control {data["control"]["both"]}/384     ·     Insertion {data["triple"]["both"]}/384',
        17,
        muted,
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-private", action="store_true")
    args = cli.parse_args()
    raw = BASE.with_suffix(".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != AGGREGATE:
        raise ValueError("wrong public aggregate")
    data = json.loads(raw)
    if data["report"] != REPORT or (args.verify_private and extract() != data):
        raise ValueError("different source evidence")
    BASE.with_suffix(".svg").write_text(draw(data), encoding="utf-8")


if __name__ == "__main__":
    main()
