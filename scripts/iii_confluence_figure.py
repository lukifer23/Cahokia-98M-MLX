"""Render the frozen small-sample comparison from the public pause aggregate."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from scripts.iii_confluence_report import verify

FIGURES = Path(__file__).resolve().parents[1] / "docs/figures"
PAUSE = FIGURES / "iii-confluence.json"
EARLY = FIGURES / "iii-confluence-health.svg"
ARMS = (
    ("parent", "III", "#586882"),
    ("control", "Control A", "#007765"),
    ("candidate", "Confluence", "#ac4c14"),
)


def health(report):
    verify(report)
    sample = report["health"][0]
    updates = [sample[k]["update"] for k, *_ in ARMS]
    if updates != [25175, 28247, 25351] or report["update"] != 26344:
        raise ValueError("expected the original pre-reboot sample")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 534" role="img" '
        'aria-labelledby="title description">',
        '<title id="title">Early Confluence health check on identical requests</title>',
        '<desc id="description">The candidate called on 18 of 23 required requests. '
        'Two yielded supported exact answers. All four unnecessary calls were '
        'presentations of one time question. Each family has only one root.</desc>',
        '<rect width="1080" height="534" rx="16" fill="#f6f8fa"/>',
        '<g font-family="-apple-system, BlinkMacSystemFont, DejaVu Sans, sans-serif" '
        'fill="#162740">',
    ]

    def label(x, y, text, size=16, bold=False, **params):
        attrib = " ".join(f'{key}="{value}"' for key, value in params.items())
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}" '
            f"{attrib}>{escape(text)}</text>"
        )

    def bar(x, y, width, color):
        if width:
            svg.append(
                f'<rect x="{x}" y="{y}" width="{width:.2f}" height="11" rx="3" fill="{color}"/>'
            )

    label(34, 36, "CAHOKIA   /   III.1     •     EARLY HEALTH CHECK", 14, True, fill="#4c607a")
    label(34, 79, "More required calls, fewer supported answers", 32, True)
    label(34, 110, "Same requests across checkpoints. One scenario per family. Exposure differs.", 18)
    for j, ((_, title, color), update) in enumerate(zip(ARMS, updates, strict=True)):
        x = 34 + 322 * j
        bar(x, 144, 26, color)
        label(x + 36, 156, f"{title} at {update:,}", 17, True, fill=color)

    metrics = (
        ("Required calls", "called", 23),
        ("Supported exact", "joint", 23),
        ("Clean direct", "clean", 18),
        ("False calls", "false", 18),
        ("Verified exact", "verified", 24),
    )
    for j, (name, metric, n) in enumerate(metrics):
        x = 34 + j * 207
        label(x, 207, name, 17, True)
        label(x, 232, f"{n} requests", 15, fill="#4c607a")
        for row, (arm, _, color) in enumerate(ARMS):
            data = sample[arm]
            count = data["verified"]["exact"] if metric == "verified" else data["counts"][metric]
            y = 259 + 42 * row
            bar(x, y, 132, "#dae3ec")
            bar(x, y, 132 * count / n, color)
            label(x + 141, y + 12, str(count), 18, True, fill=color)

    svg.append('<path d="M34 387 H1046" stroke="#c2cedb"/>')
    label(34, 421, "All 18 required calls executed. Fifteen returned a wrong value and one agreed by accident.", 17)
    label(34, 453, "All four false calls came from one question under four clock settings.", 17)
    label(34, 493, "Verified answers use a supplied return. Only the full Standard review can determine eligibility.", 16, fill="#4c607a")
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    EARLY.write_text(health(json.loads(PAUSE.read_text())))
