"""Paired sensitivities of the frozen III.1 endpoint. Units are percentage points."""

import argparse
from html import escape
from math import ceil
from xml.etree import ElementTree

from cahokia.iii.artifacts import read_json
from . import report, retention, retention_report


def graph(data, *, corrected=None):
    cells = data["arms"]["confluence"]["routing"]["paired"]
    name = "III.1"
    if corrected is not None:
        cells = corrected["paired"]
        name = "III.1 CORRECTION"
    modes = retention.MODES[1:]
    changes = (
        "Training verb",
        "Training names",
        "Both changes",
        "UTC present",
        "Elapsed present",
    )
    limit = max(
        5,
        5
        * ceil(
            max(abs(z) for c in cells.values() for z in [*c["interval"], c["delta"]])
            * 20
        ),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1190 762" role="img" aria-labelledby="title desc">',
        f'<title id="title">How wording and clock inputs affect routing and exact answers on {name}</title>',
        '<desc id="desc">Paired percentage point changes from five input interventions, with 95 percent intervals resampling whole scenarios by family. Positive false call changes are worse.</desc>',
        '<rect width="1190" height="762" rx="18" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    def label(x, y, text, size=15, color="#24415e", weight=450, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(text)}</text>'
        )

    label(
        32,
        38,
        f"CAHOKIA   /   {name}      •      INPUT SENSITIVITY     /     28,247",
        15,
        weight=650,
    )
    label(32, 82, "Which changes affect the decision to compute?", 32, weight=750)
    label(
        32,
        115,
        "Each dot shows a paired change in percentage points. Lines show 95% intervals from 2,000 resamples of whole scenarios.",
        17,
    )
    for j, (kind, metric, title, color) in enumerate(
        (
            ("direct", "call", "False calls · 768 direct requests", "#b24925"),
            ("direct", "clean", "Clean answers · 768 direct requests", "#006f63"),
            ("required", "call", "Calls · 256 required requests", "#235ca6"),
            ("required", "joint", "Supported exact · 256 required requests", "#006f63"),
        )
    ):
        x = 32 + 582 * (j % 2)
        y = 173 + 260 * (j // 2)
        origin = x + 304
        label(x, y, title, 21, weight=700)
        for v in (-limit, 0, limit):
            px = origin + 154 * v / limit
            svg.append(
                f'<path d="M{px} {y+39}v170" stroke="{("#8d9eaf" if v==0 else "#d4dfe7")}" stroke-width="1.5"/>'
            )
            label(px, y + 31, str(v), 14, anchor="middle")
        for k, (mode, txt) in enumerate(zip(modes, changes, strict=True)):
            c = cells[f"{kind}/{mode}/{metric}"]
            a, b = [origin + v * 15400 / limit for v in c["interval"]]
            pt = origin + c["delta"] * 15400 / limit
            py = y + 57 + 34 * k
            label(x, py + 5, txt, 16)
            svg.append(
                f'<path d="M{a:.2f} {py}H{b:.2f}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
            )
            svg.append(
                f'<circle cx="{pt:.2f}" cy="{py}" r="6" fill="{color}" stroke="white" stroke-width="1.3"/>'
            )
            label(
                x + 540, py + 5, format(100 * c["delta"], "+.2f"), 16, color, 650, "end"
            )
    label(
        32,
        692,
        "Verbs and names are compared with the original requests. Each clock contrast compares presence with absence.",
        17,
    )
    label(
        32,
        726,
        "The same 256 scenarios supply the direct requests. Of these, 128 also supply required requests. More false calls are worse.",
        16,
    )
    out = "\n".join([*svg, "</g>", "</svg>", ""])
    ElementTree.fromstring(out)
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    base, probes, observed = [
        read_json(report.FIGURES / f"iii-confluence-{k}.json")
        for k in ("matched", "probes", "retention")
    ]
    retention_report.verify(observed, base, probes)
    content = graph(observed)
    dest = report.FIGURES / "iii-confluence-retention.svg"
    if args.write:
        dest.write_text(content)
    if content != dest.read_text():
        raise ValueError("different routing graph")
    print(dest.name)


if __name__ == "__main__":
    main()
