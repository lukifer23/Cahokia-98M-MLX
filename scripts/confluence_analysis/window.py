"""Account for resumed work by subtracting the authenticated pause prefix."""

from math import isclose
import json
from pathlib import Path

from cahokia.iii.artifacts import read_json
from scripts import iii_confluence_report

FIGURES = Path(__file__).resolve().parents[2] / "docs/figures"


def resume(before, after):
    for s in (before, after):
        iii_confluence_report.verify(s)
    if (
        (before["update"], after["update"]) != (26344, 28247)
        or set(before["attempts"]) != {"406", "407"}
        or set(after["attempts"]) != {"406", "407", "408"}
        or before["checkpoint"]
        != "b8ff51c9892a9e92689c34dae0c8d666c36494c900b1a85e3b66b46caa4e4ff4"
        or after["checkpoint"] == before["checkpoint"]
        or any(after["attempts"][i] != v for i, v in before["attempts"].items())
        or after["health"][: len(before["health"])] != before["health"]
    ):
        raise ValueError("incompatible pause prefix")
    seconds = after["attempts"]["408"]["seconds"]
    elapsed = after["synchronized_seconds"] - before["synchronized_seconds"]
    if (
        not isclose(seconds, after["seconds"] - before["seconds"])
        or not 0 < elapsed < seconds
    ):
        raise ValueError("incorrect resumed clock")
    counts = {k: n - before["counts"][k] for k, n in after["counts"].items()}
    updates = after["updates"] - before["updates"]
    steps = {
        k: v["steps"] - before["streams"][k]["steps"]
        for k, v in after["streams"].items()
    }
    if (
        steps != {"text": 1745, "event": 158}
        or sum(steps.values()) != updates
        or counts["natural"] != 7147520
        or counts["rows"] != 2528
    ):
        raise ValueError("changed resumed material")
    return dict(
        updates=updates,
        steps=steps,
        counts=counts,
        seconds=seconds,
        synchronized_seconds=elapsed,
        charged_rate=counts["natural"] / seconds,
        synchronized_rate=counts["natural"] / elapsed,
    )


def load():
    pause = read_json(FIGURES / "iii-confluence.json")
    final = read_json(FIGURES / "iii-confluence-training.json")
    return pause, resume(pause, final), final


def chart(pause, resumed, final):
    """Dot plot on a labelled rate axis with the charged times alongside."""
    from math import floor, ceil
    from xml.etree import ElementTree

    if resumed != resume(pause, final):
        raise ValueError("inconsistent resumed values")
    records = (pause, resumed, final)
    rates = [r[k] for r in records for k in ("charged_rate", "synchronized_rate")]
    step = 100
    lo = (floor(min(rates) / step) - 1) * step
    hi = (ceil(max(rates) / step) + 1) * step

    def position(r):
        return 370 + 492 * (r - lo) / (hi - lo)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 490" role="img" aria-labelledby="title desc">',
        '<title id="title">One training schedule across the reboot</title>',
        '<desc id="desc">Rates include all 3,072 updates. The dot shows synchronized speed, the square includes all charged training time.</desc>',
        '<rect width="1120" height="490" fill="#f6f8fa" rx="14"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    def text(x, y, value, *, size=16, color="#173150", bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{650 if bold else 450}" fill="{color}">{value}</text>'
        )

    def line(x, y, x2, y2, color="#ccd8e2", w=1):
        svg.append(
            f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{w}"/>'
        )

    teal = "#006b65"
    ochre = "#a64517"
    text(
        32,
        38,
        "CAHOKIA    /    III.1      •      METAL TRAINING",
        color="#45617b",
        size=15,
        bold=True,
    )
    text(32, 82, "One training schedule across the reboot", size=32, bold=True)
    text(
        32,
        117,
        "Throughput in natural targets per second, including the time spent on procedural updates.",
        size=18,
    )
    text(32, 164, "Training interval", bold=True)
    text(228, 164, "Charged time", bold=True)
    text(920, 164, "Charged", color=ochre, bold=True)
    text(1015, 164, "Synced", color=teal, bold=True)
    for v in range(lo, hi + 1, step):
        x = position(v)
        text(x, 164, f"{v:,}", size=15, color="#45617b", anchor="middle")
        line(x, 181, x, 383)
    for j, (r, title, steps) in enumerate(
        zip(
            records,
            ("Before reboot", "After reboot", "Full window"),
            ("25,176–26,344", "26,345–28,247", "25,176–28,247"),
            strict=True,
        )
    ):
        y = 211 + 73 * j
        text(32, y, title, bold=True, size=18)
        text(32, y + 22, steps, size=15, color="#52697f")
        text(228, y + 5, f'{r["seconds"]:,.1f} s', size=17)
        a, b = r["charged_rate"], r["synchronized_rate"]
        if b < a:
            raise ValueError("synchronized time exceeds charged budget")
        x, x2 = position(a), position(b)
        line(x, y, x2, y, "#7b91a6", 4)
        svg.append(
            f'<rect x="{x-8}" y="{y-8}" width="16" height="16" fill="{ochre}" rx="2"/>'
        )
        svg.append(f'<circle cx="{x2}" cy="{y}" r="8.5" fill="{teal}"/>')
        text(920, y + 5, f"{a:,.0f}", color=ochre, bold=True, size=18)
        text(1015, y + 5, f"{b:,.0f}", color=teal, bold=True, size=18)
    line(32, 403, 1088, 403)
    text(
        32,
        435,
        "Squares include restore, checks and saves on training rows 406–408. Circles use synchronized step time.",
    )
    text(
        32,
        463,
        "The full rate uses total targets divided by total seconds. The reboot and separate review are outside both clocks.",
        color="#45617b",
    )
    result = "\n".join([*svg, "</g>", "</svg>", ""])
    ElementTree.fromstring(result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    rows = load()
    print(json.dumps(rows[1], sort_keys=True))
    if args.render:
        (FIGURES / "iii-confluence-training.svg").write_text(chart(*rows))
