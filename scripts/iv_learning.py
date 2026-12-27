"""Regenerate the IV learning figure from a checked public training aggregate."""

import argparse
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from scripts.iv_progress import FIGURES, check, read

INK = "#123947"
TEAL = "#027567"
RUST = "#ae421d"
SLATE = "#496572"
GRID = "#d5e2e1"


def figure(data):
    n = check(data)
    if data["version"] < 2 or len(data["blocks"]) < 2:
        raise ValueError("need two full windows with operation diagnostics")
    panel = [dict(update=0, language=data["baseline"]), *data["health"]]
    if [(p["update"]) for p in panel] != sorted({p["update"] for p in panel}):
        raise ValueError("unmatched language series")
    ticks = [p["update"] for p in panel]
    windows = data["blocks"]
    width = data["block_size"]

    def writing(key):
        return [a / total for a, total in (b[key] for b in windows)]

    pooled = [p["language"]["bpb"] for p in panel]
    python = [p["language"]["domains"]["python"]["bpb"] for p in panel]
    operations = writing("operation_correct")
    actions = writing("write_correct")
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 900 458",
        width="1350",
        height="687",
        role="img",
        style="font-family:Helvetica Neue,Arial,sans-serif;font-variant-numeric:tabular-nums",
    )
    ET.SubElement(root, "title").text = f"Cahokia IV learning through {n:,} updates"
    ET.SubElement(root, "desc").text = (
        f"At update {ticks[-1]:,} pooled text cost was {pooled[-1]:.3f} bits per byte. "
        f"With the reference prefix through update {windows[-1]['last']:,}, the last full training window "
        f"had {operations[-1]:.1%} correct operations and {actions[-1]:.1%} correct writes."
    )

    def add(kind, **props):
        fields = {k.replace("_", "-"): str(v) for k, v in props.items()}
        return ET.SubElement(root, kind, fields)

    def text(x, y, title, size=14, color=INK, weight=400, anchor="start"):
        node = add(
            "text", x=x, y=y, fill=color, font_size=size, font_weight=weight, text_anchor=anchor
        )
        node.text = title

    def line(x, y, u, v, c=GRID, w=1):
        add("line", x1=x, y1=y, x2=u, y2=v, stroke=c, stroke_width=w)

    def point(x, y, tone, second):
        if second:
            add("rect", x=x - 3.7, y=y - 3.7, width=7.4, height=7.4, fill=tone, rx=0.7)
        else:
            add("circle", cx=x, cy=y, r=4, fill=tone)

    add("rect", x=0, y=0, width=900, height=458, fill="#ffffff")
    text(26, 31, "CAHOKIA IV   /   ASSEMBLY", 14, TEAL, 700)
    text(874, 31, f"M3 Pro   ·   {n:,} saved updates", 14, SLATE, 500, "end")
    text(26, 67, f"{data['labels']:,} natural targets", 26, INK, 700)
    text(
        874,
        66,
        f"{data['totals']['presentations']:,} procedural presentations",
        18,
        INK,
        600,
        "end",
    )
    line(26, 85, 874, 85)
    line(449, 105, 449, 385)

    def chart(x, heading, unit, steps, series, labels, top, percent):
        top_y, bottom_y = 201, 338
        x0, x1 = x + 53, x + 387
        last = n if "treatment" in data else steps[-1]
        scale = top / 4 if percent else 1
        text(x, 118, heading, 20, INK, 700)
        text(x, 139, unit, 14, SLATE)

        def render(v):
            return f"{v:.1%}" if percent else f"{v:.2f}"

        for j in range(round(top / scale) + 1):
            value = j * scale
            y = round(bottom_y - value / top * (bottom_y - top_y), 2)
            line(x0, y, x1, y)
            text(x0 - 11, y + 4, f"{value:.0%}" if percent else str(j), 13, SLATE, 400, "end")
        if "treatment" in data:
            u = round(x0 + data["treatment"]["after"] / last * (x1 - x0), 2)
            add(
                "line",
                x1=u,
                x2=u,
                y1=top_y - 4,
                y2=bottom_y,
                stroke=INK,
                stroke_width=1.4,
                stroke_dasharray="3 3",
            )
        for a in (0, 0.5, 1):
            x_tick = x0 + a * (x1 - x0)
            line(x_tick, bottom_y, x_tick, bottom_y + 5)
            text(x_tick, bottom_y + 22, f"{int(a * last):,}", 13, SLATE, 400, "middle")
        text((x0 + x1) / 2, 383, "Optimizer update", 13, SLATE, 500, "middle")
        for i, (values, label, tone) in enumerate(zip(series, labels, (TEAL, RUST), strict=True)):
            lx = x + 8 + i * 200
            point(lx, 169, tone, i)
            text(lx + 13, 174, f"{label}   {render(values[-1])}", 16, tone, 600)
            pts = [
                (
                    round(x0 + s / last * (x1 - x0), 2),
                    round(bottom_y - v / top * (bottom_y - top_y), 2),
                )
                for s, v in zip(steps, values, strict=True)
            ]
            add(
                "polyline",
                points=" ".join(f"{u},{v}" for u, v in pts),
                fill="none",
                stroke=tone,
                stroke_width=2.8,
                stroke_dasharray="7 3" if i else "none",
                stroke_linejoin="round",
            )
            every = max(1, math.ceil(len(pts) / 19))
            for j, (u, v) in enumerate(pts):
                if j % every == 0 or j == len(pts) - 1:
                    point(u, v, tone, i)

    chart(
        26,
        "Held-out language",
        f"Bits per byte on {data['baseline']['bytes']:,} bytes   ·   lower is better",
        ticks,
        (pooled, python),
        ("All domains", "Python"),
        math.ceil(max(*pooled, *python)),
        False,
    )
    chart(
        474,
        "Supervised program writes",
        f"Accuracy in {width:,}-update training windows",
        [w["last"] for w in windows],
        (operations, actions),
        ("Operation", "Full write"),
        1,
        True,
    )
    add("rect", x=26, y=402, width=848, height=40, fill="#edf5f2", rx=5)
    text(
        450,
        427,
        f"Vertical marks show the repair after {data['treatment']['after']:,}. Writes require the operation and addresses given the reference prefix."
        if "treatment" in data
        else "Each write sees the reference prefix. A full write needs the correct operation and operand addresses.",
        15,
        INK,
        500,
        "middle",
    )
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", nargs="?", type=Path, default=FIGURES / "iv-progress.json")
    args = parser.parse_args()
    print(figure(read(args.aggregate)), end="")
