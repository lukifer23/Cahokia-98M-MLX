"""Generate four-arm comparisons with whole-scenario uncertainty."""

import argparse
from html import escape
from math import ceil
from xml.etree import ElementTree
from . import figures, report, repair_result as result


ARMS = ("parent", "control", "confluence", "corrected")
NAMES = ("III", "Control A", "III.1", "Correction")


def native(summaries, *, transfer=False):
    return figures.chart(
        "Autonomous and supplied results at four checkpoints",
        "Native depth two on 768 scenarios. Each column compares identical requests across the four models.",
        [
            (
                f'{name}  {x["update"]:,}',
                x["counts"]["total"],
                x["conditions"]["verified"],
            )
            for k, name in zip(ARMS, NAMES, strict=True)
            for x in (summaries[k],)
        ],
        "False calls are errors. The recovery reference is III. The three later endpoints used identical natural batches.",
        category="TRANSFER" if transfer else "STANDARD DEVELOPMENT",
    )


def paired(data, *, transfer=False):
    lines = [
        ("Required calls", "required/called"),
        ("Supported executions", "required/robust"),
        ("Supported exact", "required/supported_exact"),
        ("Clean direct", "direct/clean"),
        ("False calls", "direct/called"),
        ("Marker supported exact", "marker/supported_exact"),
        ("Verified return exact", "verified/exact"),
        ("Swapped return exact", "swapped/exact"),
        ("Opposite sign exact", "opposite/exact"),
    ]
    if not transfer:
        lines.extend(
            [("Ordinary complete pairs", "base3"), ("Renamed complete pairs", "names3")]
        )

    def measure(arm, key):
        if key in ("base3", "names3"):
            if arm == "parent":
                return data["focus"][key]["paired"]
            return data["focus_delta"][arm][key]
        return data["paired"][arm]["rates"][key]

    bound = max(
        5,
        5
        * ceil(
            max(
                abs(x) * 20
                for arm in ARMS[:-1]
                for _, key in lines
                for x in measure(arm, key)["interval"]
            )
        ),
    )
    h = 320 + 70 * len(lines)
    panel = "TRANSFER" if transfer else "STANDARD DEVELOPMENT"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1290 {h}" role="img" aria-labelledby="title desc">',
        f'<title id="title">Corrected endpoint versus each reference on {panel.lower()}</title>',
        '<desc id="desc">Each dot represents the correction minus the reference in percentage points. The interval resamples whole independent groups. For false calls positive values are worse.</desc>',
        f'<rect width="1290" height="{h}" rx="18" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]

    label, line = pens(parts)
    label(32, 38, "CAHOKIA    /    III.1      •      " + panel, 15, weight=650)
    label(32, 83, "How much did the correction change each result?", 32, weight=740)
    label(
        32,
        120,
        "Dots show the difference in percentage points. Brackets give the 95% interval from resampling whole groups.",
        18,
    )
    label(32, 169, "Correction minus", 18, weight=650)
    for i, (name, key) in enumerate(lines):
        y = 226 + i * 70
        if i % 2 == 0:
            parts.append(
                f'<rect x="19" y="{y-19}" width="1252" height="68" rx="8" fill="#eaf0f5"/>'
            )
        label(32, y + 19, name, 17, weight=600)
    for j, arm in enumerate(ARMS[:-1]):
        x = 435 + 329 * j
        c = figures.COLORS[j]
        label(x, 169, NAMES[j], 20, c, 700, "middle")
        label(x, 193, "0", 14, anchor="middle")
        label(x - 134, 193, "−" + str(bound), 14, anchor="middle")
        label(x + 134, 193, "+" + str(bound), 14, anchor="middle")
        line(x, 203, x, 70 * len(lines) + 203, "#9eafc1", 1.2)
        for i, (_, key) in enumerate(lines):
            y = 226 + 70 * i
            d = measure(arm, key)
            lo, hi = d["interval"]

            def pos(v):
                return x + 13400 * v / bound

            def fmt(v):
                return f"{100*v:+.1f}" if abs(v) >= 0.0005 else "0.0"

            line(x - 134, y, x + 134, y, "#cedbe5")
            line(pos(lo), y, pos(hi), y, c, 3.5)
            for edge in (lo, hi):
                line(pos(edge), y - 5, pos(edge), y + 5, c, 2)
            parts.append(
                f'<circle cx="{pos(d["delta"]):.2f}" cy="{y}" r="6.5" fill="{c}" stroke="white" stroke-width="1.8"/>'
            )
            label(
                x,
                y + 31,
                f'{fmt(d["delta"])}    [{fmt(lo)}, {fmt(hi)}]',
                16,
                c,
                600,
                "middle",
            )
    label(
        32,
        h - 55,
        "Lower false-call rates are better. A gain in required calls alone does not establish correct execution.",
        17,
    )
    label(
        32,
        h - 24,
        "Results apply to these scenarios and checkpoints. Intervals do not include uncertainty across training seeds.",
        16,
    )
    return finish(parts)


def pens(parts):
    def label(x, y, text, size=16, c="#173150", weight=450, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-size="{size}" font-weight="{weight}">{escape(text)}</text>'
        )

    def line(x, y, x1, y1, c, w=1):
        parts.append(
            f'<path d="M{x:.2f} {y:.2f}L{x1:.2f} {y1:.2f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    return label, line


def finish(parts):
    svg = "\n".join([*parts, "</g>", "</svg>", ""])
    ElementTree.fromstring(svg)
    return svg


def clipping(training):
    table = training["concentration"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 644" role="img" aria-labelledby="title desc">',
        '<title id="title">Effect of unit clipping across identical natural schedules and different event curricula</title>',
        '<desc id="desc">Each bar shows the fraction of summed squared gradient norms from the largest one eighth of steps. Event gradients are more concentrated than natural gradients before clipping.</desc>',
        '<rect width="1200" height="644" rx="18" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]
    label, line = pens(parts)
    label(
        32, 40, "CAHOKIA    /    III.1      •      TRAINING GRADIENTS", 15, weight=650
    )
    label(
        32, 86, "How much of the gradient comes from the largest steps?", 32, weight=740
    )
    label(
        32,
        125,
        "Share of summed squared norms from the largest 12.5% of steps, ranked before clipping in each stream.",
        18,
    )
    for j, (key, title, n) in enumerate(
        [("text", "Natural text", 2816), ("event", "Procedural events", 256)]
    ):
        x = 32 + 580 * j
        label(x, 181, title, 22, weight=680)
        label(x, 211, f"Highest {n//8:,} of {n:,} steps", 17)
        x0 = x + 125
        for level in (0, 25, 50, 75, 100):
            at = x0 + 3.36 * level
            line(at, 251, at, 518, "#d1dce8")
            label(at, 242, str(level) + "%", 14, anchor="middle")
        for i, arm in enumerate(("control", "confluence", "repair")):
            pair = table[arm][key]
            y = 275 + 92 * i
            label(x, y + 24, NAMES[1 + i], 17, weight=680)
            for b, (phase, color) in enumerate(
                (("pre", "#aa4c22"), ("post", "#00695d"))
            ):
                score = sum(pair["upper"][phase].values()) / sum(
                    sum(v[phase].values()) for v in pair.values()
                )
                endpoint = x0 + 336 * score
                line(x0, y + 30 * b, endpoint, y + 30 * b, color, 11)
                label(endpoint + 12, y + 6 + 30 * b, f"{score:.1%}", 16, color, 650)
        parts.append(
            f'<path d="M{x0+42} 251v267" stroke="#183352" stroke-dasharray="5 5" stroke-width="1.4"/>'
        )
    for x, color, name in [
        (40, "#aa4c22", "Before clipping"),
        (278, "#00695d", "After unit clipping"),
    ]:
        line(x, 555, x + 32, 555, color, 10)
        label(x + 50, 561, name, 17, weight=620)
    label(552, 561, "The dashed line marks an equal 12.5% share.", 17)
    label(
        32,
        610,
        "The optimizer applies momentum and scaling after clipping. These bars describe its input gradients.",
        17,
    )
    return finish(parts)


def natural(data):
    """Separate exact continuation counts from document-weighted recurrence effects."""
    arms = data["arms"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 867" role="img" aria-labelledby="title desc">',
        '<title id="title">Cahokia text continuation and recurrence</title>',
        '<desc id="desc">Exact prefixes from free greedy predictions on held documents and the change in bits per byte at different recurrent depths. Each checkpoint uses the same document cuts.</desc>',
        '<rect width="1280" height="867" fill="#f6f8fa" rx="14"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]
    label, line = pens(parts)
    label(
        34,
        39,
        "CAHOKIA    /    III.1     •     DEVELOPMENT DOCUMENTS",
        15,
        "#45617b",
        680,
    )
    label(
        34, 87, "How much of the next 16 tokens does the model predict?", 32, weight=720
    )
    label(
        34,
        120,
        "Each bar shows the fraction of greedy continuations that began with the indicated number of correct tokens.",
        18,
    )
    for col, (domain, title) in enumerate(
        (("pooled", "All domains"), ("python", "Python"))
    ):
        left = 34 + 622 * col
        src = arms["parent"]["completion"][domain]
        n = src["counts"]["n"]
        label(
            left,
            170,
            f'{title}   ·   {n} cuts in {src["groups"]} groups',
            21,
            weight=680,
        )
        for j, name in enumerate(("At least 1", "At least 4", "All 16", "Mean prefix")):
            label(left + 145 + 115 * j, 209, name, 16, weight=600)
        for row, k in enumerate(ARMS):
            c = figures.COLORS[row]
            stats = arms[k]["completion"][domain]
            y = 246 + 47 * row
            label(left, y + 7, NAMES[row], 18, c, 650)
            for j, metric in enumerate(("first", "four", "full")):
                count = stats["counts"][metric]
                x = left + 145 + 115 * j
                label(x, y, str(count), 17, c, 660)
                parts.append(
                    f'<rect x="{x}" y="{y+8}" width="94" height="7" rx="3" fill="#dce5ef"/>'
                )
                if count:
                    parts.append(
                        f'<rect x="{x}" y="{y+8}" width="{94*count/n:.3f}" height="7" rx="2" fill="{c}"/>'
                    )
            label(left + 490, y + 6, f'{stats["mean_prefix"]:.3f}', 18, c, 650)
    line(34, 434, 1245, 434, "#cfdae6", 2)
    label(34, 483, "What changes when the shared block runs again?", 28, weight=710)
    label(
        34,
        518,
        "Change in BPB from depth two. Left of zero is better. Intervals use 2,000 paired resamples of document groups.",
        18,
    )
    for col, (domain, title) in enumerate(
        (("pooled", "All domains"), ("python", "Python"))
    ):
        left = 34 + 622 * col
        cells = {
            k: [
                arms[k]["depths"][d]["paired"][domain]["group_mean"] for d in ("1", "3")
            ]
            for k in ARMS
        }
        extent = max(
            0.01,
            ceil(
                100
                * max(
                    abs(v)
                    for scores in cells.values()
                    for s in scores
                    for v in s["interval"]
                )
            )
            / 100,
        )
        label(
            left, 566, f'{title}   ·   {cells["parent"][0]["n"]} groups', 20, weight=680
        )
        for j, desc in enumerate(("Depth 1 − 2", "Depth 3 − 2")):
            x0 = left + 235 + 220 * j
            label(x0, 598, desc, 16, weight=660, anchor="middle")
            for v in (-1, 0, 1):
                x = x0 + 91 * v
                line(x, 630, x, 795, "#a1b5c8" if not v else "#dce5ef", 1.2)
                label(
                    x,
                    622,
                    f"{extent*v:+.2f}" if v else "0",
                    13,
                    "#466179",
                    anchor="middle",
                )
            for row, k in enumerate(ARMS):
                c = figures.COLORS[row]
                y = 646 + 44 * row
                d = cells[k][j]
                lo, hi = d["interval"]
                mark = x0 + 91 * d["delta"] / extent
                if j == 0:
                    label(left, y + 6, NAMES[row], 17, c, 640)
                line(x0 + 91 * lo / extent, y, x0 + 91 * hi / extent, y, c, 3.8)
                parts.append(
                    f'<circle cx="{mark:.3f}" cy="{y}" r="5.8" fill="{c}" stroke="#fff" stroke-width="1.4"/>'
                )
                label(x0, y + 20, f'{d["delta"]:+.4f}', 14, c, 640, "middle")
    label(
        34,
        838,
        "Exact prefixes penalize plausible alternatives. BPB averages here give equal weight to groups. Python outputs were not executed.",
        17,
    )
    return finish(parts)


def render(data, *, transfer=False):
    if transfer:
        from . import transfer_report

        transfer_report.verify(
            data,
            result.aggregate("matched"),
            result.aggregate("repair-result"),
            result.aggregate("repair-training"),
        )
        summaries = {k: v["standard"] for k, v in data["arms"].items()}
    else:
        base = result.aggregate("matched")
        result.verify(
            data,
            result.aggregate("repair-training"),
            result.aggregate("repair-material"),
            base,
            result.aggregate("probes"),
        )
        summaries = dict(base["standard"], corrected=data["standard"])
    return dict(
        standard=native(summaries, transfer=transfer),
        paired=paired(data, transfer=transfer),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--transfer", action="store_true")
    args = cli.parse_args()
    if args.transfer:
        family = "transfer"
        data = result.aggregate("transfer")
        panels = render(data, transfer=True)
        panels["natural"] = natural(data)
    else:
        family = "repair"
        panels = render(result.aggregate("repair-result"))
        panels["clipping"] = clipping(result.aggregate("repair-training"))
    for key, svg in panels.items():
        dest = report.FIGURES / f"iii-confluence-{family}-{key}.svg"
        if args.write:
            dest.write_text(svg)
        if dest.read_text() != svg:
            raise ValueError("changed corrective chart")
        print(dest.name)


if __name__ == "__main__":
    main()
