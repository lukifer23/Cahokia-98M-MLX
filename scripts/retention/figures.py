"""Rebuild the retention figures using only checked public tables."""

from argparse import ArgumentParser
from html import escape
from xml.etree import ElementTree
from scripts.confluence_analysis.repair_result import aggregate
from cahokia.iii.artifacts import read_json
from . import report

INK = "#132944"
MUTED = "#435b72"
CONTROL = "#3d5d84"
CALLED = "#007565"
SUPPLIED = "#7043b7"
RUST = "#ae4d23"
GRID = "#dbe4ec"


class Chart:
    def __init__(self, category, title, subtitle, height):
        self.height = height
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
            f'<rect width="1140" height="{height}" fill="#f6f8fa" rx="14"/>',
            f'<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif" fill="{INK}">',
        ]
        self.label(34, 36, "CAHOKIA  /  III.1      •      " + category, 15, MUTED, 650)
        self.label(34, 80, title, 31, INK, 700)
        self.label(34, 114, subtitle, 17, MUTED)

    def label(self, x, y, value, size=16, color=INK, weight=450, anchor="start"):
        self.out.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-weight="{weight}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def bar(self, x, y, width, height, fill, radius=3):
        if (
            width < 0
            or height < 0
            or x < 0
            or x + width > 1140
            or y < 0
            or y + height > self.height
        ):
            raise ValueError("invalid plot geometry")
        if width and height:
            self.out.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="{radius}" fill="{fill}"/>'
            )

    def legend(self, x, y, label, color):
        self.bar(x, y - 13, 14, 14, color)
        self.label(x + 21, y, label, 16, color, 600)

    def finish(self, footer):
        self.label(34, self.height - 25, footer, 15, MUTED)
        out = "\n".join([*self.out, "</g>", "</svg>"]) + "\n"
        ElementTree.fromstring(out)
        return out


def material(data):
    a = report.verify(data)["exposure"]
    original = aggregate("elementary-result")["training"]
    chart = Chart(
        "ELEMENTARY RETENTION    /    SEALED MATERIAL",
        "Long results return throughout elementary training",
        "Supervised numerical returns by digit count. The revised schedule separates executed arithmetic from supplied results.",
        647,
    )
    chart.legend(34, 159, "Elementary control", CONTROL)
    chart.legend(252, 159, "Revised · executed", CALLED)
    chart.legend(470, 159, "Revised · supplied", SUPPLIED)
    for x, label in [
        (735, "Control"),
        (840, "Executed"),
        (945, "Supplied"),
        (1100, "Revised total"),
    ]:
        chart.label(x, 205, label, 15, MUTED, 600, "end")
    for i, n in enumerate(original["widths"]):
        y = 232 + i * 54
        m, k = [a["widths"][stream][str(i + 1)] for stream in ("executed", "supplied")]
        chart.label(34, y + 8, "1 digit" if i == 0 else f"{i+1} digits", 16, INK, 600)
        scale = 510 / 4200
        chart.bar(126, y - 12, scale * n, 11, CONTROL)
        chart.bar(126, y + 2, scale * m, 13, CALLED, 0)
        chart.bar(126 + scale * m, y + 2, scale * k, 13, SUPPLIED, 0)
        for x, v, col in [
            (735, n, CONTROL),
            (840, m, CALLED),
            (945, k, SUPPLIED),
            (1100, m + k, INK),
        ]:
            chart.label(x, y + 8, f"{v:,}", 17, col, 600, "end")
    chart.bar(34, 532, 1066, 1, GRID)
    chart.label(34, 569, "5–6 digits per quarter", 17, INK, 650)
    for q, v in enumerate(a["quarters"].values()):
        n = sum(v[mode + "/" + width] for mode in ("executed", "supplied") for width in "56")
        chart.label(306 + q * 198, 569, f"Q{q+1}     {n:,}", 17, CALLED, 650)
    return chart.finish(
        "All 1,253 batches passed filtering. These are training examples. Generated answers are measured on independent roots."
    )


COLORS = (SUPPLIED, CONTROL, CALLED)
LABELS = ("Corrected foundation", "Old elementary", "Retention")
LAST = ("corrected", "elementary", "candidate")


def triple(chart, measures):
    for j, color in enumerate(COLORS):
        chart.legend(35 + 300 * j, 156, LABELS[j], color)
        chart.label(891 + 105 * j, 200, ("Base", "Old", "Revised")[j], 15, MUTED, 610, "end")
    for n, (title, denom, scores) in enumerate(measures):
        y = 234 + n * 61
        chart.label(34, y + 4, title, 17, INK, 600)
        chart.label(286, y + 4, "/" + str(denom), 15, MUTED, 550, "end")
        for j, (score, color) in enumerate(zip(scores, COLORS, strict=True)):
            h = y - 18 + j * 13
            if not 0 <= score <= denom:
                raise ValueError("invalid denominator")
            chart.bar(310, h, 468, 9, GRID)
            chart.bar(310, h, 468 * score / denom, 9, color)
            chart.label(891 + 105 * j, y + 4, score, 18, color, 630, "end")


def widths(summary):
    plot = Chart(
        "CROSSED ARITHMETIC   /   SIGN AND WIDTH",
        "Where do the long numbers fail?",
        "Correct program execution and exact autonomous answer together. Each track spans zero to 100%.",
        747,
    )
    groups = []
    for i in range(1, 7):
        rows = [summary[k]["arithmetic"]["counts"]["autonomous/width/" + str(i)] for k in LAST]
        groups.append(
            (
                f"{i} digit" + ("s" if i > 1 else ""),
                rows[0]["n"],
                [r["supported_exact"] for r in rows],
            )
        )
    for name, sign in (("Positive", "pos"), ("Negative", "neg")):
        counts = [summary[k]["arithmetic"]["counts"] for k in LAST]
        groups.append(
            (
                name,
                416,
                [
                    sum(v[f"autonomous/op/{op}/{sign}"]["supported_exact"] for op in (2, 3))
                    for v in counts
                ],
            )
        )
    triple(plot, groups)
    plot.bar(34, 566, 1066, 1, GRID)
    return plot.finish(
        "64 independent roots, 896 requests. The width rows include 64 zero results. The two sign rows exclude them."
    )


def clocks(d):
    patterns = dict(
        aggregate("repair-result")["patterns"],
        elementary=aggregate("elementary-result")["patterns"],
        candidate=d["patterns"],
    )
    plot = Chart(
        "STANDARD   /   TEMPORAL CONTROLS",
        "The clock reaches the model. Do answers change?",
        "Each row counts roots out of 64. A change in the call score alone earns no credit for a correct answer.",
        747,
    )
    cells = []
    for label, key in (
        ("Call margin changed", "changed_margin"),
        ("Boundary reply changed", "boundary_change"),
        ("Both sides correct", "boundary_both"),
        ("All present correct", "all_present"),
        ("Missing time correct", "missing_correct"),
        ("All four correct", "correct"),
    ):
        cells.append((label, 64, [patterns[a]["time"][key] for a in LAST]))
    for label, key in (("Irrelevant clock stable", "identical"), ("Stable and correct", "both")):
        cells.append((label, 64, [patterns[a]["invariance"][key] for a in LAST]))
    triple(plot, cells)
    plot.bar(34, 566, 1066, 1, GRID)
    return plot.finish(
        "Rows 1–6 require sensitivity to elapsed time. Rows 7–8 use a separate family where the answer should remain constant."
    )


def diagnostic_figures(d, probes):
    return {
        "widths": widths(
            dict(
                corrected=aggregate("repair-probes")["arm"],
                **{k: x["summary"] for k, x in probes.items()},
            )
        ),
        "clocks": clocks(d),
    }


def main():
    cli = ArgumentParser()
    cli.add_argument("--panel", choices=("material", "widths", "clocks"), default="material")
    mode = cli.parse_args().panel
    if mode == "material":
        print(material(read_json(report.FIGURES / (report.NAME + ".json"))), end="")
        return
    from . import development as dev, panels

    d = dev.verify(dev.publication(dev.NAME))
    probes = {
        a: panels.verify(dev.publication(panels.name("probe", a)), "probe", a, d)
        for a in panels.ARMS
    }
    print(diagnostic_figures(d, probes)[mode], end="")


if __name__ == "__main__":
    main()
