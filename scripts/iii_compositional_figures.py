"""Small accessible SVG figures derived from the checked III.3 reporting records."""

import argparse
from html import escape
from pathlib import Path

from scripts import iii_compositional_report as report, iii_paper as typeset
from scripts.iii_paper import txt, rect, line, INK, TEAL, SOFT, LINE, PAPER, require

WHITE = "#ffffff"
MINT = "#dff2ea"


def canvas(title, description, height, art):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 {height}" '
        f'width="1050" height="{int(height * 1.5)}" style="width:100%;height:auto;'
        f'font-family:Helvetica Neue,Arial,sans-serif" role="img" aria-label="{escape(title)}">'
        f"<title>{escape(title)}</title><desc>{escape(description)}</desc>"
        f"{rect(0, 0, 700, height, WHITE)}{art}</svg>"
    )


def title(text, sub):
    return txt(12, 24, text, INK, 19, "start", 700) + txt(12, 46, sub, SOFT, 13)


def routing(data):
    """A keyword rule can route correctly without identifying an operation or its operands."""
    old = typeset.load("iii-deliberation-preparation")["cells"]["routing"]
    new = data["audit"]["tables"]["routing/keyword"]["counts"]
    calls = data["counts"]["calls"]
    no_call = data["counts"]["routing"] - calls
    n = calls + no_call
    direct = (old["0/1"], new["1"]["direct"])
    required = (old["1/0"], new["0"]["call"])
    correct = (old["0/0"] + old["1/1"], new["0"]["direct"] + new["1"]["call"])
    require(
        correct == (data["prior"]["word_rule"], data["audit"]["coverage"]["word_rule"]["correct"])
    )
    require(
        all(
            total + false + miss == n
            for total, false, miss in zip(correct, direct, required, strict=True)
        )
    )
    require(
        (sum(v["direct"] for v in new.values()), sum(v["call"] for v in new.values()))
        == (no_call, calls)
    )
    heading = "How useful is an arithmetic keyword for routing?"
    desc = "Request a calculation whenever an arithmetic keyword appears."
    art = title(heading, "The rule requests a calculation whenever it sees an arithmetic keyword.")
    x, width = 235, 336
    for p in range(0, 101, 25):
        u = x + width * p / 100
        art += line(u, 78, u, 278, LINE) + txt(u, 71, f"{p}%", SOFT, 11, "middle")
    for i, (label, scope, nums, denom) in enumerate(
        (
            ("Irrelevant keyword", "Direct answers", direct, no_call),
            ("No keyword", "Required calculations", required, calls),
            ("Rule succeeds", "All routing decisions", correct, n),
        )
    ):
        y = 90 + i * 69
        art += txt(12, y + 11, label, INK, 15, "start", 600)
        art += txt(12, y + 30, f"{scope}  ·  {denom:,}", SOFT, 12)
        for j, (arm, tone) in enumerate((("III.2", SOFT), ("III.3", TEAL))):
            z = y + 21 * j
            v = nums[j]
            art += txt(x - 10, z + 10, arm, tone, 12, "end", 600)
            art += rect(x, z, width, 11, PAPER, 1) + rect(
                x, z, round(v * width / denom, 3), 11, tone, 1
            )
            art += txt(634, z + 11, f"{v:,}", tone, 13, "end", 600)
            art += txt(689, z + 11, f"{v / denom:.1%}", tone, 13, "end", 600)
    art += rect(10, 289, 680, 41, MINT, 5)
    focus = data["audit"]["tables"]["focused/give_only"]
    require(focus["accuracy"] == 0.5)
    art += txt(
        23,
        315,
        f"On the {focus['n']:,} focused III.3 requests, “Give only” predicts the route at chance (50%).",
        INK,
        14,
        "start",
        500,
    )
    return canvas(heading, desc, 340, art)


def capacity(data):
    """One scale for all cells, including the eight-instruction column."""
    quarters = data["audit"]["tables"]["reduction/quarter"]["counts"]
    counts = data["counts"]
    rows = [[quarters[str(i)][str(j)] for j in range(1, 9)] for i in range(4)]
    totals = list(map(sum, zip(*rows, strict=True)))
    require(sum(totals) == data["audit"]["families"]["reduction"] and all(min(r) > 0 for r in rows))
    require(
        totals[-1] == data["audit"]["coverage"]["writes"]["8"] and totals[-2] == counts["op/7/0"]
    )
    heading = "Short and long reductions occur together"
    art = title(
        heading,
        f"Counts across {sum(totals):,} requests, grouped by quarter of the procedural schedule.",
    )
    art += txt(12, 78, "Writes", INK, 14, "start", 600)
    for j in range(8):
        art += txt(161 + 70 * j, 78, j + 1, TEAL if j == 7 else INK, 15, "middle", 700)
    for i, row in enumerate(rows):
        y = 89 + 39 * i
        art += txt(12, y + 22, f"Quarter {i + 1}", INK, 14)
        for j, n in enumerate(row):
            x = 128 + 70 * j
            fill = ("#eff6f4", "#d5ece7", "#afdcd4", "#347d79", TEAL)[min(4, max(0, n // 10 - 6))]
            art += rect(x, y, 66, 35, fill, 3) + txt(
                x + 33, y + 23, n, WHITE if n >= 90 else INK, 15, "middle", 600
            )
    art += line(10, 251, 685, 251)
    art += txt(12, 273, "All quarters", INK, 14, "start", 700)
    for j, n in enumerate(totals):
        art += txt(161 + 70 * j, 273, f"{n:,}", TEAL if j == 7 else INK, 15, "middle", 700)
    art += txt(12, 312, "Supervision in slot eight", INK, 15, "start", 700)
    parts = [
        (label, counts[f"op/7/{k}"])
        for label, k in zip(
            ("Halt", "Add", "Subtract", "Minimum", "Maximum"), (0, 2, 3, 6, 7), strict=True
        )
    ]
    require(sum(n for _, n in parts) == sum(totals[-2:]))
    for j, (label, n) in enumerate(parts):
        x = 12 + j * 136
        tone = SOFT if not j else TEAL
        art += rect(x, 325, 128, 55, PAPER if not j else MINT, 4)
        art += txt(x + 11, 344, label, tone, 12, "start", 600) + txt(
            x + 11, 371, n, tone, 23, "start", 700
        )
    return canvas(
        heading, "Counts for each program length. Darker cells contain more examples.", 392, art
    )


def inference(record):
    """Two generation routes and the measured commitment point at each depth."""
    from cahokia.iii.config import ADDRESSES, SLOTS

    paths = record["fork"]["engineering"]["paths"]
    require(ADDRESSES == 40 and SLOTS == 8 and len(paths) == 3)
    heading = "One learned choice before the computation"
    art = title(
        heading, "The model can answer directly or emit a marker that invokes its program writer."
    )

    def card(x, y, label, a, b, active=False):
        fill, tone = (MINT, TEAL) if active else (PAPER, INK)
        return (
            rect(x, y, 192, 96, fill, 6)
            + txt(x + 13, y + 27, label, tone, 15, "start", 650)
            + txt(x + 13, y + 53, a, INK, 13)
            + txt(x + 13, y + 73, b, INK, 13)
        )

    def arrow(x, y, u, v, c):
        require((x == u) != (y == v))
        dx, dy = int(u > x) - int(u < x), int(v > y) - int(v < y)
        return (
            line(x, y, u, v, c, 1.9)
            + line(u, v, u - dx * 7 - dy * 5, v - dy * 7 + dx * 5, c, 1.9)
            + line(u, v, u - dx * 7 + dy * 5, v - dy * 7 - dx * 5, c, 1.9)
        )

    art += card(12, 67, "Prompt", "Tokens, UTC, elapsed", "and availability")
    art += card(254, 67, "Recurrent decoder", "Shared layers predict", "the next token", True)
    art += card(496, 67, "Response", "Generate answer tokens", "and end the turn")
    art += card(
        12, 220, "Program writer", "Choose operations and", "refine literal addresses", True
    )
    art += card(254, 220, "Bounded execution", "Run up to eight integer", "instructions in WASM")
    art += card(496, 220, "Numerical reader", "Use the returned features", "at the marker", True)
    for x in (207, 449):
        art += arrow(x, 115, x + 44, 115, SOFT)
        art += arrow(x, 268, x + 44, 268, TEAL)
    art += line(350, 166, 350, 192, TEAL, 1.9) + line(350, 192, 108, 192, TEAL, 1.9)
    art += arrow(108, 192, 108, 216, TEAL) + arrow(592, 217, 592, 167, TEAL)
    art += txt(228, 185, "Call marker", TEAL, 13, "middle", 600)
    art += txt(471, 104, "Direct", SOFT, 11, "middle", 550)
    art += line(12, 337, 688, 337)
    art += txt(12, 362, "When the writer commits", INK, 15, "start", 650)
    for j, path in enumerate(paths[str(i)] for i in (1, 2, 3)):
        depth = j + 1
        commit = path["commit"]
        require(
            1 <= commit <= depth and path["following"] == depth - commit and path["dispatched"] == 1
        )
        x = 12 + j * 242
        art += txt(x, 389, f"Depth {depth}", INK, 14, "start", 600)
        for i in range(depth):
            selected = i + 1 == commit
            art += rect(x + 64 * i, 402, 58, 29, TEAL if selected else PAPER, 3)
            art += txt(
                x + 64 * i + 29,
                421,
                f"Pass {i + 1}",
                WHITE if selected else SOFT,
                12,
                "middle",
                550,
            )
    art += rect(12, 451, 11, 11, TEAL, 2) + txt(30, 461, "Program committed", SOFT, 12)
    art += txt(
        689, 461, "Only depth three has another shared pass after the call.", SOFT, 12, "end"
    )
    return canvas(
        heading,
        "Rows show the direct route and the optional call. The call commits once on pass one, two or two at depths one, two and three.",
        476,
        art,
    )


def recovery(data):
    """Describe fixed-state variability separately from accumulated optimization differences."""
    rust = typeset.RUST
    heading = "Gradient repeatability on five native training batches"
    art = title(
        heading, "Each pair used one frozen state and compared all 82,051,792 gradient entries."
    )
    probes = data["probes"]
    end = max(p["entries"] for p in probes)
    require(end > 0 and len(probes) == 5)
    for x, label, align in (
        (12, "Update", "start"),
        (113, "Task", "start"),
        (215, "Entries that differed", "start"),
        (578, "Tensors", "end"),
        (688, "Max |Δ|", "end"),
    ):
        art += txt(x, 75, label, SOFT, 12, align, 600)
    for j, pair in enumerate(probes):
        y = 99 + j * 25
        changed = pair["entries"]
        stream = "Text" if not j else "Procedure"
        art += txt(12, y, f"{pair['update']:,}", INK, 14)
        art += txt(113, y, stream, SOFT, 13)
        art += rect(215, y - 11, 236, 11, PAPER, 2)
        if changed:
            art += rect(215, y - 11, 236 * changed / end, 11, TEAL, 2)
        art += txt(500, y, f"{changed:,}", TEAL, 14, "end", 600)
        art += txt(578, y, pair["leaves"], INK, 14, "end")
        largest = f"{pair['maximum']:.2e}" if changed else "0"
        art += txt(688, y, largest, INK, 13, "end")
    art += line(12, 216, 688, 216, LINE)
    art += txt(12, 242, "Loss differences after applying updates", INK, 17, "start", 600)
    art += txt(
        12,
        262,
        "Mean absolute change from the interrupted journal by interval. Each row uses its own scale.",
        SOFT,
        12.5,
    )
    spans = data["intervals"]
    require(len(spans) == 8 and spans[0]["first"] == 52308 and spans[-1]["last"] == 52688)
    for k, (label, stream, color) in enumerate(
        (("Text", "text", TEAL), ("Procedure", "event", rust))
    ):
        y = 342 + k * 75
        values = [s[stream]["mean_absolute"] for s in spans]
        maximum = max(values)
        require(sum(s[stream]["n"] for s in spans) == data["summary"]["streams"][stream]["n"])
        art += txt(12, y - 25, label, color, 14, "start", 600)
        art += txt(12, y - 7, f"{sum(s[stream]['n'] for s in spans)} steps", SOFT, 12)
        art += line(112, y, 688, y, LINE)
        for j, m in enumerate(values):
            x = 149 + j * 72
            h = 44 * m / maximum if maximum else 0
            if h:
                art += rect(x - 22, y - h, 44, h, color, 2)
            art += txt(x, y - h - 5, f"{m:.2g}", INK, 11.5, "middle")
            if k:
                art += txt(x, 436, f"{spans[j]['last']:,}", SOFT, 11, "middle")
    art += txt(12, 436, "Through", SOFT, 11)
    art += txt(
        12,
        462,
        "Intervals cover 50 updates each, with 31 in the last. The 381 positions count once in exposure.",
        SOFT,
        12.5,
    )
    return canvas(
        heading,
        "Measured fixed-state gradient differences, then loss changes over 381 re-executed updates.",
        475,
        art,
    )


def figures():
    d = report.public("material")["data"]
    return {
        "routing": routing(d),
        "recovery": recovery(report.public("recovery")["data"]),
        "capacity": capacity(d),
        "inference": inference(report.public("origin")["data"]),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    for name, svg in figures().items():
        (args.output / f"iii-compositional-{name}.svg").write_text(svg + "\n")


if __name__ == "__main__":
    main()
