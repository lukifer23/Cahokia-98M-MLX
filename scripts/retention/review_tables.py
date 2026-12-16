"""Render all six Standard comparisons from the checked aggregates, without a campaign home."""

import argparse
from math import ceil

from scripts.confluence_analysis import tables
from scripts.confluence_analysis.elementary_review import TASKS
from scripts.confluence_analysis.repair_result import aggregate
from scripts.confluence_analysis.tables import interval, cell

from . import development as dev
from .figures import Chart, INK, CONTROL, CALLED, MUTED, RUST, GRID, SUPPLIED
from .trajectory import table

ORDER = (*tables.ARMS, "elementary", "candidate")
COLUMNS = (*tables.COLUMNS, "Old elementary", "Retention")
ARGS = dict(order=ORDER, columns=COLUMNS)
LAST = ORDER[-3:]


def standard_chart(arms):
    c = Chart(
        "STANDARD    /    CORRECTED LINEAGE",
        "What survived elementary training?",
        "All three checkpoints answered identical development requests. Both elementary arms began at the correction.",
        695,
    )
    for j, col in enumerate((SUPPLIED, CONTROL, CALLED)):
        c.legend(
            35 + 300 * j,
            158,
            ("Correction   28,247", "Old elementary   40,783", "Retention   40,783")[j],
            col,
        )
    for j in range(3):
        c.label(897 + j * 100, 206, ("Base", "Old", "Revised")[j], 15, MUTED, 600, "end")
    outcomes = [
        ("Clean direct", 1216, lambda a: a["counts"]["total"]["clean"]),
        ("Supported exact", 1408, lambda a: a["counts"]["total"]["joint"]),
        ("Current records", 128, lambda a: a["counts"]["family"]["records"]["joint"]),
        ("Edited programs", 256, lambda a: a["counts"]["family"]["edit"]["joint"]),
        ("Registers", 256, lambda a: a["counts"]["family"]["register"]["joint"]),
        ("Invariance", 192, lambda a: a["counts"]["family"]["invariance"]["joint"]),
        ("Complete action pairs", 128, lambda a: a["action_pairs"]["complete"]),
    ]
    for k, (label, n, get) in enumerate(outcomes):
        y = 240 + k * 61
        c.label(35, y + 2, label, 17, INK, 640)
        c.label(226, y + 2, "/" + f"{n:,}", 15, MUTED)
        for j, (key, color) in enumerate(zip(LAST, (SUPPLIED, CONTROL, CALLED), strict=True)):
            value = get(arms[key])
            y0 = y - 17 + j * 12
            c.bar(298, y0, 480, 9, GRID, 2)
            c.bar(298, y0, 480 * value / n, 9, color, 2)
            c.label(897 + j * 100, y + 3, f"{value:,}", 18, color, 650, "end")
    return c.finish(
        "Bars run from zero to 100% of the indicated requests. Each value in the last three columns is a count."
    )


def effects(x):
    pair = x["paired"]["elementary"]["rates"]
    records = x["records"]["elementary"]
    rows = [
        ("Clean direct", pair["direct/clean"]),
        ("False calls", pair["direct/called"]),
        ("Required calls", pair["required/called"]),
        ("Supported computation", pair["required/robust"]),
        ("Supported exact", pair["required/supported_exact"]),
        ("Both record replies", records["both"]["paired"]),
        ("Record computations", records["computations"]),
        ("Current sum", records["sum_joint"]["paired"]),
        ("Current difference", records["difference_joint"]["paired"]),
        ("Ordinary pairs", x["focus_delta"]["elementary"]["base3"]),
        ("Renamed pairs", x["focus_delta"]["elementary"]["names3"]),
        ("Verified returns", pair["verified/exact"]),
    ]
    c = Chart(
        "DEVELOPMENT   /   PAIRED EFFECTS",
        "Revised minus old elementary at update 40,783",
        "Points and 95% intervals in percentage points. The right columns count independent roots by direction of change.",
        777,
    )
    bound = max(
        10, 10 * ceil(10 * max(abs(v) for _, p in rows for v in (*p["interval"], p["delta"])))
    )

    def sx(v):
        return 500 + v * 26500 / bound

    for tick in (-bound, -bound / 2, 0, bound / 2, bound):
        x0 = sx(tick / 100)
        c.label(x0, 166, f"{tick:g}", 15, MUTED, 550, "middle")
        c.bar(x0, 179, 1.5, 525, MUTED if not tick else GRID, 0)
    for j, title in enumerate(("Change", "Higher", "Lower", "Tied")):
        c.label(856 + 82 * j, 166, title, 14, MUTED, 650, "end")
    for j, (title, d) in enumerate(rows):
        lo, hi = d["interval"]
        color = CALLED if lo > 0 else RUST if hi < 0 else CONTROL
        y = 198 + j * 44
        c.label(34, y + 5, title, 16, INK, 590)
        c.bar(sx(lo), y - 2, sx(hi) - sx(lo), 4, color, 2)
        c.out.append(f'<circle cx="{sx(d["delta"]):.2f}" cy="{y}" r="5.5" fill="{color}"/>')
        c.label(856, y + 5, f'{100*d["delta"]:+.2f}', 16, color, 620, "end")
        for z, k in enumerate(("gains", "losses", "ties"), 1):
            c.label(856 + 82 * z, y + 5, d[k], 16, INK, 510, "end")
    return c.finish(
        "Higher false calls are worse. Each of 2,000 draws keeps related observations together. These intervals condition on one training run."
    )


def language_chart(x):
    c = Chart(
        "LANGUAGE    /    NATIVE DEPTH TWO",
        "Held-out language after the curriculum change",
        "Left is better. Dots show the mean paired change in bits per byte per document group, with 95% intervals.",
        699,
    )
    c.legend(34, 158, "Revised minus corrected foundation", SUPPLIED)
    c.legend(414, 158, "Revised minus old elementary", CONTROL)
    c.label(1103, 158, "Byte-weighted change", 16, MUTED, 600, "end")
    comparisons = [x["paired"][k]["language"] for k in ("corrected", "elementary")]
    names = ["pooled"] + sorted(set(comparisons[0]) - {"pooled"})
    largest = max(
        abs(t)
        for panel in comparisons
        for r in panel.values()
        for t in (*r["group_mean"]["interval"], r["group_mean"]["delta"])
    )
    scale = ceil(largest * 100) / 100

    def axis(v):
        return 530 + v * 295 / scale

    for t in (-scale, -scale / 2, 0, scale / 2, scale):
        c.label(axis(t), 202, f"{t:+.3f}" if t else "0", 15, MUTED, 550, "middle")
        c.bar(axis(t), 214, 1.5, 410, GRID if t else MUTED, 0)
    for j, (color, label) in enumerate(((SUPPLIED, "vs base"), (CONTROL, "vs old"))):
        c.label(976 + 124 * j, 202, label, 15, color, 650, "end")
    for j, name in enumerate(names):
        y = 239 + 51 * j
        c.label(34, y + 6, name.capitalize(), 16, INK, 640)
        c.label(204, y + 6, comparisons[0][name]["group_mean"]["n"], 15, MUTED, 510, "end")
        for h, color in enumerate((SUPPLIED, CONTROL)):
            r = comparisons[h][name]
            z = r["group_mean"]
            lo, hi = z["interval"]
            yy = y - 8 + 16 * h
            c.bar(axis(lo), yy - 2, axis(hi) - axis(lo), 4, color, 2)
            c.out.append(f'<circle cx="{axis(z["delta"]):.2f}" cy="{yy}" r="5" fill="{color}"/>')
            c.label(976 + 124 * h, y + 5, f'{r["pooled_relative"]:+.3%}', 16, color, 610, "end")
    return c.finish(
        "168 groups across seven domains. The two right columns pool tokens before dividing by bytes. Group sizes differ."
    )


def decisions(x):
    native = x["standard"]["official"]["criteria"]
    stage = x["longitudinal"]["criteria"]
    companion = x["decision"]["checks"]

    def flag(v):
        return "Pass" if v else "Fail"

    lines = [
        "## Historical predicates",
        "",
        "These are the original predicates. Their references and limits remain fixed. The prospective retention targets and safeguards also require separate measurements.",
        "",
    ]
    lines += table(
        ["Native condition", "Foundation", "Elementary"],
        [
            (
                label.replace("_", " "),
                flag(native[label]) if label in native else "—",
                flag(stage[label]) if label in stage else "—",
            )
            for label in sorted(set(native) | set(stage))
        ],
    )
    lines += table(
        ["Companion condition", "Result"],
        [(label.replace("_", " "), flag(v)) for label, v in companion.items()],
    )
    return lines


def transitions(x):
    lines = [
        "## Changes on the same requests",
        "",
        "Rows give the old elementary outcome, columns the revised outcome. Each request appears once. A clean answer is exact and has no tool call. Unsupported includes invalid programs, wrong values and accidental agreement. A read error follows a supported execution. Joint requires supported execution and the exact terminated answer.",
        "",
    ]
    cells = x["transitions"]["elementary"]
    for prefix, keys, labels in [
        ("Direct", ("clean", "miss", "false"), ("Clean", "Direct miss", "False call")),
        (
            "Required",
            ("declined", "unsupported", "read_error", "joint"),
            ("Declined", "Unsupported", "Read error", "Joint"),
        ),
    ]:
        lines += table(
            [prefix + " · old to revised", *labels],
            [
                (label, *(cells.get(k + "/" + other, 0) for other in keys))
                for k, label in zip(keys, labels, strict=True)
            ],
        )
    return lines


def records(x):
    data = x["records"]["elementary"]
    earlier = x["records"]["corrected"]
    lines = [
        "## State binding on 64 independent record roots",
        "",
        "The direct questions ask for the same key when it changed and when its neighbor changed. Repetition compares complete output sequences. Each calculation contrasts the old and revised curricula on the same 64 facts. Intervals are paired percentage points.",
        "",
        "Under supplied dispatch, tape hashes classify single binary instructions over the three visible literals. The table reports the number that could be classified. Updated and duplicate count classified programs. Ordered requires both reference addresses in their semantic roles. An autonomous call must agree with the supplied program.",
        "",
    ]
    labels = {
        "changed": "Changed key clean",
        "other": "Unchanged key clean",
        "both": "Both clean",
        "repeated": "Repeated reply",
        "latest_both": "Repeated newest",
        "original_both": "Repeated original",
    }
    for task in ("sum", "difference"):
        for suffix, title in dict(
            called="called",
            joint="joint",
            classified="classified",
            opcode="right opcode",
            multiply="multiply",
            duplicate="duplicate",
            updated="used revision",
            ordered="ordered operands",
            marked="marker joint",
            verified="verified exact",
        ).items():
            labels[task + "_" + suffix] = task.title() + " · " + title
    if set(labels) | {"computations"} != set(data):
        raise ValueError("incomplete state outcomes")
    lines += table(
        [
            "Outcome",
            "Correction",
            "Old",
            "Revised",
            "Revised − old [95% interval]",
            "Higher / lower / tied",
        ],
        [
            (
                label,
                earlier[k]["before"],
                v["before"],
                v["after"],
                interval(v["paired"]),
                cell(v["paired"], "gains", "losses", "ties"),
            )
            for k, label in labels.items()
            for v in (data[k],)
        ],
    )
    lines += [
        "### Display order and obsolete values",
        "",
        "This post hoc check matches each measured record root to its original scenario digest and decodes the selected literal positions from the program digest. For a sum, the named key changes. For a difference, its neighbor changes. Stale counts any use of the overwritten value. The first and third slots count those two addresses in that order. Exchanged counts reversed reference addresses with the correct opcode. All counts use autonomous programs.",
        "",
    ]
    lines += table(
        [
            "Request",
            "Named key displayed",
            "Called",
            "Classified",
            "First and third",
            "Stale",
            "Exchanged",
            "Joint",
        ],
        [
            (
                mode,
                position,
                *(
                    v[mode + "_" + k]
                    for k in (
                        "calls",
                        "classified",
                        "first_and_update",
                        "stale",
                        "exchanged",
                        "joint",
                    )
                ),
            )
            for mode in ("sum", "difference")
            for position, v in x["layout"].items()
        ],
    )
    lines += [
        "On every current sum the model combined the first and third literals. When the named key appeared first, the first literal was its own obsolete value. When it appeared second, the first literal was the unchanged neighbor. Addition permits this exchanged order. The result is 0/32 versus 32/32 despite 64/64 correct operation choices. A passing aggregate therefore coexists with a positional failure.",
        "",
    ]
    return lines


def focus(x):
    lines = [
        "## Focused contrasts",
        "",
        "Pairs require both members, a clean direct answer and a supported exact computation. Forward and reverse split the pair count by semantic order. The final columns compare whole roots with the previous elementary endpoint. Operand counts use autonomous calls only. A dash means there were no calls. Repeated references legitimately reuse an address. The repeated-reference safeguard scores the computation itself. The same holds for the two held grammar challenges.",
        "",
    ]
    arms = [aggregate("repair-result"), aggregate("elementary-result"), x]
    rows = []
    details = []
    for k, label in TASKS.items():
        corr, old, new = (z["focus"][k]["counts"] for z in arms)
        p = x["focus_delta"]["elementary"][k]
        rows.append(
            (
                label,
                new["n"],
                p["n"],
                corr["pairs"],
                old["pairs"],
                new["pairs"],
                interval(p),
                cell(p, "gains", "losses", "ties"),
            )
        )
        details.append(
            (
                label,
                new["clean"],
                new["false"],
                new["required_call"],
                new["joint"],
                f'{new.get("forward",0)} / {new["reverse"]}',
                cell(new, "left", "right") if new["required_call"] else "—",
                new["duplicate"] if new["required_call"] else "—",
                new["marker_supported"],
            )
        )
    lines += table(
        [
            "Pairs",
            "Requests per route",
            "Roots",
            "Correction",
            "Old",
            "Revised",
            "Change [95% interval]",
            "Higher / lower / tied",
        ],
        rows,
    )
    lines += table(
        [
            "Revised",
            "Clean",
            "False",
            "Called",
            "Joint",
            "Forward / reverse",
            "Left / right",
            "Duplicate",
            "Marker supported",
        ],
        details,
    )
    return lines


def format_errors(arms):
    lines = [
        "### Termination and numerical format",
        "",
        "Cells give unterminated replies and malformed numerical replies. The first uses all requests. The second only uses numerical targets. The unavailable-return control has no numerical target.",
        "",
    ]
    errors = []
    for cond in ("direct", "required", "marker", "verified", "swapped", "opposite", "missing"):
        data = []
        sizes = set()
        for k in ORDER:
            arm = arms[k]
            d = arm["conditions"][cond]
            numeric = arm["numeric"].get(cond, {}).get("all", {})
            sizes.add((d["n"], numeric.get("n", 0)))
            data.append(f'{d["n"]-d["terminated"]} / {numeric.get("malformed","—")}')
        (size,) = sizes
        errors.append((f"{cond} · {size[0]} / {size[1]}", *data))
    return lines + table(["Condition · all / numerical", *COLUMNS], errors)


def render(x):
    arms = dict(dev.references(), candidate=x["standard"])
    patterns = dict(
        aggregate("repair-result")["patterns"],
        elementary=aggregate("elementary-result")["patterns"],
        candidate=x["patterns"],
    )
    body = [
        "# III.1 retention at update 40,783",
        "",
        "The [protocol](RETENTION.md) fixes the evaluation depth at two. Every arm used the same 768 independent Standard scenarios and 168 document groups. The III foundation is at 25,175. Control A, first III.1 and the correction are at 28,247. Only the last two columns compare equal elementary exposure from that correction. Intervals use 2,000 paired root resamples. They describe uncertainty over these tasks under one training trajectory per arm.",
        "",
        f'The candidate checkpoint is `{x["standard"]["checkpoint"]}` and its Standard review is `{x["standard"]["identity"]}`. [Training record](RETENTION_TRAINING.md) · [Checked counts and decisions](../figures/iii-retention-development.json) · [Evaluation methods](EVALUATION.md#matched-curriculum-diagnostics)',
        "",
        "![Corrected foundation and matched elementary arms](../figures/iii-retention-standard.svg)",
        "",
        "![Root-level paired effects against old elementary](../figures/iii-retention-effects.svg)",
        "",
        *decisions(x),
        *transitions(x),
        *records(x),
        *tables.native(
            arms, x["paired"], "Standard development", subject="retention candidate", **ARGS
        ),
        *tables.changes(patterns, "Development", **ARGS),
        *format_errors(arms),
        *focus(x),
        "![Paired document differences and pooled BPB changes](../figures/iii-retention-language.svg)",
        "",
        *tables.language(arms, x["paired"], **ARGS),
        "Rebuild this report and its three figures with `uv run --frozen python -m scripts.retention.review_tables`.",
        "",
    ]
    return {
        dev.FIGURES.parent
        / "iii"
        / "RETENTION_REVIEW.md": "\n".join(body).replace(
            "This post hoc analysis compares", "This analysis compares"
        ),
        dev.FIGURES / "iii-retention-standard.svg": standard_chart(arms),
        dev.FIGURES / "iii-retention-effects.svg": effects(x),
        dev.FIGURES / "iii-retention-language.svg": language_chart(x),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    for path, body in render(dev.verify(dev.publication(dev.NAME))).items():
        if args.write:
            path.write_text(body)
        if path.read_text() != body:
            raise ValueError("different " + path.name)
        print(path.name)


if __name__ == "__main__":
    main()
