"""Render the longitudinal review independently of the matched foundation tables."""

import argparse
from math import ceil

from . import elementary_result, figures, repair_figure, report, tables
from .repair_result import aggregate
from .tables import row, headers, cell, interval

ORDER = (*tables.ARMS, "elementary")
COLUMNS = (*tables.COLUMNS, "Elementary")
TASKS = dict(
    base3="Ordinary",
    names3="Renamed",
    same3="Repeated",
    short2="Two-record",
    deducted="Deducted",
    away="Taken away",
)


def native(arms):
    return figures.chart(
        "From the III foundation to elementary training",
        "The five checkpoints use the same development panel. Elementary training adds further exposure to the correction.",
        [
            (
                f'{name} {v["update"]:,}',
                v["counts"]["total"],
                v["conditions"]["verified"],
            )
            for name, key in zip(
                ("III", "A", "III.1", "Correction", "Stage 1"), ORDER, strict=True
            )
            for v in (arms[key],)
        ],
        "The comparison with the correction is longitudinal. No equal-exposure control followed it into elementary training.",
        category="ELEMENTARY   /   STANDARD DEVELOPMENT",
    )


def paired(x):
    metrics = x["paired"]["corrected"]["rates"]
    values = [
        (name, metrics[key])
        for name, key in (
            ("Required calls", "required/called"),
            ("Supported execution", "required/robust"),
            ("Supported exact", "required/supported_exact"),
            ("Clean direct", "direct/clean"),
            ("False calls", "direct/called"),
            ("Marker supported exact", "marker/supported_exact"),
            ("Verified return", "verified/exact"),
            ("Same-sign swap", "swapped/exact"),
            ("Opposite sign", "opposite/exact"),
        )
    ] + [(name + " pairs", x["focus_delta"][k]) for k, name in TASKS.items()]
    bound = max(
        5,
        5
        * ceil(
            20 * max(abs(n) for _, v in values for n in (*v["interval"], v["delta"]))
        ),
    )
    end = x["training"]["update"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 1000" role="img" aria-labelledby="title desc">',
        f'<title id="title">Change in development results from 28,247 to {end:,}</title>',
        '<desc id="desc">Comparison with the corrected foundation. Points give percentage-point changes, lines show paired 95% intervals, and counts give the number of independent groups with higher or lower scores. More false calls are worse.</desc>',
        '<rect width="1260" height="1000" rx="16" fill="#f6f8fa"/>',
        '<g font-family="-apple-system,BlinkMacSystemFont,DejaVu Sans,sans-serif">',
    ]
    label, line = repair_figure.pens(out)
    label(30, 38, "CAHOKIA    /    III.1     •     ELEMENTARY REVIEW", 15, weight=700)
    label(30, 82, f"How did results change from 28,247 to {end:,}?", 33, weight=750)
    label(
        30,
        120,
        "Each row compares the same requests with the corrected foundation. Intervals resample whole scenarios or fact groups.",
        17,
    )
    label(30, 168, "Outcome", 17, weight=680)
    label(600, 168, "Percentage-point change", 17, weight=680, anchor="middle")
    label(935, 168, "Estimate and 95% interval", 17, weight=680, anchor="middle")
    label(1150, 168, "Group counts", 17, weight=680, anchor="middle")
    label(1150, 192, "Higher / lower / tied", 14, anchor="middle")
    for v in (-bound, 0, bound):
        label(600 + 192 * v / bound, 193, str(v), 15, anchor="middle")
    for i, (name, v) in enumerate(values):
        y = 228 + 47 * i
        if not i % 2:
            out.append(
                f'<rect x="16" y="{y-22}" width="1228" height="45" rx="8" fill="#eaf0f5"/>'
            )
        if i == 9:
            line(20, y - 24, 1240, y - 24, "#8299b0", 1.5)
        label(30, y + 6, name, 16, weight=600)
        label(363, y + 6, f'{v["n"]} groups', 14, "#405a75", 450, "end")
        lo, hi = (100 * z for z in v["interval"])

        def pos(z):
            return 600 + 192 * z / bound

        color = "#175c97" if i < 9 else "#6847b2"
        line(408, y, 792, y, "#cbdae8")
        line(600, y - 23, 600, y + 23, "#94aabe")
        line(pos(lo), y, pos(hi), y, color, 3)
        for z in (lo, hi):
            line(pos(z), y - 5, pos(z), y + 5, color, 1.5)
        out.append(
            f'<circle cx="{pos(v["delta"]*100):.2f}" cy="{y}" r="6" stroke="white" stroke-width="1.5" fill="{color}"/>'
        )
        label(935, y + 6, interval(v, precision=1), 16, color, 650, "middle")
        label(
            1150,
            y + 6,
            cell(v, "gains", "losses", "ties"),
            16,
            weight=600,
            anchor="middle",
        )
    label(
        30,
        943,
        "Higher false-call rates are worse. A higher required-call rate alone does not show that the program produced a supported answer.",
        16,
    )
    label(
        30,
        973,
        "The lower rows require both a clean direct reply and a supported exact computation. One training trajectory per checkpoint.",
        16,
    )
    return repair_figure.finish(out)


def record_outcomes(data):
    out = [
        "### Updating a record",
        "",
        "Each row uses 64 paired scenarios. The first two requests ask for the latest value of the same key. In one, that key changed. In the other, its neighbor changed. Repeating the newly displayed value or the original value cannot solve both. Output equality includes stopping behavior.",
        "",
        "To inspect the program, match the recorded tape digest against the 54 single-instruction combinations of six binary operations and three visible literal addresses for each operand. Every forced dispatch matched one such program. Whenever the model called autonomously, its program matched the forced dispatch. The updated value is at address 2. Ordered operands require both correct addresses in their reference roles.",
        "",
        "This analysis follows the decision. Each interval resamples the same 64 roots. Changes are in percentage points. An increase in duplicated operands or inappropriate multiplication indicates more errors.",
        "",
        *headers(
            "Outcome",
            ["At 28,247", "At 40,783", "Change [95% interval]", "Gained / lost / tied"],
        ),
    ]
    labels = dict(
        repeated="Same direct reply twice",
        latest_both="Repeated new literal",
        original_both="Repeated original value",
        both="Both direct replies clean",
    )
    for member in ("sum", "difference"):
        for k, label in dict(
            called="autonomous call",
            joint="autonomous joint",
            opcode="forced correct opcode",
            multiply="forced multiplication",
            duplicate="forced duplicate",
            updated="forced use of update",
            ordered="forced ordered operands",
            marked="forced joint",
            verified="verified exact",
        ).items():
            labels[member + "_" + k] = member.capitalize() + " · " + label
    if set(labels) != set(data):
        raise ValueError("incomplete record contrasts")
    for key, label in labels.items():
        v = data[key]
        p = v["paired"]
        out.append(
            row(
                label,
                v["before"],
                v["after"],
                interval(p),
                cell(p, "gains", "losses", "ties"),
            )
        )
    return out + [""]


def stopping(arms):
    out = [
        "### Reply format and termination",
        "",
        "Each entry gives replies without a normal turn end, then malformed decimal replies. The first count uses every request, the second only requests with a numerical target. A missing payload has no numerical assessment here. A canonical number can still be incorrect or unterminated.",
        "",
        *headers("Condition · requests / numeric", COLUMNS),
    ]
    for k, label in dict(
        required="Required",
        direct="Direct",
        marker="Supplied marker",
        verified="Verified",
        swapped="Same-sign swap",
        opposite="Opposite sign",
        missing="Missing payload",
    ).items():
        results = []
        sizes = set()
        for name in ORDER:
            w = arms[name]
            trials = w["conditions"][k]
            nums = w["numeric"].get(k, {}).get("all", {})
            sizes.add((trials["n"], nums.get("n", 0)))
            results.append(
                f'{trials["n"]-trials["terminated"]} / {nums.get("malformed","—")}'
            )
        if len(sizes) != 1:
            raise ValueError("different reply counts")
        n, m = next(iter(sizes))
        out.append(row(f"{label} · {n} / {m}", *results))
    return out + [""]


def transitions(x):
    matrix = x["transitions"]["corrected"]
    lines = [
        "## Changes on identical autonomous requests",
        "",
        "Rows show the outcome at the qualified correction. Columns show the outcome after elementary training. Each request appears once. Direct misses exclude false calls. Unsupported includes invalid calls, incorrect values and accidental agreements. Read errors are supported executions without the exact terminated answer. Repeated requests share scenarios.",
        "",
    ]
    for title, states in (
        ("Direct", dict(clean="Clean", miss="Direct miss", false="False call")),
        (
            "Required",
            dict(
                declined="Declined",
                unsupported="Unsupported",
                read_error="Read error",
                joint="Joint exact",
            ),
        ),
    ):
        lines += headers(title + " · before → after", list(states.values()))
        for a, label in states.items():
            lines.append(row(label, *[matrix.get(a + "/" + b, 0) for b in states]))
        lines.append("")
    return lines


def focused(x, before):
    lines = [
        "## Focused operand contrasts",
        "",
        "Each complete pair requires a clean direct reply and a supported exact autonomous answer. The difference is elementary minus the correction at 28,247 in percentage points. The interval uses paired fact groups. Repeated references can require both operands to use the same address.",
        "",
        *headers(
            "Task",
            [
                "Requests",
                "Prior pairs",
                "Stage pairs",
                "Difference [95% interval]",
                "More / fewer / tied groups",
            ],
        ),
    ]
    for key, name in TASKS.items():
        c = x["focus"][key]["counts"]
        diff = x["focus_delta"][key]
        lines.append(
            row(
                name,
                c["n"],
                before["focus"][key]["counts"]["pairs"],
                c["pairs"],
                interval(diff),
                cell(diff, "gains", "losses", "ties"),
            )
        )
    lines += [
        "",
        "All following counts are for the elementary checkpoint. Operand scores count correct addresses among attempted calls. The marker column scores the separate forced dispatch.",
        "",
        *headers(
            "Task",
            [
                "Direct clean / false",
                "Calls / valid",
                "Left / right / duplicates",
                "Supported / joint",
                "Marker joint",
                "Forward / reverse pairs",
                "Perfect groups",
            ],
        ),
    ]
    for key, name in TASKS.items():
        f = x["focus"][key]
        c = f["counts"]
        lines.append(
            row(
                name,
                cell(c, "clean", "false"),
                cell(c, "required_call", "valid"),
                " / ".join(str(c.get(k, 0)) for k in ("left", "right", "duplicate")),
                cell(c, "supported", "joint"),
                c["marker_exact"],
                f'{c.get("forward",0)} / {c["reverse"]}',
                cell(f, "complete", "groups"),
            )
        )
    return lines + [""]


def verdict(x):
    def count(flags):
        return f"{sum(flags.values())}/{len(flags)}"

    lg = x["longitudinal"]
    dec = x["decision"]
    arms = x["standard"]
    out = [
        "## Registered decisions",
        "",
        f'The checkpoint passed {count(lg["criteria"])} [native elementary checks](../../src/cahokia/iii/protocol.py) and {count(dec["official"]["criteria"])} foundation checks. The [companion review](CONFLUENCE.md#correction-decision), including the foundation requirement, passed {count(dec["checks"])} checks.',
        "",
        f'Training reached {x["training"]["total"]:,} of 944,656,384 natural targets ({x["training"]["total"]/944656384:.2%}). The next transition requires at least 30% exposure. No composition promotion was allowed.',
        "",
        *headers(
            "Independent roots",
            ["Hits / 64", "Foundation minimum", "Elementary minimum"],
        ),
    ]
    for k, n in lg["minimum"].items():
        out.append(
            row(
                k.capitalize(),
                arms["primary"][k]["hits"],
                dec["official"]["minimum"].get(k, "—"),
                n,
            )
        )
    out += [
        "",
        "The elementary retention comparisons use the preceding corrected checkpoint. The foundation companion checks use the original III parent. The same development groups stay paired in both analyses.",
        "",
        *headers("Predicate", ["Passed", "Failed"]),
    ]
    for label, flags in (
        ("Elementary", lg["criteria"]),
        ("Foundation", dec["official"]["criteria"]),
        ("Companion", dec["checks"]),
    ):
        out.append(
            row(
                label,
                *[
                    ", ".join(k.replace("_", " ") for k, v in flags.items() if v == s)
                    or "—"
                    for s in (True, False)
                ],
            )
        )
    out += [
        "",
        f'The original three-digit failure subset had {dec["verified_long"]}/264 exact verified returns under the elementary model. The registered minimum was 66.',
        "",
    ]
    return out


def distribution(train):
    natural = train["natural"]
    domains = natural["windows"]["matched"]
    counts = train["counts"]
    out = [
        "## Consumed training material",
        "",
        f'The independently reconstructed elementary prefix contains {counts["natural"]:,} natural targets, bringing the cumulative total to {train["total"]:,}. The packed stream has {natural["remaining"]:,} targets left. Gaps count consecutive targets outside a domain, including runs at either end of the consumed interval. The top five share counts the five largest groups within that domain during elementary training.',
        "",
        *headers(
            "Domain",
            [
                "Stage targets",
                "Share",
                "Documents",
                "Groups",
                "Top five share",
                "Longest gap",
                "Remaining targets",
            ],
        ),
    ]
    for key, part in sorted(domains.items()):
        n = part["targets"]
        out.append(
            row(
                key.capitalize(),
                f"{n:,}",
                f'{n/counts["natural"]:.2%}',
                f'{part["documents"]:,}',
                f'{part["groups"]:,}',
                f'{part["top5"]/n:.2%}',
                f'{part["longest_gap"]:,}',
                f'{natural["windows"]["remaining"][key]["targets"]:,}',
            )
        )
    out += [
        "",
        "### Signed arithmetic exposure",
        "",
        f'The {counts["rows"]:,} procedural presentations include {counts["calls"]:,} programs with writer supervision and {counts["returns"]-counts["calls"]:,} supplied echoes. Echo masks the routing and program labels. All {counts["returns"]:,} returns have numerical supervision. The counts below refer to accepted presentations after filtering. Several presentations can use the same underlying facts.',
        "",
        *headers("Family", ["Operation", "Positive", "Zero", "Negative", "Total"]),
    ]
    names = dict(
        zip(
            "234567",
            ("Add", "Subtract", "Multiply", "Compare", "Minimum", "Maximum"),
            strict=True,
        )
    )
    signs = train["material"]["signs"]
    for prefix in sorted({s.rsplit("/", 1)[0] for s in signs}):
        family, op = prefix.split("/")
        amounts = [
            signs.get(prefix + "/" + s, 0) for s in ("positive", "zero", "negative")
        ]
        out.append(row(family.capitalize(), names[op], *amounts, sum(amounts)))
    out += [
        "",
        "The elementary sampler does not use the matched visible-arithmetic generator. Comparison produces a sign indicator, while minimum and maximum select extrema. Their result frequencies depend on the operation and operand distribution. These counts alone cannot establish a learned shortcut.",
        "",
    ]
    return out


def learning(train):
    before = aggregate("repair-training")
    g = train["gradients"]
    clean = train["zero_selector"]
    components = g["event"]["components"]
    out = [
        "## Optimization on the consumed prefix",
        "",
        "The full journal includes the partial final block. Medians apply to individual updates within each stream. The multiplier scales the full gradient before the optimizer step. Parameter groups share the same unit norm bound.",
        "",
        *headers(
            "Stream", ["Updates clipped", "Norm before", "Norm after", "Multiplier"]
        ),
    ]
    for name, data in (("Correction", before), ("Elementary", train)):
        for stream in ("text", "event"):
            v = data["gradients"][stream]
            out.append(
                row(
                    name + " · " + stream,
                    f'{v["clipped"]:,} / {v["n"]:,}',
                    *[f'{v[k]["median"]:.4f}' for k in ("pre", "post", "multiplier")],
                )
            )
    out += [
        "",
        "Each share averages a group’s fraction of squared gradient norm across updates. Activity counts use all elementary events. The two windows have different material and different event frequencies.",
        "",
        *headers(
            "Group",
            [
                "Correction text",
                "Stage text",
                "Correction event",
                "Stage event",
                "Stage events with nonzero norm",
            ],
        ),
    ]
    for key in sorted(components):
        shares = [
            data["gradients"][stream]["components"][key]["mean_squared_share"]
            for stream in ("text", "event")
            for data in (before, train)
        ]
        out.append(row(key, *[f"{n:.4%}" for n in shares], components[key]["nonzero"]))
    out += [
        "",
        "### Updates with the largest gradients",
        "",
        "Within each stream, rank updates by descending norm and take the largest eighth, rounding the count down. Before and after are the shares of total squared norm in those same updates on either side of clipping. These are gradients before Muon or AdamW. Losses use each stream’s own objective.",
        "",
        *headers(
            "Stream",
            [
                "Upper count",
                "Peak norm",
                "Before",
                "After",
                "Mean loss in upper group",
                "Mean loss elsewhere",
            ],
        ),
    ]
    for arm, data in (
        ("Correction", before["concentration"]["repair"]),
        ("Elementary", train["concentration"]),
    ):
        for stream in ("text", "event"):
            hi, lo = data[stream]["upper"], data[stream]["rest"]
            ratios = [
                sum(hi[k].values()) / (sum(hi[k].values()) + sum(lo[k].values()))
                for k in ("pre", "post")
            ]
            out.append(
                row(
                    arm + " · " + stream,
                    hi["n"],
                    f'{hi["high"]:.3f}',
                    *[f"{n:.2%}" for n in ratios],
                    f'{hi["loss"]:.5f}',
                    f'{lo["loss"]:.5f}',
                )
            )
    terms = train["objective"]
    out += [
        "",
        f'The model received program supervision on {train["writer_batches"]:,} batches and return supervision on {train["reader_batches"]:,}. The selector norm read zero on {clean["batches"]:,} batches with program supervision. Of these, {clean["zero_addresses"]:,} had zero recorded losses for both operands and {clean["live_writer"]:,} retained a nonzero native writer norm. The largest blend norm on these batches was {clean["max_blend"]:.3g}. These measurements have finite precision.',
        "",
        f'The mean event loss of {train["mean_event_loss"]:.6f} comprises routing ({terms["routing"]:.6f}), remaining assistant targets ({terms["reply"]:.6f}), program fields ({terms["fields"]:.6f}) and weighted numerical places ({terms["places"]:.6f}). Gradient cancellation cannot be inferred from these additive loss terms.',
        "",
        "### Relative movement on sampled event updates",
        "",
        "Each entry shows the median update-to-weight ratio and sample count. Each sample divides the norm of the update by the norm of the previous weights. The correction omits ratios with a zero denominator at initialization. The elementary journal measures one event in every 32 on the cumulative event clock. Individual weight matrices represent part of each mechanism.",
        "",
        *headers(
            "Tensor", ["Correction median", "Samples", "Elementary median", "Samples"]
        ),
    ]
    for key, now in sorted(train["relative_event_movement"].items()):
        old = before["relative_event_movement"][key]
        out.append(
            row(
                f"`{key}`",
                f'{old["median"]:.6g}',
                old["n"],
                f'{now["median"]:.6g}',
                now["n"],
            )
        )
    return out + [""]


def render(x):
    prior = aggregate("repair-result")
    arms = dict(
        aggregate("matched")["standard"],
        corrected=prior["standard"],
        elementary=x["standard"],
    )
    opts = dict(columns=COLUMNS, order=ORDER)
    title = f'Elementary review at {x["training"]["update"]:,}'
    text = [
        "# III.1 elementary review",
        "",
        f"{title} on the corrected lineage. The table uses the same 768 scenarios and 168 development documents at depth two as the [earlier reviews](COMPARISON.md). The III parent is at 25,175. Control A, first III.1 and the correction are matched at 28,247. Added exposure, training time and the change of curriculum are confounded in the final column. [Checked aggregates](../figures/iii-confluence-elementary-result.json) · [Training record](ELEMENTARY_RESULTS.md)",
        "",
        "![Five development checkpoints on the same inputs](../figures/iii-confluence-elementary-standard.svg)",
        "",
        *verdict(x),
        "![Paired changes during elementary training](../figures/iii-confluence-elementary-paired.svg)",
        "",
        *tables.native(
            arms,
            x["paired"],
            "Standard development",
            subject="elementary checkpoint",
            **opts,
        ),
        *tables.changes(
            dict(prior["patterns"], elementary=x["patterns"]), "Development", **opts
        ),
        *stopping(arms),
        *transitions(x),
        *record_outcomes(x["records"]),
        *focused(x, prior),
        *tables.language(arms, x["paired"], **opts),
        *distribution(x["training"]),
        *learning(x["training"]),
    ]
    return {
        report.FIGURES.parent / "iii" / "ELEMENTARY_REVIEW.md": "\n".join(text),
        report.FIGURES / "iii-confluence-elementary-standard.svg": native(arms),
        report.FIGURES / "iii-confluence-elementary-paired.svg": paired(x),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    x = aggregate("elementary-result")
    elementary_result.verify(
        x, aggregate("promotion"), aggregate("elementary-progress")
    )
    for path, v in render(x).items():
        if args.write:
            path.write_text(v)
        if path.read_text() != v:
            raise ValueError("changed elementary review tables or chart")
        print(path.name)


if __name__ == "__main__":
    main()
