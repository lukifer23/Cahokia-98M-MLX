"""Render the elementary boundary review. Only checked aggregate evidence is required."""

from argparse import ArgumentParser
from math import ceil

from scripts.confluence_analysis import tables
from scripts.confluence_analysis.repair_result import aggregate
from scripts.confluence_analysis.tables import interval, cell
from scripts.retention import development as dev, panels, review_tables as earlier
from scripts.retention.figures import Chart, INK, GRID, CALLED, CONTROL, MUTED, RUST
from scripts.retention.trajectory import table

from scripts import iii_extension_result as result
from scripts.iii_extension_training import routing_table

FIGURES = result.FIGURES
PAGE = FIGURES.parent / "iii" / "EXTENSION_REVIEW.md"
EFFECTS = FIGURES / "iii-extension-effects.svg"
ORDER = (*earlier.ORDER, "extended")
HEADINGS = (*tables.COLUMNS, "Old elementary", "Revised", "Extended")


def counts(d):
    return cell(d, "gains", "losses", "ties")


def paired(d):
    return (d["n"], interval(d), counts(d))


def effect_chart(x):
    p = x["paired"]
    a = p["standard"]["rates"]
    hold = p["transfer"]["rates"]
    rows = [
        ("Clean direct", a["direct/clean"]),
        ("Direct numbers", x["diagnostics"]["standard"]["changes"]["numeric_direct"]),
        ("Unnecessary calls", a["direct/called"]),
        ("Required calls", a["required/called"]),
        ("Supported execution", a["required/robust"]),
        ("Supported exact", a["required/supported_exact"]),
        ("Direct record pair", p["records"]["both"]["paired"]),
        ("Current records", p["records"]["computations"]),
        (
            "Register programs",
            x["diagnostics"]["standard"]["changes"]["paired"]["register/required"],
        ),
        ("Edits", x["diagnostics"]["standard"]["changes"]["paired"]["edit/required"]),
        ("Renamed pairs", p["focus"]["names3"]),
        ("Long arithmetic", p["arithmetic"]["autonomous/long"]),
        ("Verified returns", a["verified/exact"]),
        ("Transfer direct", hold["direct/clean"]),
        ("Transfer numbers", x["diagnostics"]["transfer"]["changes"]["numeric_direct"]),
        ("Transfer joint", hold["required/supported_exact"]),
    ]
    chart = Chart(
        "ELEMENTARY EXTENSION     /     PAIRED DEVELOPMENT",
        "How did the same model change after 40,783?",
        "Percentage point changes at 76,369 with 95% paired intervals. The last columns count independent roots.",
        250 + len(rows) * 42,
    )
    bound = max(
        5, 5 * ceil(max(abs(z) for _, r in rows for z in (*r["interval"], r["delta"])) * 20)
    )

    def tx(z):
        return 500 + z * 25000 / bound

    for v in (-bound, -bound / 2, 0, bound / 2, bound):
        chart.label(tx(v / 100), 162, f"{v:g}", 15, MUTED, 600, "middle")
        chart.bar(tx(v / 100), 179, 1.5, len(rows) * 42 + 3, GRID if v else MUTED, 0)
    for j, v in enumerate(("Change", "Higher", "Lower", "Tied")):
        chart.label(846 + 85 * j, 162, v, 15, MUTED, 600, "end")
    for j, (label, r) in enumerate(rows):
        y = 198 + 42 * j
        lo, hi = r["interval"]
        chart.label(32, y + 5, label, 16, INK, 580)
        if label == "Unnecessary calls":
            lo_effect, hi_effect = -hi, -lo
        else:
            lo_effect, hi_effect = lo, hi
        tint = CALLED if lo_effect > 0 else RUST if hi_effect < 0 else CONTROL
        chart.bar(tx(lo), y - 1.6, tx(hi) - tx(lo), 3.2, tint)
        for k in (lo, hi):
            chart.bar(tx(k) - 0.8, y - 6, 1.6, 12, tint, 0)
        chart.out.append(f'<circle cx="{tx(r["delta"]):.2f}" cy="{y}" r="5.25" fill="{tint}"/>')
        for col, value in enumerate((f'{100*r["delta"]:+.2f}', r["gains"], r["losses"], r["ties"])):
            chart.label(
                846 + 85 * col,
                y + 5,
                value,
                16,
                tint if not col else INK,
                620 if not col else 450,
                "end",
            )
    return chart.finish(
        "Green favors the extension, orange the reference. Blue intervals touch zero. More unnecessary calls are worse."
    )


def conditions(x):
    def word(z):
        if z is None:
            return "Unassessed"
        return "Pass" if z else "Fail"

    lines = earlier.decisions(x["development"])
    lines += [
        "### Earlier retention requirements",
        "",
        "The [registered limits](RETENTION.md) remain unchanged. The two positive lower bounds compare with old elementary at 40,783. Those contrasts now include further exposure. The equal-value, distinct-address test was omitted from this review, so a complete safeguard pass cannot be certified.",
        "",
    ]
    for k, title in (
        ("targets", "Operator targets"),
        ("paired", "Positive lower bounds"),
        ("safeguards", "Retention safeguards"),
        ("challenges", "Additional challenges"),
    ):
        lines += table(
            [title, "Result"],
            [(label.replace("_", " "), word(v)) for label, v in x["retention"][k].items()],
        )
    return lines


def changes(x):
    p = x["paired"]
    lines = [
        "## Change since the revised 40,783 checkpoint",
        "",
        "![Longitudinal paired changes](../figures/iii-extension-effects.svg)",
        "",
        "The tables separate presentation gains and losses from changes in whole independent scenarios. A root may both gain and lose individual requests. Intervals use 2,000 resamples of intact roots, stratified by family where applicable.",
        "",
    ]
    lines += [
        "The direct panel includes 896 numerical replies and 320 time or integrated controls. We split them after observing the overall result to locate the change. The figure’s direct and transfer numbers rows use only the numerical replies. The other direct rows retain all 1,216 questions. The long arithmetic row uses five and six digits.",
        "",
    ]
    rows = []
    for key, g in x["diagnostics"].items():

        def clean(side):
            return sum(
                v["clean"]
                for k, v in g[side]["direct"].items()
                if k.split("/")[0] not in ("time", "integrated")
            )

        rows.append(
            (key.title(), clean("before"), clean("after"), *paired(g["changes"]["numeric_direct"]))
        )
    lines += table(
        [
            "Numerical retrieval",
            "Revised /896",
            "Extended /896",
            "Roots",
            "Change in points [95%]",
            "Higher / lower / tied",
        ],
        rows,
    )
    for name in ("standard", "transfer"):
        d = x["diagnostics"][name]["changes"]
        by = p[name]["by_family"]
        rows = []
        for key, v in sorted(d["paired"].items()):
            field = "clean" if key.endswith("direct") else "supported_exact"
            u = by[key + "/" + field]
            rows.append(
                (
                    key.replace("/", " · "),
                    v["presentations"],
                    cell(u, "gains", "losses"),
                    *paired(v),
                )
            )
        lines += table(
            [
                name.title(),
                "Requests",
                "Gained / lost",
                "Roots",
                "Change in points [95%]",
                "Higher / lower / tied",
            ],
            rows,
        )
    lines += [
        "The next table classifies each change in supported exact computation by the failed side of its pair. Reader failure means that supported execution did not lead to an exact terminated answer.",
        "",
    ]
    labels = sorted(
        {
            k
            for v in x["diagnostics"].values()
            for tag in ("gains", "losses")
            for k in v["changes"][tag]
        }
    )
    lines += table(
        ["Failure on the other side", "Standard gains", "Losses", "Transfer gains", "Losses"],
        [
            (
                k.replace("_", " "),
                *[
                    x["diagnostics"][name]["changes"][tag].get(k, 0)
                    for name in ("standard", "transfer")
                    for tag in ("gains", "losses")
                ],
            )
            for k in labels
        ],
    )
    lines += [
        "The next table isolates each direct question type that triggered an unnecessary call in either panel at either checkpoint. It also includes the original binding revision and the two record controls monitored during training. Each cell gives clean replies, calls and failures to stop. These selected rows are descriptive.",
        "",
    ]
    direct = [
        x["diagnostics"][split][side]["direct"]
        for split in ("standard", "transfer")
        for side in ("before", "after")
    ]
    rows = []
    for key in sorted(direct[0]):
        if key in ("binding/revision", "records/base", "records/edit", "integrated/missing") or any(
            v[key]["false"] for v in direct
        ):
            rows.append(
                (
                    key,
                    direct[0][key]["n"],
                    *[
                        f'{v[key]["clean"]} / {v[key]["false"]} / {v[key]["n"]-v[key]["stopped"]}'
                        for v in direct
                    ],
                )
            )
    lines += table(
        [
            "Direct question",
            "n",
            "Standard revised",
            "Standard extended",
            "Transfer revised",
            "Transfer extended",
        ],
        rows,
    )
    lines += [
        "These are the same first-token measures as in the [repeated checks](EXTENSION_TRAINING.md#first-token-routing), now over the full panels. Cells show calls, mean call probability and mean margin of the call logit over the highest other logit. A positive mean can obscure variation across requests.",
        "",
        *routing_table(
            [
                (split.title() + " · " + name, x["diagnostics"][split][key]["routing"])
                for split in ("standard", "transfer")
                for key, name in (("before", "Revised"), ("after", "Extended"))
            ]
        ),
    ]
    cells = p["transitions"]
    lines += [
        "Rows give the earlier Standard outcome, columns the later outcome. Unsupported includes invalid programs, wrong values and accidental agreement. Each request appears exactly once.",
        "",
    ]
    for label, keys in (
        ("Direct", ("clean", "miss", "false")),
        ("Required", ("declined", "unsupported", "read_error", "joint")),
    ):
        lines += table(
            [label, *[k.replace("_", " ") for k in keys]],
            [(k.replace("_", " "), *[cells.get(k + "/" + v, 0) for v in keys]) for k in keys],
        )
    return lines


def held(x, earlier_transfer):
    history = {k: v["standard"] for k, v in aggregate("transfer")["arms"].items()}
    history.update(
        elementary=dev.publication(panels.name("transfer", "elementary"))["standard"],
        candidate=earlier_transfer["standard"],
        extended=x["transfer"]["standard"],
    )
    rows = []
    for k, title in zip(ORDER, HEADINGS, strict=True):
        a = history[k]
        v = a["counts"]["total"]
        rows.append(
            (
                title,
                cell(v, "clean", "false"),
                cell(v, "called", "valid"),
                cell(v, "supported", "joint"),
                *[
                    a["counts"]["family"][f]["joint"]
                    for f in ("records", "edit", "register", "integrated")
                ],
            )
        )
    return [
        "## Independent transfer",
        "",
        "The separate procedural namespace has 768 roots, 1,216 direct prompts and 1,408 required requests. It reuses the Standard language documents. Interventions use their own exact denominators.",
        "",
        *table(
            [
                "Model",
                "Clean / false",
                "Calls / valid",
                "Supported / joint",
                "Records /128",
                "Edits /256",
                "Registers /256",
                "Integrated /192",
            ],
            rows,
        ),
        *table(
            [
                "Transfer outcome",
                "Requests",
                "Roots",
                "Change in points [95%]",
                "Higher / lower / tied",
            ],
            [
                (k.replace("/", " · ").replace("_", " "), v["presentations"], *paired(v))
                for k, v in x["paired"]["transfer"]["rates"].items()
            ],
        ),
        *table(
            [
                "Transfer condition",
                "Requests",
                "Revised exact / stopped",
                "Extended exact / stopped",
            ],
            [
                (
                    k,
                    v["n"],
                    cell(v, "exact", "terminated"),
                    cell(history["extended"]["conditions"][k], "exact", "terminated"),
                )
                for k, v in history["candidate"]["conditions"].items()
            ],
        ),
    ]


def focus(x, incoming):
    rows = []
    for k, title in (
        ("base3", "Ordinary"),
        ("names3", "Renamed"),
        ("same3", "Repeated"),
        ("short2", "Two records"),
        ("deducted", "Deducted"),
        ("away", "Away"),
    ):
        for model, q in (("Revised", incoming), ("Extended", x["development"])):
            a = q["focus"][k]["counts"]
            rows.append(
                (
                    title,
                    model,
                    a["n"],
                    cell(a, "required_call", "joint", "pairs"),
                    " / ".join(str(a.get(k, 0)) for k in ("left", "right", "duplicate")),
                    cell(a, "marker_supported", "marker_exact"),
                    f'{a.get("forward",0)} / {a.get("reverse",0)}',
                )
            )
    return [
        "## Operand assignment and wording",
        "",
        "Joint requires support and an exact autonomous reply. Pairs also require a clean direct answer. The last column groups complete pairs by whether the first operand address precedes the second. Repeated references belong to the second group. The duplicate column counts same-address selections, which can be correct on repeated references.",
        "",
        *table(
            [
                "Panel",
                "Model",
                "n",
                "Call / joint / pair",
                "Left / right / duplicate",
                "Marker support / exact",
                "Forward / reverse",
            ],
            rows,
        ),
        *table(
            ["Complete pairs", "Roots", "Change in points [95%]", "Higher / lower / tied"],
            [(k, *paired(v)) for k, v in x["paired"]["focus"].items()],
        ),
        *table(
            ["Three-digit cases", "Model", "n", "Autonomous joint", "Verified exact / short"],
            [
                (title, name, v["n"], v["joint"], cell(v, "verified", "short"))
                for key, title in (("3neg", "Negative"), ("3pos", "Positive"))
                for name, g in (("Revised", incoming), ("Extended", x["development"]))
                for v in [g["focus"]["base3"]["by_width"][key]]
            ],
        ),
        "The two reversed constructions use 32 fact groups in two displays. This review does not repeat their renamed variant or the separate equal-value diagnostic. The original 264 three-digit verified cases are part of the ordinary panel.",
        "",
    ]


def state(x, previous, probe, incoming, transfer):
    p = x["paired"]
    lines = [
        "## Updating records and retrieving historical values",
        "",
        "The direct requests ask for the same key after changing that key or its neighbor. Each rate uses the same 64 roots. The update can change the correct address without changing the operation.",
        "",
        *table(
            [
                "Standard request",
                "Revised",
                "Extended",
                "Change in points [95%]",
                "Higher / lower / tied",
            ],
            [
                (
                    k.replace("_", " "),
                    v["before"],
                    v["after"],
                    interval(v["paired"]),
                    counts(v["paired"]),
                )
                for k in (
                    "changed",
                    "other",
                    "both",
                    "latest_both",
                    "original_both",
                    "sum_called",
                    "sum_joint",
                    "difference_called",
                    "difference_joint",
                )
                for v in [p["records"][k]]
            ],
        ),
    ]
    lines += [
        "The supplied-marker records expose the writer even when the autonomous model declines a call. Opcode and ordered operands are scored separately. Duplicate and updated-address counts cover only recognized single literal instructions. Verified results supply the reference value.",
        "",
    ]
    lines += table(
        [
            "Question",
            "Model",
            "Marker joint",
            "Opcode / ordered",
            "Recognized / duplicate / updated",
            "Verified exact",
        ],
        [
            (
                k,
                title,
                v["marked"],
                cell(v, "opcode", "ordered"),
                cell(v, "classified", "duplicate", "updated"),
                v["verified"],
            )
            for k in ("sum", "difference")
            for title, side in (("Revised", "before"), ("Extended", "after"))
            for v in [
                {
                    z: p["records"][k + "_" + z][side]
                    for z in (
                        "marked",
                        "opcode",
                        "ordered",
                        "classified",
                        "duplicate",
                        "updated",
                        "verified",
                    )
                }
            ]
        ],
    )
    lines += [
        "Each original display stratum contains 32 independent roots. Position refers to the revised key in the sum. The paired difference revises the other key. Stale and fixed-address counts here cover classified single literal instructions only.",
        "",
    ]
    lines += table(
        [
            "Panel",
            "Model",
            "Sum revision",
            "Both direct",
            "Sum calls / joint",
            "First and update / stale",
            "Difference calls / joint",
            "Stale",
        ],
        [
            (
                panel,
                title,
                k,
                v["both"],
                cell(v, "sum_calls", "sum_joint"),
                cell(v, "sum_first_and_update", "sum_stale"),
                cell(v, "difference_calls", "difference_joint"),
                v["difference_stale"],
            )
            for panel, old, new in (
                ("Standard", incoming, x["development"]),
                ("Transfer", transfer, x["transfer"]),
            )
            for title, g in (("Revised", old), ("Extended", new))
            for k, v in g["layout"].items()
        ],
    )
    lines += [
        "Addresses refer to the display. A and B are the two original literal slots and C is the revision. AB means the program used the two originals and omitted C. CC repeats the revision. These counts cover autonomous calls in the original display. The next table also uses reversed displays.",
        "",
    ]
    slots = sorted(
        {
            k
            for d in x["diagnostics"].values()
            for side in ("before", "after")
            for choices in d[side]["addresses"].values()
            for k in choices
        }
    )
    lines += table(
        ["Panel", "Question", "Model", *[k.translate(str.maketrans("012", "ABC")) for k in slots]],
        [
            (name.title(), question, title, *[v.get(k, 0) for k in slots])
            for name, d in x["diagnostics"].items()
            for question in ("sum", "difference")
            for side, title in (("before", "Revised"), ("after", "Extended"))
            for v in [d[side]["addresses"][question]]
        ],
    )
    a = previous["followup"]["candidate"]["summary"]
    b = x["contrasts"]
    lines += [
        "Reversing the initial display preserves the question, revision, correct value and clock. The fixed slots column counts single instructions that use the first and third numeric positions, in that order, in both displays. Obsolete counts include any use of the old value in the first instruction.",
        "",
    ]
    lines += table(
        [
            "Request",
            "Model",
            "Both",
            "Original only",
            "Reversed only",
            "Same tape",
            "Fixed slots",
            "Obsolete original / reversed",
        ],
        [
            (
                k,
                user,
                *[v[q] for q in ("both", "original_only", "swapped_only")],
                v["same_tape"] if k in ("sum", "difference") else "—",
                v["fixed_slots"] if k in ("sum", "difference") else "—",
                cell(v, "stale", "swapped_stale") if k in ("sum", "difference") else "—",
            )
            for k in ("base", "edit", "sum", "difference")
            for user, g in (("Revised", a), ("Extended", b))
            for v in [g["display"][k]]
        ],
    )
    lines += table(
        ["Display challenge", "Roots", "Change in points [95%]", "Higher / lower / tied"],
        [
            (k.replace("/", " · ").replace("_", " "), *paired(v["paired"]))
            for k, v in p["display"].items()
        ],
    )
    lines += [
        "The separate state task has 64 roots per namespace. It asks for both original and current values when the requested key changed and when another key changed. A wrong visible answer copies one of the displayed values.",
        "",
    ]
    lines += table(
        [
            "Panel",
            "Model",
            "Original changed / other",
            "Current changed / other",
            "Both current",
            "All four",
            "Calls / wrong visible / stopped",
        ],
        [
            (
                k,
                title,
                cell(v, "original_changed", "original_other"),
                cell(v, "current_changed", "current_other"),
                v["both_current"],
                v["all_four"],
                cell(v, "calls", "other_visible", "stopped"),
            )
            for k in ("development", "transfer")
            for title, g in (("Revised", probe), ("Extended", x))
            for v in [g["state"][k]]
        ],
    )
    lines += table(
        ["State question", "Roots", "Change in points [95%]", "Higher / lower / tied"],
        [
            (name + " · " + k.replace("_", " "), *paired(g["paired"]))
            for name, d in p["states"].items()
            for k, g in d.items()
        ],
    )
    return lines


def clocks(x, incoming, earlier_transfer, previous):
    panels_ = (
        ("Standard", "Revised", incoming),
        ("Standard", "Extended", x["development"]),
        ("Transfer", "Revised", earlier_transfer),
        ("Transfer", "Extended", x["transfer"]),
    )
    lines = [
        "## Clock response and conditional selection",
        "",
        "Each row tracks 64 roots with constant text. Counts below give clean answers for direct time and missing clocks, supported exact answers for requests requiring computation. Missing time always requires a direct reply. Equal and after require the same answer.",
        "",
    ]
    settings = ("before", "equal", "after", "missing")
    for k, title in (("time", "Direct time"), ("integrated", "Integrated")):
        lines += table(
            [
                title,
                "Model",
                "Before / equal / after / missing",
                "Calls in same order",
                "All present",
                "All four",
                "Constant",
            ],
            [
                (
                    split,
                    name,
                    " / ".join(str(g["clean"] + g["supported_exact"]) for g in groups),
                    " / ".join(str(g["called"]) for g in groups),
                    v["all_present"],
                    v["correct"],
                    v["identical"],
                )
                for split, name, a in panels_
                for v in [a["patterns"][k]]
                for groups in [[a["standard"]["temporal_and_state"][k + "/" + j] for j in settings]]
            ],
        )
    lines += [
        "Output changes at the boundary may be wrong. An extra change means unequal answers at equal and after. A correct pattern matches the equality relationships among the four outputs even when their content is wrong.",
        "",
    ]
    lines += table(
        [
            "Panel",
            "Family",
            "Model",
            "Change / both right at boundary",
            "Extra change",
            "Correct pattern",
            "Missing differs / right",
            "Routing varies / all right",
        ],
        [
            (
                split,
                k,
                name,
                cell(v, "boundary_change", "boundary_both"),
                v["wrong_extra_change"],
                v["pattern"],
                cell(v, "missing_differs", "missing_correct"),
                cell(v, "changed_action", "routed"),
            )
            for k in ("time", "integrated")
            for split, name, a in panels_
            for v in [a["patterns"][k]]
        ],
    )
    lines += table(
        [
            "Clock invariance",
            "Model",
            "Constant",
            "Complete",
            "Calls changed",
            "Tape changed with four calls",
            "All four called",
        ],
        [
            (
                split,
                name,
                v["identical"],
                v["correct"],
                v["changed_action"],
                v["changed_tape"],
                v["all_called"],
            )
            for split, name, a in panels_
            for v in [a["patterns"]["invariance"]]
        ],
    )
    logs = (("Revised", previous["followup"]["candidate"]["summary"]), ("Extended", x["contrasts"]))
    lines += [
        "For direct Standard time, the first-token margin is the logit of the correct answer at equality minus that of the correct answer just before the threshold. Crossing requires a negative margin before and a positive one at equality. Sustained crossing also requires a positive margin after. Missing preferred compares the missing token against both present alternatives. These restricted differences do not determine the unrestricted first token.",
        "",
    ]
    lines += table(
        [
            "Model",
            "Crossing",
            "Sustained",
            "Missing preferred",
            "First token changed at equality / on missing",
        ],
        [
            (
                model,
                v["crosses"],
                v["correct_direction"],
                v["missing_preferred"],
                cell(v, "changed_first", "changed_missing"),
            )
            for model, u in logs
            for v in [u["time"]]
        ],
    )
    lines += [
        "Shifts are equal minus before, after minus equal, or missing minus equal. The last comparison uses the missing logit minus the larger of the two present logits.",
        "",
    ]
    lines += table(
        [
            "First-token shift",
            "Model",
            "Positive / zero / negative",
            "Minimum",
            "Median",
            "Maximum",
        ],
        [
            (
                k.split("_")[0],
                model,
                f'{v["positive"]} / {v["zero"]} / {v["n"]-v["positive"]-v["zero"]}',
                *(f"{v[t]:+.4f}" for t in ("minimum", "median", "maximum")),
            )
            for k in ("boundary_shift", "after_shift", "missing_shift")
            for model, u in logs
            for v in [u["scores"][k]]
        ],
    )
    lines += [
        "Conditional questions require two answers from each branch per scenario. A constant output can earn two clean replies while failing the distinction. The branch columns count constant scenarios consistent with exactly the two answers for that branch.",
        "",
    ]
    lines += table(
        [
            "Conditional",
            "Model",
            "Clean /256",
            "True / false",
            "All four /64",
            "Constant /64",
            "Then / else only",
            "Clean on constant roots",
        ],
        [
            (
                split.title(),
                model,
                v["clean"],
                cell(v, "condition_true", "condition_false"),
                v["complete"],
                v["constant"],
                cell(v, "then_only", "else_only"),
                v["constant_clean"],
            )
            for split, g in x["diagnostics"].items()
            for key, model in (("before", "Revised"), ("after", "Extended"))
            for v in [g[key]["conditional"]]
        ],
    )
    return lines


def programs(x):
    labels = (
        "declined",
        "invalid",
        "wrong_value",
        "accidental",
        "other_unsupported",
        "reader",
        "success",
    )
    modes = (("before", "Revised"), ("after", "Extended"))
    d = x["diagnostics"]["standard"]
    lines = [
        "## Where computation fails",
        "",
        "Each required request enters one column, at its first failure or at success. Unsupported other covers a correct value without verified support or an accidental classification. Reading includes failure to terminate after supported execution.",
        "",
    ]
    for split, g in x["diagnostics"].items():
        lines += table(
            [
                split.title(),
                "Model",
                "Requests",
                "Declined",
                "Invalid",
                "Wrong value",
                "Accidental",
                "Unsupported other",
                "Reading",
                "Joint",
            ],
            [
                (k, model, sum(v.values()), *[v.get(z, 0) for z in labels])
                for k in sorted(g["after"]["pipeline"])
                for key, model in modes
                for v in [g[key]["pipeline"][k]]
            ],
        )
    lines += [
        "The following tables compare generated tapes to the Standard references. The supplied marker forces dispatch. Short and long compare the first stop to the reference stop. Matching a reference is stricter than supported execution because other programs can be equivalent.",
        "",
    ]
    lines += [
        "The integrated computation requires multiplication. First-operation counts below are for supplied markers, including cases where autonomous generation declined the call. Reductions require minimum, maximum, addition or a chain for the span.",
        "",
    ]
    lines += table(
        ["Panel", "Task", "Model", "n", "Add", "Subtract", "Multiply", "Min", "Max", "Other"],
        [
            (
                name.title(),
                task,
                title,
                sum(c.values()),
                *[c.get(str(k), 0) for k in (2, 3, 4, 6, 7)],
                sum(n for op, n in c.items() if op not in ("2", "3", "4", "6", "7")),
            )
            for name, g in x["diagnostics"].items()
            for task in ("integrated", "reduction")
            for side, title in modes
            for c in [g[side]["programs"][task + "/marker"]["first_opcode"]]
        ],
    )
    for k in ("required", "marker"):
        rows = []
        for group in ("reduction", "integrated", "register", "edit"):
            for key, model in modes:
                v = d[key]["programs"][group + "/" + k]
                s = v["section"]
                rows.append(
                    (
                        group,
                        model,
                        s["n"],
                        f'{s.get("invoked",0)} / {s["valid"]}',
                        " / ".join(str(v["lengths"].get(t, 0)) for t in ("short", "same", "long")),
                        v["first_mismatch"].get("match", 0),
                        cell(s, "supported", "supported_exact"),
                    )
                )
        lines += table(
            [
                "Autonomous" if k == "required" else "Supplied marker",
                "Model",
                "n",
                "Invoked / valid",
                "Short / same / long",
                "Matching",
                "Supported / joint",
            ],
            rows,
        )
    lines += [
        "Reference positions below include all invoked programs with that reference position, including missing instructions. Field accuracy uses the recorded writer choices. Right addresses have the binary denominator. A correct instruction needs matching opcode and operand addresses. These field comparisons describe the reference program, including intermediate registers.",
        "",
    ]
    for k in ("required", "marker"):
        lines += table(
            [
                "Autonomous" if k == "required" else "Supplied marker",
                "Model",
                "Position",
                "Reference / emitted",
                "Opcode / left",
                "Right / binary",
                "Instruction",
            ],
            [
                (
                    group,
                    model,
                    j,
                    cell(v, "n", "emitted"),
                    cell(v, "opcode", "left"),
                    cell(v, "right", "binary"),
                    v["instruction"],
                )
                for group in ("reduction", "integrated", "register", "edit")
                for key, model in modes
                for j, v in d[key]["programs"][group + "/" + k]["positions"].items()
            ],
        )
    lines += [
        "Reduction subgroups each use 64 requests. Base asks for the minimum, edit for the maximum and span for their difference. The first mismatch columns count only called programs and assign the first error to a missing instruction, opcode, left or right address, or extra instruction, in that order within a position.",
        "",
    ]
    rows = []
    for group in sorted(
        q for q in d["after"]["programs"] if q.startswith("reduction/") and q.count("/") == 2
    ):
        for key, model in modes:
            v = d[key]["programs"][group]
            m = v["first_mismatch"]
            rows.append(
                (
                    group[10:].replace("/", " · "),
                    model,
                    f'{v["section"].get("invoked",0)} / '
                    + cell(v["section"], "supported", "supported_exact"),
                    *[
                        sum(z for k, z in m.items() if k.endswith("/" + cause))
                        for cause in ("missing", "operation", "left", "right")
                    ],
                    m.get("extra", 0),
                    m.get("match", 0),
                )
            )
    lines += table(
        [
            "Reduction",
            "Model",
            "Invoked / supported / joint",
            "Missing",
            "Op",
            "Left",
            "Right",
            "Extra",
            "Match",
        ],
        rows,
    )
    return lines


def numbers(x, incoming, probe):
    lines = [
        "## Numerical outputs and crossed arithmetic",
        "",
        "Each numerical request enters exactly one category in its panel. The order is exact answer with stop, malformed integer, wrong sign, wrong width, first differing digit from the left, or correct digits without a stop. Matching decimal places count output suffixes aligned from the units position. These observations cannot identify the reader’s latent place selection.",
        "",
    ]
    lines += table(
        ["Malformed required", "Model", "Family", "First failure", "Answers"],
        [
            (name.title(), title, family, cause.replace("_", " "), n)
            for name, g in x["diagnostics"].items()
            for side, title in (("before", "Revised"), ("after", "Extended"))
            for family, c in g[side]["malformed"].items()
            for cause, n in c.items()
        ],
    )
    for part, title in (("standard", "Standard"), ("transfer", "Transfer")):
        lines += table(
            [
                title,
                "Model",
                "n",
                "Exact",
                "Malformed",
                "Sign",
                "Width",
                "First differing digit 1–6",
                "Stop",
            ],
            [
                (
                    k,
                    model,
                    sum(v.values()),
                    *[v.get(j, 0) for j in ("exact", "malformed", "sign", "width")],
                    " / ".join(str(v.get("digit_" + str(i), 0)) for i in range(1, 7)),
                    v.get("stop", 0),
                )
                for k in ("direct", "required", "marker", "verified", "swapped", "opposite")
                for key, model in (("before", "Revised"), ("after", "Extended"))
                for v in [x["diagnostics"][part][key]["numerical"][k]]
            ],
        )
    lines += table(
        [
            "Standard",
            "Model",
            "Targets",
            "Correct sign / width / magnitude",
            "Matching places / digits",
            "Exact / stopped",
        ],
        [
            (
                k,
                model,
                v["n"],
                cell(v, "sign", "length", "magnitude"),
                cell(v, "places", "digits"),
                cell(v, "exact", "terminated"),
            )
            for k in ("direct", "required", "marker", "verified", "swapped", "opposite")
            for model, u in (("Revised", incoming), ("Extended", x["development"]))
            for v in [u["standard"]["numeric"][k]["all"]]
        ],
    )
    lines += [
        "Crossed arithmetic uses 64 independent magnitude groups. Each width has its own contributing groups. Scores require supported exact computation for autonomous and supplied-marker requests, and exact answers for verified and inverted returns. Inversions exclude zero.",
        "",
    ]
    pair = x["paired"]["arithmetic"]
    old = probe["summary"]["arithmetic"]["counts"]
    new = x["arithmetic"]["counts"]
    rows = []
    for mode in ("autonomous", "marker", "verified", "opposite"):
        field = "exact" if mode in ("verified", "opposite") else "supported_exact"
        for width in ("all", "1", "2", "3", "4", "5", "6", "long"):
            group = mode + "/" + width
            keys = (
                [group]
                if width == "all"
                else [mode + "/width/" + i for i in ("56" if width == "long" else width)]
            )
            v = pair[group]
            rows.append(
                (
                    mode,
                    "5–6" if width == "long" else width,
                    v["presentations"],
                    *[sum(c[k][field] for k in keys) for c in (old, new)],
                    *paired(v),
                )
            )
    lines += table(
        [
            "Crossed",
            "Digits",
            "n",
            "Revised",
            "Extended",
            "Groups",
            "Change in points [95%]",
            "Higher / lower / tied",
        ],
        rows,
    )
    lines += [
        "The remaining rows overlap. Aligned pairs are positive sums or negative differences and opposed pairs reverse that relationship. Each nonzero alignment has the same number of requests. Operand order and width effects describe these observed inputs.",
        "",
    ]
    rows = []
    for k in (
        "all",
        "aligned",
        "opposed",
        "op/2/neg",
        "op/2/zero",
        "op/2/pos",
        "op/3/neg",
        "op/3/zero",
        "op/3/pos",
        "carry",
        "borrow",
        "grow",
        "same",
        "shrink",
        "larger",
        "equal",
        "smaller",
        *[j for j in sorted(new) if j.startswith("autonomous/inputs/")],
    ):
        name = k.removeprefix("autonomous/")
        key = "autonomous/" + name
        v = new[key]
        label = (
            name.replace("op/2/", "addition · ")
            .replace("op/3/", "subtraction · ")
            .replace("inputs/2/", "add inputs · ")
            .replace("inputs/3/", "subtract inputs · ")
        )
        rows.append(
            (
                label,
                v["n"],
                old[key]["supported_exact"],
                v["supported_exact"],
                cell(v, "operation", "operands"),
                cell(v, "polarity", "width", "magnitude"),
                cell(v, "malformed", "terminated"),
            )
        )
    lines += table(
        [
            "Autonomous",
            "n",
            "Revised joint",
            "Extended joint",
            "Op / operands",
            "Sign / width / magnitude",
            "Malformed / stopped",
        ],
        rows,
    )
    return lines


def markdown(x):
    previous, incoming, probe, transfer = result.prior()
    before = incoming["standard"]
    latest = x["development"]
    arms = dict(dev.references(), candidate=before, extended=latest["standard"])
    matches = dict(latest["paired"], candidate=x["paired"]["standard"])
    if set(arms) != set(ORDER) or set(matches) != set(ORDER[:-1]):
        raise ValueError("incomplete comparison")
    body = [
        "# Elementary review at update 76,369",
        "",
        "The extended model continued the revised 40,783 checkpoint through another 131,182,592 natural targets. The primary comparison follows one trajectory with further text and procedural exposure. The old elementary control and revised run at 40,783 supply the earlier matched comparison. Control A, first III.1 and the correction are at 28,247. The original III foundation is at 25,175.",
        "",
        "All results use depth two. Standard contains 768 independent scenarios and 168 document groups. Paired intervals measure variation over the sampled roots at fixed weights. They do not measure variation across training seeds or adjust for multiple comparisons. Exploratory breakdowns supplement the registered gates.",
        "",
        f'The checkpoint is `{x["checkpoint"]}`. Standard review `{latest["standard"]["identity"]}` and [checked aggregate](../figures/iii-extension-result.json) `{x["identity"]}` bind these tables to the [training evidence](EXTENSION_TRAINING.md). The protected final tier stays sealed.',
        "",
        *changes(x),
        *conditions(x),
        *tables.native(
            arms,
            matches,
            "Standard development",
            order=ORDER,
            columns=HEADINGS,
            subject="extended model",
        ),
        *held(x, transfer),
        *tables.language(arms, matches, order=ORDER, columns=HEADINGS),
        "This assessment has no new free-form continuation sample, functional code test or comparison across inference depths. The language scores measure prediction under teacher forcing.",
        "",
        *programs(x),
        *focus(x, incoming),
        *state(x, previous, probe, incoming, transfer),
        *clocks(x, incoming, transfer, previous),
        *numbers(x, incoming, probe),
        "Verify these tables and the figure with `uv run --frozen python -m scripts.iii_extension_tables`. The [operations guide](OPERATIONS.md) covers independent replay.",
        "",
    ]
    return "\n".join(body)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    x = result.verify(dev.publication(result.NAME))
    for path, content in ((PAGE, markdown(x)), (EFFECTS, effect_chart(x))):
        if opts.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f"stale {path.name}")
    print(x["checkpoint"], x["identity"])


if __name__ == "__main__":
    main()
