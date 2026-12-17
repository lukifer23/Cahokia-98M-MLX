"""Recreate matched diagnostics and transfer tables from count-only release files."""

from argparse import ArgumentParser
from statistics import median

from scripts.confluence_analysis import tables
from scripts.confluence_analysis.repair_result import aggregate
from scripts.confluence_analysis.tables import cell, interval
from . import development as dev, result
from .figures import clocks, widths
from .review_tables import ORDER, COLUMNS, ARGS
from .trajectory import table

TRIAL = ("elementary", "candidate")
NAMES = ("Old", "Revised")


def contrast(label, effect):
    return (label, effect["n"], interval(effect), cell(effect, "gains", "losses", "ties"))


def arithmetic(measured, paired, probes):
    # Three earlier arms, the correction, and the two matched endpoints.
    counts = {a: v["arithmetic"]["counts"] for a, v in measured.items()}
    sections = [("All", "all")] + [
        (f"{i} digits" if i > 1 else "1 digit", f"width/{i}") for i in range(1, 7)
    ]
    for name, code in (("Addition", 2), ("Subtraction", 3)):
        for sign, pretty in (("neg", "negative"), ("zero", "zero"), ("pos", "positive")):
            sections.append((f"{name} · {pretty}", f"op/{code}/{sign}"))
        for l, r in (("neg", "neg"), ("neg", "pos"), ("pos", "neg"), ("pos", "pos")):
            sections.append((f"{name} · inputs {l}/{r}", f"inputs/{code}/{l}/{r}"))
    sections += [
        (k.capitalize(), k)
        for k in ("carry", "borrow", "grow", "shrink", "same", "larger", "smaller", "equal")
    ]
    rows = []
    for label, k in sections:
        series = [counts[a]["autonomous/" + k] for a in ORDER]
        (n,) = {v["n"] for v in series}
        rows.append((label, n, *(v["supported_exact"] for v in series)))
    lines = [
        "## Crossed arithmetic",
        "",
        "The same 64 independent magnitude pairs underlie all 896 requests. The table counts supported exact answers. The rows overlap. Larger, smaller and equal compare absolute input magnitudes in display order. Grow, shrink and same compare the result width to the larger input width.",
        "",
        "![Width and sign by checkpoint](../figures/iii-retention-widths.svg)",
        "",
        *table(["Request", "n", *COLUMNS], rows),
        "The following rows compare the two elementary endpoints. Resampling uses complete magnitude pairs, retaining all presentations within each pair. Deltas use percentage points and 95% intervals. Six widths and two pooled ranges are shown.",
        "",
        *table(
            ["Revised minus old", "Roots", "Change [95% interval]", "Higher / lower / tied"],
            [
                contrast(label, paired["by_width"][k])
                for k, label in [("all", "All"), ("short", "1–4"), ("long", "5–6")]
                + [(w, w) for w in "123456"]
            ],
        ),
    ]
    rows = []
    for a in ORDER:
        z = counts[a]
        auto = z["autonomous/all"]
        rows.append(
            (
                COLUMNS[ORDER.index(a)],
                cell(auto, "calls", "valid"),
                cell(auto, "operation", "operands"),
                cell(auto, "supported", "accidental"),
                cell(auto, "polarity", "magnitude", "width"),
                cell(auto, "terminated", "malformed"),
                z["marker/all"]["supported_exact"],
                z["verified/all"]["exact"],
                z["opposite/all"]["exact"],
                z["return_pair"]["both_exact"],
            )
        )
    lines += [
        "The opposite-sign intervention inverts the verified nonzero answer. Both requires exact answers on both payloads for the same request.",
        "",
        *table(
            [
                "Checkpoint",
                "Calls / valid",
                "Op / operands",
                "Supported / accidental",
                "Sign / magnitude / width",
                "Stopped / malformed",
                "Marker joint",
                "Verified",
                "Inverted / 832",
                "Both / 832",
            ],
            rows,
        ),
    ]
    reader = []
    for w in ("all", *"123456"):
        for key, label in zip(TRIAL, NAMES, strict=True):
            v = probes[key]["numerical"][w]
            reader.append(
                (
                    w.title(),
                    label,
                    v["n"],
                    cell(v, "exact", "canonical", "stopped"),
                    cell(v, "sign", "short", "long"),
                    cell(v, "complete_selection", "exact_wrong_selection"),
                    cell(v, "first_error_role", "first_error_end", "aligned_until_error"),
                )
            )
    return lines + [
        "Verified results use an independent replay of selected sign, decimal places and end states. A wrong selection can still generate a correct string. At the first divergent token, wrong role and early END can overlap. Aligned means every role through that error matched.",
        "",
        *table(
            [
                "Digits",
                "Model",
                "n",
                "Exact / canonical / stopped",
                "Sign / short / long",
                "Full role match / exact despite mismatch",
                "First error · wrong role / early END / aligned",
            ],
            reader,
        ),
    ]


def roles(measured, paired, probes):
    rows = []
    notes = []
    for key, title in (
        ("ordinary", "Ordinary"),
        ("ordinary_renamed", "Renamed"),
        ("deducted", "Deducted"),
        ("deducted_renamed", "Deducted · renamed"),
        ("away", "Away"),
        ("equal", "Two names with equal values"),
        ("repeat", "Repeated reference"),
    ):
        series = [measured[a]["roles"][key] for a in ORDER]
        (n,) = {v["marker"]["counts"]["n"] for v in series}
        rows.append((title, n, *(cell(v, "calls", "joint") for v in series)))
        for name, v in zip(NAMES, series[-2:], strict=True):
            m = v["marker"]["counts"]
            f, r = (v[j]["counts"] for j in ("forward", "reverse"))
            notes.append(
                (
                    title,
                    name,
                    cell(m, "operation", "ordered"),
                    cell(m, "left", "right"),
                    cell(m, "duplicate", "supported_exact"),
                    f'{f["ordered"]}/{f["n"]}',
                    f'{r["ordered"]}/{r["n"]}' if r["n"] else "—",
                )
            )
    depth = []
    for family in ("ordinary", "deducted", "away"):
        for arm, label in zip(TRIAL, NAMES, strict=True):
            v = probes[arm]
            depth.append(
                (
                    family,
                    label,
                    *(
                        cell(v["summary"]["depth"][f"{family}/{n}"], "calls", "joint")
                        for n in (1, 2, 3)
                    ),
                    *(interval(v["depth_effects"][f"{family}/{n}"]) for n in (1, 3)),
                )
            )
    return [
        "## Operand roles and recurrent depth",
        "",
        "Each construction uses 32 independent fact groups. The equal-value set requires distinct addresses. Repeated references require the same address twice. Columns give autonomous calls and supported exact answers.",
        "",
        *table(["Form", "n", *COLUMNS], rows),
        *table(
            ["Revised minus old", "Groups", "Change [95% interval]", "Higher / lower / tied"],
            [contrast(k, p) for k, p in paired["roles"].items()],
        ),
        "With the call marker supplied, compare opcode and role choices separately. The last columns split ordered address matches by input display order. A duplicate can be correct on a repeated reference.",
        "",
        *table(
            [
                "Form",
                "Endpoint",
                "Op / ordered",
                "Left / right",
                "Duplicate / joint",
                "Forward",
                "Reverse",
            ],
            notes,
        ),
        "Depth intervention on eight fixed groups per form, 96 requests at each depth. Each depth column gives calls / joint. Intervals for joint differences use whole groups. Depth two remains the native comparison.",
        "",
        *table(["Form", "Endpoint", "One", "Two", "Three", "One − two", "Three − two"], depth),
    ]


def state(d, probes, held, paired):
    rows = []
    changes = []
    for split in ("development", "transfer"):
        for arm, label in zip(TRIAL, NAMES, strict=True):
            v = probes[arm]["state"][split]
            rows.append(
                (
                    split,
                    label,
                    cell(v, "original_changed", "original_other"),
                    cell(v, "current_changed", "current_other"),
                    cell(v, "both_current", "all_four"),
                    cell(v, "calls", "stopped"),
                    cell(v, "newest", "other_visible"),
                )
            )
        for key, eff in paired["states"][split].items():
            changes.append(contrast(split + " · " + key.replace("_", " "), eff["paired"]))
    layout = []
    for label, v in (
        ("Development · revised", d),
        ("Transfer · old", held["elementary"]),
        ("Transfer · revised", held["candidate"]),
    ):
        for key, scores in v["layout"].items():
            layout.append(
                (
                    label,
                    key,
                    cell(scores, "both", "latest"),
                    cell(scores, "sum_calls", "sum_joint"),
                    cell(scores, "sum_first_and_update", "sum_stale"),
                    cell(scores, "difference_calls", "difference_joint"),
                    scores["difference_stale"],
                )
            )
    return [
        "## Revision and history",
        "",
        "Each additional state panel uses 64 roots with four questions. Changed and other refer to which key was revised. A pair requires both current answers. All four also requires both historical answers. The last columns use all 256 presentations. Newest counts copies of the final value, including correct ones. Wrong visible counts a different displayed value.",
        "",
        *table(
            [
                "Split",
                "Endpoint",
                "Original · changed / other",
                "Current · changed / other",
                "Pair / all four",
                "Calls / stopped",
                "Newest / wrong visible",
            ],
            rows,
        ),
        *table(
            ["Revised minus old", "Roots", "Change [95% interval]", "Higher / lower / tied"],
            changes,
        ),
        "The native record panel uses a different construction. The post hoc split below uses which initial slot was revised for the sum. The difference uses the other revision. Each row covers 32 scenarios. The positions 1 and 3 count that exact order. Stale counts any use of an obsolete input. Only actual calls have operand positions.",
        "",
        *table(
            [
                "Panel",
                "Revised slot",
                "Both direct / newest twice",
                "Sum · calls / joint",
                "Sum · 1 and 3 / stale",
                "Difference · calls / joint",
                "Difference stale",
            ],
            layout,
        ),
    ]


def sensitivity(probes):
    rows = []
    for mode in ("original", "names", "directive", "both", "utc", "elapsed"):
        for arm, label in zip(TRIAL, NAMES, strict=True):
            r = probes[arm]["routing"]
            direct = r["counts"]["all/direct/" + mode]
            call = r["counts"]["all/required/" + mode]
            rows.append(
                (
                    mode,
                    label,
                    cell(direct, "clean", "call"),
                    cell(direct, "other_visible", "other_branch"),
                    cell(call, "call", "joint"),
                    interval(r["paired"][f"direct/{mode}/clean"]) if mode != "original" else "—",
                    interval(r["paired"][f"required/{mode}/joint"]) if mode != "original" else "—",
                )
            )
    distances = []
    for arm, label in zip(TRIAL, NAMES, strict=True):
        for path in ("features", "1", "2"):
            layer = probes[arm]["clock"][path]

            def show(key):
                r = layer[key]
                return f'{r["aliased"]} / {r["minimum"]:.5f} / {r["median"]:.5f}'

            distances.append((label, path, show("boundary"), show("above"), show("missing")))
    return [
        "## Name, instruction and clock interventions",
        "",
        "The direct panel covers 768 requests from 256 roots in four families. The required panel uses 256 computations from the action and record families. Change identifiers to training names, replace the directive, do both, or toggle a clock independently. For wording and names the paired change compares the variant with the original. For clocks, raw counts describe the toggled inputs, while paired effects always compare present minus absent, reversing the comparison on roots that originally had that clock. Wrong branch is a conditional error and can overlap with a wrong visible number.",
        "",
        *table(
            [
                "Variant",
                "Model",
                "Clean / false",
                "Wrong visible / branch",
                "Calls / joint",
                "Clean change",
                "Joint change",
            ],
            rows,
        ),
        "![Temporal transitions and invariance](../figures/iii-retention-clocks.svg)",
        "",
        "These are Euclidean distances on the Standard time roots. Each cell gives the number of exact collisions out of 64, then the minimum and median distance. Inputs are float32. The next two rows use the learned projection at each pass after bfloat16 conversion.",
        "",
        *table(
            ["Endpoint", "Path", "Before vs equal", "Equal vs after", "Equal vs missing"], distances
        ),
    ]


def gradients(probes):
    rows = []
    displacements = []
    for key, label in zip(TRIAL, NAMES, strict=True):
        for kind in ("control", "candidate"):
            panel = [v for v in probes[key]["local"] if v["arm"] == kind]

            def typical(k):
                return f"{median(r[k] for r in panel):.4f}"

            contributions = " / ".join(
                f'{median(v["parts"][p]["projection"] for v in panel):.4f}'
                for p in ("reply", "route", "fields", "places")
            )
            rows.append(
                (
                    label,
                    "Old" if kind == "control" else "Revised",
                    typical("event_norm"),
                    typical("text_norm"),
                    typical("event_text_cosine"),
                    typical("coherence"),
                    contributions,
                    typical("component_residual"),
                )
            )
    old, new = [probes[k]["summary"]["displacement"] for k in TRIAL]
    for key, r in new.items():
        v = old[key]
        if v["parameters"] != r["parameters"] or v["initial"] != r["initial"]:
            raise ValueError("different displacement origin")

        def pair(field):
            return f"{v[field]:.5g} / {r[field]:.5g}"

        displacements.append(
            (key, f'{r["parameters"]:,}', f'{r["initial"]:.5g}', pair("change"), pair("relative"))
        )
    return [
        "## Objective contributions at fixed weights",
        "",
        "At each endpoint replay both sets of event inputs at the first and last event of each depth, paired with the nearest natural batch at that depth. No parameter update. Each entry is a median of six measurements. The text batch is fixed within an event comparison.",
        "",
        "Coherence is the norm of the combined gradient divided by the sum of component norms. A projection is the component’s inner product with the combined gradient divided by the squared combined norm. Components may oppose each other. Medians need not add to one. Residual compares the separately accumulated component sum with the full gradient, relative to its norm.",
        "",
        *table(
            [
                "Weights",
                "Inputs",
                "Event norm",
                "Text norm",
                "Cosine",
                "Coherence",
                "Reply / route / fields / places",
                "Residual",
            ],
            rows,
        ),
        "The displacement is the Euclidean norm of the endpoint minus the corrected foundation, relative to the original norm in the last column. This measures net training movement across 12,536 updates. All pairs give old then revised. The remaining-width projection is separate from the rest of the reader.",
        "",
        *table(["Group", "Parameters", "Initial norm", "Change", "Relative change"], displacements),
    ]


def natural(held, paired):
    depths = []
    cuts = []
    repeat = []
    for arm, label in zip(TRIAL, NAMES, strict=True):
        x = held[arm]
        for domain in ("pooled", "python"):
            for depth in "123":
                data = x["depths"][depth]
                y = data["paired"][domain]
                bpb = data["language"][domain]["bpb"]
                depths.append(
                    (
                        label,
                        domain,
                        depth,
                        f"{bpb:.6f}",
                        interval(y["group_mean"], 1, 5),
                        cell(y, "better", "worse"),
                    )
                )
            c = x["completion"][domain]
            cuts.append(
                (
                    label,
                    domain,
                    c["groups"],
                    c["counts"]["n"],
                    cell(c["counts"], "first", "four", "full"),
                    f'{c["mean_prefix"]:.3f}',
                    c["counts"]["controls"],
                )
            )
    for domain in ("pooled", "python"):
        for label, key, arm in (
            ("Reference", "reference", "elementary"),
            ("Old", "generated", "elementary"),
            ("Revised", "generated", "candidate"),
        ):
            r = held[arm]["repetition"][domain + "/" + key]
            repeat.append(
                (
                    domain,
                    label,
                    r["n"],
                    cell(r, "turn", "controls"),
                    cell(r, "triple_1", "triple_2", "triple_3", "triple_4"),
                )
            )
    changes = []
    for domain in ("pooled", "python"):
        for key in ("first", "four", "full", "controls"):
            changes.append(contrast(domain + " · " + key, paired[domain][key]))
    return [
        "## Natural text and Python",
        "",
        "The same 168 development document groups support all depths. The Python subset has 24. The table shows pooled BPB and changes in the equally weighted group mean relative to pass two of the same checkpoint. Lower BPB is better. The [six-way report](RETENTION_REVIEW.md#natural-text-at-depth-two) covers every domain at the native depth.",
        "",
        *table(
            [
                "Endpoint",
                "Domain",
                "Depth",
                "BPB",
                "Group difference [95% interval]",
                "Better / worse",
            ],
            depths,
        ),
        "The [registered continuation protocol](TRANSFER.md) uses deterministic greedy generation for 16 tokens. Cuts can overlap in the same group. One group had no eligible cut. The match columns require a consecutive exact prefix of the stated length. Controls count continuations containing at least one special token. No generated code was executed.",
        "",
        *table(
            [
                "Endpoint",
                "Domain",
                "Groups",
                "Cuts",
                "First / four / full",
                "Mean prefix",
                "Controls",
            ],
            cuts,
        ),
        *table(
            ["Revised minus old", "Groups", "Group change [95% interval]", "Higher / lower / tied"],
            changes,
        ),
        "The first cut in each eligible group measures tripled consecutive spans of one through four tokens. A sequence can count in several columns. The reference uses the same locations. Turn measures the presence of a turn terminator in a fixed-length continuation.",
        "",
        *table(["Domain", "Source", "Groups", "Turn / controls", "Repeated 1 / 2 / 3 / 4"], repeat),
    ]


RECORDS = {
    "base": "Changed key",
    "edit": "Unchanged key",
    "sum": "Current sum",
    "difference": "Signed difference",
}


def robustness(x):
    from .figures import Chart, CALLED, CONTROL, RUST, INK, MUTED, GRID

    chart = Chart(
        "ELEMENTARY RETENTION    /    RECORDS",
        "A display swap reverses every current-sum success",
        "Each bar covers 64 matched roots. Only the order of the two initial facts changes. The revision and question stay fixed.",
        642,
    )
    columns = [
        ("Both orders", CALLED),
        ("Original only", CONTROL),
        ("Swapped only", RUST),
        ("Neither", "#d1dce7"),
    ]
    for i, (tag, color) in enumerate(columns):
        xpos = 32 + 180 * i
        chart.bar(xpos, 145, 14, 14, color)
        chart.label(xpos + 21, 158, tag, 16, color if i < 3 else MUTED, 600)
    for i, (tag, color) in enumerate(columns):
        chart.label(
            875 + 73 * i,
            197,
            ("Both", "Orig.", "Swap", "Miss")[i],
            15,
            MUTED if i == 3 else color,
            650,
            "end",
        )
    for j, (key, label) in enumerate(RECORDS.items()):
        y = 222 + 94 * j
        chart.label(32, y + 24, label, 17, INK, 600)
        chart.bar(30, y - 17, 1075, 1, GRID)
        for i, (arm, name) in enumerate(zip(("control", "candidate"), NAMES, strict=True)):
            c = x["followup"][arm]["summary"]["display"][key]
            stats = [c[z] for z in ("both", "original_only", "swapped_only")]
            stats.append(64 - sum(stats))
            top = y + 32 * i
            chart.label(190, top + 10, name, 16, MUTED, 550)
            start = 275
            for n, (value, (_, color)) in enumerate(zip(stats, columns, strict=True)):
                chart.bar(start, top - 5, 8.4 * value, 18, color, 0)
                chart.label(875 + 73 * n, top + 10, value, 16, INK, 600, "end")
                start += 8.4 * value
    return chart.finish(
        "Direct responses must be clean. Calculations require supported execution and the exact terminated answer. Post hoc diagnostic."
    )


def followup(x):
    rows, paired, clocks, counts, errors = [], [], [], [], []
    for k, label in RECORDS.items():
        paired.append(contrast(label, x["contrasts"]["both"][k]))
        for arm, name in zip(("control", "candidate"), NAMES, strict=True):
            a = x["followup"][arm]["summary"]["display"][k]
            rows.append(
                (
                    label,
                    name,
                    cell(a, "original", "swapped", "both"),
                    a["identical"],
                    cell(a, "called", "swapped_call"),
                    a["same_tape"],
                    a["fixed_slots"],
                    cell(a, "stale", "swapped_stale"),
                )
            )
    for arm, name in zip(("control", "candidate"), NAMES, strict=True):
        item = x["followup"][arm]
        for k, s in item["summary"]["scores"].items():
            clocks.append(
                (
                    name,
                    k.split("_")[0],
                    s["minimum"],
                    s["median"],
                    s["maximum"],
                    f'{s["positive"]} / {s["zero"]} / {s["n"]-s["positive"]-s["zero"]}',
                )
            )
        a = item["summary"]["time"]
        counts.append(
            (
                name,
                cell(a, "crosses", "correct_direction"),
                a["missing_preferred"],
                cell(a, "changed_first", "changed_missing"),
            )
        )
        e = item["numerical"]
        for k, n in e["errors"].items():
            w, digit, token, role = k.split("/")
            errors.append((name, w, digit.replace("_", " "), token, role, n))
    labels = x["followup"]["candidate"]["material"]["labels"]
    return [
        "## Holding the query fixed",
        "",
        "This [post hoc follow-up](RETENTION_CONTRASTS.md) uses the two matched endpoints. Each display experiment has 64 independent roots. Reversing the two original facts preserves the correct scalar, operation, names, question, clock and revision. Both requires a clean answer or a supported exact computation on both orders of that same root. The analysis did not enter any gate.",
        "",
        "![Current sum, signed difference and retrieval under display reversal](../figures/iii-retention-order.svg)",
        "",
        "Identical counts matching outputs, including mistakes. Same program requires a call in both orders with the same tape. Fixed positions counts the ordered pair of addresses 1 and 3 on both calls. Stale means that the first instruction used an obsolete literal.",
        "",
        *table(
            [
                "Request",
                "Endpoint",
                "Original / swapped / both",
                "Identical",
                "Calls",
                "Same program",
                "Fixed positions",
                "Stale",
            ],
            rows,
        ),
        *table(
            [
                "Both orders · revised minus old",
                "Roots",
                "Change [95% interval]",
                "Higher / lower / tied",
            ],
            paired,
        ),
        "A constant paired observation gives a degenerate interval. In particular, neither model answered a current sum correctly in both orders on any of the 64 roots. The original 32 successes and the 32 successes after reversal are disjoint for the revised model.",
        "",
        f'All 20,048 accepted training presentations were regenerated and checked against the journal. None matched a reversed prompt digest. For two initial facts and an unnamed current sum, {labels["unnamed/2/1/3"]} teacher programs used positions 1 and 3, and {labels["unnamed/2/3/2"]} used 3 and 2. Position 3 was always a revision. Correct choices depended on which name changed. Multiple teacher choices were present, although the revised model always chose 1 and 3 in this evaluation.',
        "",
        "### First-token clock scores",
        "",
        "Each cell covers 64 time roots with fixed text. Boundary measures the shift from before to equal in the score of the equal answer’s first token minus the before answer’s first token. After measures the same contrast from equal to after. Missing measures the shift from equal to missing in the missing answer’s score relative to the higher of the two present scores. The full decoder retained its unrestricted vocabulary.",
        "",
        *table(["Endpoint", "Shift", "Min", "Median", "Max", "Positive / zero / negative"], clocks),
        "Crossing requires a strictly negative score contrast before and a strictly positive contrast at equality. Sustained also requires a strictly positive contrast after the threshold. Missing preferred compares just the three answer tokens. The last column tests the actual first output token.",
        "",
        *table(
            [
                "Endpoint",
                "Crossing / sustained",
                "Missing preferred",
                "First token changed · boundary / missing",
            ],
            counts,
        ),
        "### First error on verified crossed arithmetic",
        "",
        "These rows partition every failed verified return in the 896 requests. The first digit is the most significant. A correct role means the selected decimal place matched the reference when a different token was emitted.",
        f'At least one reply diverged on {x["followup"]["control"]["numerical"]["roots"]}/64 independent magnitude pairs for the old model and {x["followup"]["candidate"]["numerical"]["roots"]}/64 for the revised model.',
        "",
        *table(
            ["Endpoint", "Width", "First divergence", "Emitted type", "Selected role", "Count"],
            errors,
        ),
    ]


def render(d, probes, held, x):
    matched = x["comparisons"]
    earlier = aggregate("probes")
    foundation = aggregate("repair-probes")
    if earlier["challenge"] != foundation["study"]["crossed"] or any(
        q["scope"]["crossed"] != earlier["challenge"] for q in probes.values()
    ):
        raise ValueError("unmatched historical arithmetic")
    measured = dict(
        earlier["arms"],
        corrected=foundation["arm"],
        **{key: m["summary"] for key, m in probes.items()},
    )
    historical = aggregate("transfer")["arms"]
    all_transfer = dict(historical, **held)

    def field(k):
        return {a: all_transfer[a][k] for a in ORDER}

    pairs = {k: v["results"] for k, v in held["candidate"]["paired"].items()}
    pairs["elementary"] = matched["transfer"]
    lines = [
        "# Elementary retention · matched diagnostic panels",
        "",
        "[Protocol](RETENTION.md) · [Training](RETENTION_TRAINING.md) · [Standard review](RETENTION_REVIEW.md) · [Decision and limitations](RETENTION_RESULTS.md)",
        "",
        "Only the last two checkpoints have equal exposure from the same corrected foundation. III is the original 25,175 reference. Control A, first III.1 and the correction are at 28,247. Old elementary and retention are at 40,783. The paired intervals use 2,000 resamples of independent roots. Changes in rates use percentage points. No examples from the protected final tier enter this report.",
        "",
        *arithmetic(measured, matched["probe"], probes),
        *roles(measured, matched["probe"], probes),
        *state(d, probes, held, matched["probe"]),
        *followup(x),
        *sensitivity(probes),
        *natural(held, matched["completion"]),
        *gradients(probes),
        *tables.native(
            field("standard"),
            pairs,
            "Independent procedural transfer",
            subject="retention candidate",
            **ARGS,
        ),
        *tables.changes(field("patterns"), "Transfer", **ARGS),
        "Regenerate the tables and both figures with `uv run --frozen python -m scripts.retention.comparison --write`.",
        "",
    ]
    return {
        dev.FIGURES.parent
        / "iii"
        / "RETENTION_PANELS.md": "\n".join(lines).replace(
            "This post hoc analysis compares", "This analysis compares"
        ),
        dev.FIGURES / "iii-retention-widths.svg": widths(measured),
        dev.FIGURES / "iii-retention-clocks.svg": clocks(d),
        dev.FIGURES / "iii-retention-order.svg": robustness(x),
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    inputs = result.inputs()
    x = result.verify(dev.publication(result.NAME), *inputs)
    for path, content in render(*inputs, x).items():
        if args.write:
            path.write_text(content)
        if path.read_text() != content:
            raise ValueError("different " + path.name)
        print(path.name)


if __name__ == "__main__":
    main()
