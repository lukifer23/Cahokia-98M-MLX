"""Render the descriptive tables from public aggregates without any private records."""

import argparse
from . import repair_result as result, report

ARMS = ("parent", "control", "confluence", "corrected")
COLUMNS = ("III", "Control A", "III.1", "Correction")
DEST = report.FIGURES.parent / "iii" / "COMPARISON.md"


def row(*parts):
    return "| " + " | ".join(str(x) for x in parts) + " |"


def headers(name, labels=COLUMNS):
    return [row(name, *labels), row("---", *["---:"] * len(labels))]


def cell(v, *keys):
    return " / ".join(str(v[k]) for k in keys)


def interval(r, factor=100, precision=2):
    mean, lo, hi = (f"{v*factor:+.{precision}f}" for v in (r["delta"], *r["interval"]))
    return f"{mean} [{lo}, {hi}]"


def native(arms, pairs, title, *, order=ARMS, columns=COLUMNS, subject="correction"):
    lines = ["## " + title, ""]

    def table(name, measures):
        lines.extend(headers(name, columns))
        for label, metric in measures:
            lines.append(row(label, *(metric(arms[k]) for k in order)))
        lines.append("")

    lines.append(
        "The autonomous rows contain 1,408 required requests and 1,216 direct requests. Joint success requires a supported execution and the exact terminated answer on the same request. A correct answer can also follow an accidental numerical match. The supported count measures execution alone.\n"
    )
    table(
        "Autonomous outcome",
        [
            (
                "Required calls / valid",
                lambda a: cell(a["counts"]["total"], "called", "valid"),
            ),
            (
                "Declined, exact / wrong",
                lambda a: cell(
                    a["counts"]["total"], "declined_exact", "declined_wrong"
                ),
            ),
            (
                "Wrong value / accidental / untested",
                lambda a: cell(
                    a["counts"]["total"], "wrong_value", "accidental", "untested"
                ),
            ),
            (
                "Supported / joint",
                lambda a: cell(a["counts"]["total"], "supported", "joint"),
            ),
            (
                "Any exact required / failed to stop",
                lambda a: row_reply(a["conditions"]["required"]),
            ),
            (
                "Clean direct / false calls / other misses",
                lambda a: cell(a["counts"]["total"], "clean", "false", "miss"),
            ),
            ("Complete action pairs / 128", lambda a: a["action_pairs"]["complete"]),
            ("Both pairs complete / 64", lambda a: a["action_pairs"]["both"]),
        ],
    )
    lines.extend(
        [
            "The next table scores the first emitted instruction against its reference. A matching tape is stricter than supported execution. Counts use all invocations, including invalid programs. The supplied marker forces a dispatch on each required request.\n"
        ]
    )
    for condition, title2 in (
        ("required", "Autonomous"),
        ("marker", "Supplied marker"),
    ):
        table(
            title2,
            [
                (
                    "Invoked / invalid",
                    lambda a: cell(a["conditions"][condition], "invoked", "invalid"),
                ),
                (
                    "Opcode / left / right correct",
                    lambda a: cell(
                        a["conditions"][condition], "opcode", "left", "right"
                    ),
                ),
                (
                    "Both operands / whole instruction",
                    lambda a: cell(
                        a["conditions"][condition], "operands", "instruction"
                    ),
                ),
                (
                    "Matching tape / supported / joint",
                    lambda a: cell(
                        a["conditions"][condition],
                        "full_tape",
                        "supported",
                        "supported_exact",
                    ),
                ),
                (
                    "Accidental / wrong read after support",
                    lambda a: cell(
                        a["conditions"][condition], "accidental", "wrong_read"
                    ),
                ),
            ],
        )
    sections = arms["parent"]["counts"]["family"]
    for measure, desc, fields in [
        ("direct", "Clean / false calls", ("clean", "false")),
        ("required", "Called / supported / joint", ("called", "supported", "joint")),
    ]:
        table(
            desc,
            [
                (
                    f"{k.title()} · {v[measure]}",
                    lambda a, k=k: cell(a["counts"]["family"][k], *fields),
                )
                for k, v in sections.items()
                if v.get(measure)
            ],
        )
    times = arms["parent"]["temporal_and_state"]
    table(
        "Clock and record variants · 64 each",
        [
            (
                k.replace("/", " · ").capitalize(),
                lambda a, k=k: cell(
                    a["temporal_and_state"][k], "clean", "called", "supported_exact"
                ),
            )
            for k in sorted(times)
        ],
    )
    lines.extend(
        [
            "Each clock or record cell gives clean direct answers, calls and supported exact computations. A zero in an inapplicable column follows from the request type. Before, equal, after and missing use the same 64 roots.\n"
        ]
    )
    table(
        "Exact / failed to stop",
        [
            (
                label + " · " + str(arms["parent"]["conditions"][k]["n"]),
                lambda a, k=k: row_reply(a["conditions"][k]),
            )
            for k, label in [
                ("verified", "Verified payload"),
                ("swapped", "Same-sign swap"),
                ("opposite", "Opposite sign"),
                ("missing", "Missing payload"),
            ]
        ],
    )
    lines.append(
        "For verified payloads, the next table gives correct sign, correct length, correct magnitude, exact terminated replies and malformed numbers in that order. Counts are grouped by the requested value.\n"
    )
    numbers = arms["parent"]["numeric"]["verified"]
    table(
        "Sign / length / magnitude / exact / malformed",
        [
            (
                f"{label} · {numbers[k]['n']}",
                lambda a, k=k: cell(
                    a["numeric"]["verified"][k],
                    "sign",
                    "length",
                    "magnitude",
                    "exact",
                    "malformed",
                ),
            )
            for k, label in [
                ("all", "All"),
                ("positive", "Positive"),
                ("negative", "Negative"),
                ("zero", "Zero"),
            ]
            + [
                (str(w), str(w) + " digit" + ("s" if w > 1 else ""))
                for w in range(1, 7)
            ]
            if k in numbers
        ],
    )
    lines.append(
        "Root scores require every specified member of a scenario to pass its criterion. The same root can contribute several presentations to the request tables above.\n"
    )
    table(
        "Passing roots / 64",
        [
            (k.replace("_", " ").capitalize(), lambda a, k=k: a["primary"][k]["hits"])
            for k in sorted(arms["parent"]["primary"])
        ],
    )
    lines.extend(
        [
            "### " + title + " paired effects",
            "",
            f"Each cell gives the {subject} minus the named reference in percentage points, with the 95% paired interval. The second row for each measure gives groups with higher, lower and tied counts. Higher false calls are worse. Whole scenarios are sampled within family.\n",
        ]
    )
    lines.extend(headers("Change, then higher / lower / tied", columns[:-1]))
    for key, label in [
        ("required/called", "Required calls"),
        ("required/robust", "Supported"),
        ("required/supported_exact", "Joint"),
        ("direct/clean", "Clean direct"),
        ("direct/called", "False calls"),
        ("marker/robust", "Marker supported"),
        ("marker/supported_exact", "Marker joint"),
        ("verified/exact", "Verified"),
        ("swapped/exact", "Same-sign swap"),
        ("opposite/exact", "Opposite sign"),
    ]:
        stats = [pairs[k]["rates"][key] for k in order[:-1]]
        lines.append(row(label, *(interval(v) for v in stats)))
        lines.append(
            row(
                f"{stats[0]['n']} groups",
                *(cell(v, "gains", "losses", "ties") for v in stats),
            )
        )
    lines.append("")
    return lines


def row_reply(v):
    return f"{v['exact']} / {v['n']-v['terminated']}"


def language(arms, pairs, *, order=ARMS, columns=COLUMNS):
    out = [
        "## Natural text at depth two",
        "",
        "All checkpoints used the same 209,164 labels in 168 development groups, with 24 groups per domain. Each pooled score is the ratio of the summed negative log likelihood in bits to the summed byte count. Lower bits per byte are better.\n",
        *headers("Bits per byte", columns),
    ]
    for k in sorted(arms["parent"]["language"]):
        out.append(
            row(k.title(), *(f'{arms[arm]["language"][k]["bpb"]:.6f}' for arm in order))
        )
    out.extend(
        [
            "",
            "The first row per domain shows relative pooled change in percent. The second gives the absolute BPB change averaged over groups and its paired 95% interval. The last gives counts of improved, worse and tied groups. These estimates use different weighting.\n",
            *headers(columns[-1] + " vs reference", columns[:-1]),
        ]
    )
    for k in sorted(arms["parent"]["language"]):
        stats = [pairs[arm]["language"][k] for arm in order[:-1]]
        out.append(row(k.title(), *(f'{v["pooled_relative"]:+.3%}' for v in stats)))
        out.append(row("Group mean", *(interval(v["group_mean"], 1, 4) for v in stats)))
        out.append(
            row(
                "Better / worse / tied",
                *(cell(v, "improved", "worse", "ties") for v in stats),
            )
        )
    return out + [""]


def focused(base, prior, observed):
    groups = [
        ("base3", "Ordinary"),
        ("names3", "Renamed"),
        ("same3", "Repeated"),
        ("short2", "Two records"),
        ("deducted", "Deducted"),
        ("away", "Taken away"),
    ]
    lines = [
        "## Focused comparison",
        "",
        "A complete pair requires clean direct retrieval and a supported exact computation on the associated facts. A repeated reference can require the same address twice. The III baseline lacks complete-pair observations for the two later wording variants. Direct answers shared by several computations receive their corresponding pair weights. The 36 ordinary presentations within a fact group stay together for uncertainty estimates.",
        "",
        *headers("Complete pairs"),
    ]
    comparisons = (prior["control_focus"], base["focus"], observed["focus"])
    for k, name in groups:
        native = base["native_focus"].get(k)
        n = observed["focus"][k]["counts"]["n"]
        lines.append(
            row(
                f"{name} · {n}",
                native["pairs"] if native else "—",
                *(r[k]["counts"]["pairs"] for r in comparisons),
            )
        )
    lines.extend(
        [
            "",
            "For the correction, the columns give counts over the same presentations. The marker supplies the dispatch decision. Joint success still requires support and an exact terminated answer.",
            "",
            *headers(
                "Correction",
                [
                    "Clean / false calls",
                    "Called / valid",
                    "Supported / joint",
                    "Marker joint",
                    "All pairs in group correct",
                ],
            ),
        ]
    )
    for k, name in groups:
        current = observed["focus"][k]
        counts = current["counts"]
        lines.append(
            row(
                name,
                cell(counts, "clean", "false"),
                cell(counts, "required_call", "valid"),
                cell(counts, "supported", "joint"),
                counts["marker_exact"],
                f'{current["complete"]} / {current["groups"]}',
            )
        )
    lines.extend(
        [
            "",
            "The paired changes use the same groups across checkpoints. Each first row is an absolute percentage-point change with its paired 95% interval. The next gives counts of groups with more, fewer or equal successes.",
            "",
            *headers("Correction vs reference", COLUMNS[:-1]),
        ]
    )
    for k, name in groups:
        p = observed["focus"][k].get("paired")
        earlier = [observed["focus_delta"][arm][k] for arm in ARMS[1:-1]]
        lines.append(
            row(name, interval(p) if p else "—", *(interval(v) for v in earlier))
        )
        lines.append(
            row(
                f'{earlier[0]["n"]} groups',
                cell(p, "better", "worse", "ties") if p else "—",
                *(cell(v, "gains", "losses", "ties") for v in earlier),
            )
        )
    return lines + [""]


def changes(table, title, *, order=ARMS, columns=COLUMNS):
    lines = [
        "### " + title + " response changes",
        "",
        "This post hoc analysis compares generated token sequences including stopping behavior inside each root. Each cell gives counts of 64 roots. The equality pattern tests which answers match one another, regardless of correctness. Different tokenizations of the same text can count as a change. The last measure requires correct direct answers or supported exact computations on every listed request.",
        "",
        *headers("Constant / expected equality pattern / all correct", columns),
    ]
    for k, label in [
        ("time", "Elapsed time"),
        ("integrated", "Timed computation"),
        ("invariance", "Invariance"),
        ("conditional", "Conditional choice"),
        ("records", "Record retrieval"),
    ]:
        lines.append(
            row(
                label,
                *(cell(table[a][k], "identical", "pattern", "correct") for a in order),
            )
        )
    lines.extend(
        [
            "",
            "Time and timed computation use the same prompt before, at and after a threshold, then with missing elapsed time. The first contrast requires a change and the second requires stability. Missing time requires a direct unknown response. Conditional choice has two pairs of matching targets. Record retrieval uses just its two direct members.",
            "",
            *headers("Change at threshold / both correct / change after", columns),
        ]
    )
    for k, label in [("time", "Elapsed time"), ("integrated", "Timed computation")]:
        lines.append(
            row(
                label,
                *(
                    cell(
                        table[a][k],
                        "boundary_change",
                        "boundary_both",
                        "wrong_extra_change",
                    )
                    for a in order
                ),
            )
        )
    lines.extend(
        [
            "",
            "The next table contrasts any change in the first-token call margin, any switch between a call and a direct reply, and correct routing throughout. A margin change can be too small to affect the generated output.",
            "",
            *headers("Margin changed / call changed / routing correct", columns),
        ]
    )
    for k, label in [
        ("time", "Elapsed time"),
        ("integrated", "Timed computation"),
        ("invariance", "Invariance"),
    ]:
        lines.append(
            row(
                label,
                *(
                    cell(table[a][k], "changed_margin", "changed_action", "routed")
                    for a in order
                ),
            )
        )
    return lines + [""]


def continuations(data):
    examples = data["arms"]
    out = [
        "## Free continuation of development documents",
        "",
        "At each fixed cut the model predicts the next 16 tokens greedily. The next table counts at least one, at least four and all 16 correct leading tokens. Control counts are cuts emitting a special token. There are at most four disjoint targets per document. The exact counts penalize plausible alternative text. Python is evaluated as source text only.",
        "",
        *headers("Domain · cuts · groups"),
    ]
    for d, src in examples["parent"]["completion"].items():
        out.append(
            row(
                f'{d.title()} · {src["counts"]["n"]} · {src["groups"]}',
                *(
                    cell(
                        examples[arm]["completion"][d]["counts"],
                        "first",
                        "four",
                        "full",
                    )
                    for arm in ARMS
                ),
            )
        )
    out.extend(
        [
            "",
            "The next table gives the mean number of consecutive correct initial tokens per cut and the number of cuts with a control token.",
            "",
            *headers("Prefix length / control cuts"),
        ]
    )
    for d in examples["parent"]["completion"]:
        out.append(
            row(
                d.title(),
                *(
                    f'{v["mean_prefix"]:.3f} / {v["counts"]["controls"]}'
                    for arm in ARMS
                    for v in (examples[arm]["completion"][d],)
                ),
            )
        )
    out.extend(
        [
            "",
            "For differences, average the cuts in each document first. Each bracket is a paired 95% interval over independent groups. Positive values mean a longer exact prefix for the correction. The following row counts groups with longer, shorter and unchanged prefixes.",
            "",
            *headers("Correction vs reference", COLUMNS[:-1]),
        ]
    )
    for d in examples["parent"]["completion"]:
        rows = [data["completion_effects"][arm][d]["prefix"] for arm in ARMS[:-1]]
        out.append(row(d.title() + " · tokens", *(interval(v, 1, 3) for v in rows)))
        out.append(
            row(
                "Longer / shorter / tied",
                *(cell(v, "gains", "losses", "ties") for v in rows),
            )
        )
    out.extend(
        [
            "",
            "### Matching spans in the accepted corpus",
            "",
            "The overlap audit searches the entire original natural stream. Each target appears in exactly one category for each search width. Parent covers the first 94,466,048 labels. Matched covers the next 11,534,336. Later means the first match follows 106,000,384, outside all four training prefixes. Absent means no exact match in the entire corpus. The 48-token search includes the preceding 32 context tokens. Counts give the number of cuts and the number with 16 exact generated tokens.",
            "",
            *headers("First occurrence · cuts / exact"),
        ]
    )
    for d in ("pooled", "python"):
        for kind, n in (("target", 16), ("context", 48)):
            for phase in ("parent", "matched", "later", "absent"):
                key = f"{d}/{kind}/{phase}"
                rows = [data["overlap_counts"][arm].get(key) for arm in ARMS]
                if not any(rows):
                    continue
                out.append(
                    row(
                        f"{d.title()} · {n} · {phase}",
                        *(cell(v, "n", "full") for v in rows),
                    )
                )
    out.extend(
        [
            "",
            "## Recurrent depth on natural text",
            "",
            "All three depths use identical documents. The depth-two likelihoods agree exactly with the corresponding Standard reviews. The other depths are diagnostic. Lower bits per byte are better.",
            "",
            *headers("Domain · depth"),
        ]
    )
    for domain in ("pooled", "python"):
        for depth in ("1", "2", "3"):
            out.append(
                row(
                    domain.title() + " · " + depth,
                    *(
                        f'{examples[arm]["depths"][depth]["language"][domain]["bpb"]:.6f}'
                        for arm in ARMS
                    ),
                )
            )
    out.extend(
        [
            "",
            "Mean signed change in BPB from depth two, averaged over document groups with a paired 95% interval. Negative values favor the indicated alternative depth. Counts refer to groups with better or worse BPB.",
            "",
            *headers("Domain · alternative depth"),
        ]
    )
    for domain in ("pooled", "python"):
        for depth in ("1", "3"):
            rows = [examples[arm]["depths"][depth]["paired"][domain] for arm in ARMS]
            out.append(
                row(
                    domain.title() + " · " + depth,
                    *(interval(v["group_mean"], 1, 4) for v in rows),
                )
            )
            out.append(
                row("Better / worse", *(cell(v, "better", "worse") for v in rows))
            )
    return out + [""]


def render():
    base = result.aggregate("matched")
    data = result.aggregate("repair-result")
    result.verify(
        data,
        result.aggregate("repair-training"),
        result.aggregate("repair-material"),
        base,
        result.aggregate("probes"),
    )
    arms = dict(base["standard"], corrected=data["standard"])
    out = [
        "# Cahokia III.1 outcome tables",
        "",
        "The III foundation is at 25,175. Control A, original III.1 and the single correction are at 28,247. Each comparison uses native depth two with the original tokenizer, evaluator and decoding rules. Only the registered [decision](CONFLUENCE.md) and [gates](EVALUATION.md) determine eligibility.",
        "",
        "These tables use [the first three development reviews](../figures/iii-confluence-matched.json) and [the corrected review](../figures/iii-confluence-repair-result.json). The intervals summarize variation across input groups at these fixed checkpoints. Each training recipe has one trajectory.",
        "",
    ]
    out.extend(native(arms, data["paired"], "Standard development"))
    out.extend(changes(data["patterns"], "Development"))
    out.extend(focused(base, result.aggregate("probes"), data))
    out.extend(language(arms, data["paired"]))
    from . import transfer_report

    transfer = result.aggregate("transfer")
    transfer_report.verify(transfer, base, data, result.aggregate("repair-training"))
    cells = transfer["arms"]
    out.extend(
        [
            "The [transfer reviews](../figures/iii-confluence-transfer.json) use distinct procedural scenarios. The language documents are shared with development. These checks have no promotion thresholds.",
            "",
        ]
    )
    out.extend(
        native(
            {k: v["standard"] for k, v in cells.items()}, transfer["paired"], "Transfer"
        )
    )
    out.extend(changes({k: v["patterns"] for k, v in cells.items()}, "Transfer"))
    out.extend(continuations(transfer))
    return "\n".join(out)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    expected = render()
    if args.write:
        DEST.write_text(expected)
    if expected != DEST.read_text():
        raise ValueError("outcome tables differ from public evidence")
    print(DEST.name)


if __name__ == "__main__":
    main()
