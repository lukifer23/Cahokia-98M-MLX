"""Cahokia IV Assembly. Rebuild the illustrated interim study from public measurements."""

import argparse
import math
from datetime import datetime
from html import escape
from pathlib import Path

from cahokia.iii.artifacts import check as archival
from cahokia.iv.spec import MODEL, ACTIONS, SEED
from scripts.iii_compositional_paper import LAYOUT
from scripts.iii_paper import (
    CSS,
    TEAL,
    INK,
    SOFT,
    RUST,
    header,
    reference,
    load,
    note,
    stats,
    caption,
    forest,
    table,
    txt,
    rect,
    svg,
    line,
    print_pdf,
    ratio,
    require,
)
from scripts.iv_learning import figure
from scripts.iv_review import check_report
from scripts.iv_health import validate as health_check
from scripts.iv_forecast import forecast
from scripts.iv_material_report import check_events, check_natural, check_repair
from scripts.iv_progress import FIGURES, NATURAL, read, check

RETIREMENT = "e5dbb76007a67570a2d25e1b196244d6795442df50b5e9955a4799d0dca59e20"
DOMAINS = {
    "prose": "Explanatory prose",
    "narrative": "Narrative and dialogue",
    "technical": "Technical Q&amp;A",
    "python": "Python",
    "science": "Quantitative text",
}


def p(body):
    return f"<p>{body}</p>"


def topic(name, body):
    return f"<h3>{name}</h3>" + p(body)


def source(name, label):
    return reference("docs/figures/" + name + ".json", label)


def paper(key, label):
    return f'<a href="https://arxiv.org/abs/{key}">{label}</a>'


def percent(pair):
    a, b = pair
    return f"{a / b:.1%}"


def date(d):
    return datetime.fromisoformat(d["updated"]).strftime("%d %b %Y · %H:%M UTC")


def paused(d):
    return any(s["job"] == d["ledger_row"] for s in d.get("managed_pauses", []))


def cover(d, review):
    status = "Training paused" if paused(d) else "Interim study"
    auto = review["dev"]["autonomous"]
    latest = d["blocks"][-1]
    score = d["health"][-1]["language"]
    return (
        f'<div class="tag">{status} &nbsp; / &nbsp; {date(d)}</div>'
        "<h1>Cahokia IV — Assembly</h1>"
        '<p class="lead">Can a small language model learn which records to use, write an ordered program and report the result of one bounded computation?</p>'
        + p(
            f"We trained a recurrent model with 98.94 million parameters from scratch on an 18 GB MacBook Pro. Through {d['position']:,} optimizer applications, the model has seen {d['labels'] / d['target']:.2%} of its planned natural exposure. On a fixed small language sample, cost fell from {d['baseline']['bpb']:.2f} to {score['bpb']:.2f} bits per byte."
        )
        + f"<figure>{figure(d)}</figure>"
        + p(
            f"<b>The operation is only part of a write.</b> In updates {latest['first']:,}–{latest['last']:,}, the model chose the correct operation on {percent(latest['operation_correct'])} of supervised writes. Requiring the correct addresses as well reduced that figure to {percent(latest['write_correct'])}. The difference identifies a binding problem even when earlier instructions are supplied."
        )
        + note(
            f"<strong>Before the repair.</strong> The model solved {fraction(auto['strict'])} calculations under strict proof. It read {fraction(review['diagnostics']['verified'])} supplied results faithfully but solved only {fraction(auto['correction'])} revised calculations. On the same requests as opening it improved from 10 to 17 strict successes in 111."
        )
        + '<p class="keyline">Single trajectory &nbsp; / &nbsp; Native MLX and Metal &nbsp; / &nbsp; Fresh byte vocabulary &nbsp; / &nbsp; Private weights</p>'
    )


def motivation():
    data = load("iii-deliberation-result")["research"]
    closure = archival(read(FIGURES / "iii-compositional-retirement.json"), RETIREMENT)["data"]
    axes = ("control", "candidate")

    def counts(k):
        arm = data[k]
        whole = data["registered"]["summary"][k]
        proof = arm["audit"]["all/autonomous"]
        short = arm["audit"]["chain/autonomous"]
        state = whole["autonomous"]
        direct = whole["cells"]["all/direct"]
        require(
            proof["strict"] == proof["registered"] - proof["removed"]
            and state["solved"] == arm["state"]["paired_displays"]["autonomous/all"]
        )
        return (
            ratio(state["solved"], state["n"]),
            ratio(direct["called"], direct["n"]),
            ratio(short["strict"], short["n"]),
            ratio(proof["registered"], proof["n"]),
            ratio(proof["strict"], proof["n"]),
        )

    a, b = map(counts, axes)
    names = (
        "Revised state, all displays correct",
        "Unnecessary calls",
        "List calculations with proof",
        "Computed under the original rule",
        "Computed with semantic proof",
    )
    return (
        header(
            "Motivation",
            "What an exact answer can hide",
            "A model can execute a program correctly and still solve the wrong problem. Equal numbers attached to different records make the mistake easy to miss.",
        )
        + table(
            ("Earlier independent development tests", "III.1 control", "III.2"),
            list(zip(names, a, b, strict=True)),
        )
        + caption(
            "Earlier models at update 76,369. The control and successor had matched exposure. For unnecessary calls, lower is better. "
            + source("iii-deliberation-result", "Published comparison and proof audit")
        )
        + topic(
            "Why the historical score changed",
            "The old independent rule accepted 555 III.2 calculations. Input substitutions disproved 89 selected programs, leaving 466. Imagine a query about two distinct bins that both contain seven units. Subtracting the wrong bin can produce the correct zero. Changing just one count exposes the error.",
        )
        + topic(
            "What the old writer lacked",
            "The III.2 writer predicted eight operation and argument rows together from one contextual marker. Address refinement could change where a computation read, while the operation stayed fixed. It had no direct way to adapt a later decision to the instruction it actually selected.",
        )
        + topic(
            "Why start over",
            f"The operator retired III.3 after {closure['applied']:,} added applications at a durable total of {closure['through']:,}. Its planned endpoint was never assessed. The authorized cleanup preserved the public measurements and removed the old private weights. IV uses new sources, a fresh tokenizer, new parameters and new training clocks. "
            + source("iii-compositional-retirement", "Retirement evidence"),
        )
        + note(
            "<strong>Comparison limit.</strong> Historical observations motivate the design. Changes in vocabulary, data, optimization and architecture preclude attributing any difference to the decoder alone. No paired IV versus III claim is available."
        )
    )


def path_diagram():
    art = ""

    def box(x, y, w, title, sub, tone=TEAL):
        return (
            rect(x, y, w, 54, "#edf6f3" if tone == TEAL else "#f9eee7", 6)
            + txt(x + w / 2, y + 21, title, tone, 15, "middle", 650)
            + txt(x + w / 2, y + 40, sub, INK, 12, "middle")
        )

    def arrow(a, b, c):
        return (
            line(a, c, b, c, SOFT, 1.7)
            + f'<path d="M{b - 6} {c - 4} l6 4 -6 4" fill="none" stroke="{SOFT}" stroke-width="1.7"/>'
        )

    art += box(0, 10, 195, "Recurrent prompt", "Tokens and explicit clocks")
    art += arrow(195, 227, 37) + box(
        228, 10, 214, "Occurrence memory", "32 mentions, 3 clocks, 1 query"
    )
    art += arrow(442, 474, 37) + box(
        475, 10, 225, "Learned decision", "Direct reply or call marker"
    )
    art += line(587, 64, 587, 88, SOFT, 1.7) + line(96, 88, 587, 88, SOFT, 1.7)
    art += line(96, 88, 96, 110, SOFT, 1.7) + line(587, 88, 587, 110, SOFT, 1.7)
    art += box(0, 110, 195, "Write in sequence", "One to eight instructions", RUST)
    art += arrow(195, 227, 137) + box(
        228, 110, 214, "Bounded execution", "Checked i32 result or status", RUST
    )
    art += box(475, 110, 225, "Direct generation", "Query the same memory")
    art += line(334, 164, 334, 188, SOFT, 1.7) + line(587, 164, 587, 188, SOFT, 1.7)
    art += box(228, 188, 214, "Numerical reading", "Learned sign, digits and end", RUST)
    art += arrow(442, 474, 215) + box(475, 188, 225, "Response", "Tied vocabulary and end turn")
    art += txt(108, 102, "Call", RUST, 12, "start", 600) + txt(
        599, 102, "Direct", TEAL, 12, "start", 600
    )
    return svg(
        249, art, "Two paths from one prompt. Only the computation path has access to a return."
    )


def architecture(eng):
    inv = eng["inventory"]
    groups = inv["groups"]
    require(
        inv == MODEL.summary() and sum(groups.values()) == inv["parameters"] and ACTIONS == 9640
    )
    return (
        header(
            "Architecture",
            "Where the computation enters",
            "The model makes its first decision from the prompt. A calculator result becomes available only after an actual call and program selection.",
        )
        + path_diagram()
        + topic(
            "Shared language computation",
            "Twelve distinct blocks follow CSCGS · DG · SCGCG. C is gated convolution, S is sliding attention, G is global attention and D is gated delta memory. Only the middle pair repeats, one to three times. A learned channel gate passes normalized changes forward. Pass coordinates distinguish each invocation. The writer commits on pass one at depth one and pass two otherwise.",
        )
        + topic(
            "Specialized computation",
            "Two 512-wide layers represent occurrences and attend to prompt tokens. Two more form a causal instruction decoder. Each has eight 64-wide heads and a 1,280-wide gated feed-forward network. Ordinary text avoids all four layers. Tied input and output weights count once.",
        )
        + table(
            ("Optimizer ownership", "Scalars", "Clock"),
            [
                ("Backbone matrices · Muon", f"{groups['muon']:,}", "Common"),
                ("Tied embedding · AdamW", f"{groups['embedding']:,}", "Common"),
                ("Norms and auxiliary weights · AdamW", f"{groups['auxiliary']:,}", "Common"),
                (
                    "Memory, program, bridge and reader · AdamW",
                    f"{groups['event']:,}",
                    "Structured",
                ),
                (
                    "<b>Unique trainable parameters</b>",
                    f"<b>{inv['parameters']:,}</b>",
                    "Four groups",
                ),
            ],
        )
        + caption(
            reference("src/cahokia/iv/model.py", "Model")
            + " · "
            + reference("src/cahokia/iv/spec.py", "Shape contract")
            + " · "
            + paper("1807.03819", "Dehghani et al., Universal Transformers")
            + ". Assembly fixes recurrent depth by schedule and adds explicit binding objectives."
        )
    )


def example():
    return (
        header(
            "An illustrative reference",
            "One correction, three questions",
            "Suppose a packing sheet lists 18 units in one bin and 7 in another. A correction sets the first bin to 16. Another 4 units will arrive there.",
        )
        + '<div class="mentions">'
        + "".join(
            f"<div><small>{i} &nbsp; / &nbsp; {k}</small><b>{v}</b></div>"
            for i, (k, v) in enumerate(
                [("Original", 18), ("Other bin", 7), ("Revised", 16), ("Incoming", 4)]
            )
        )
        + "</div>"
        + table(
            ("Requested quantity", "Reference choice", "Result"),
            [
                ("Original amount in the first bin", "Read occurrence 0 directly", "18"),
                ("Current lead over the second bin", "SUB(2, 1)", "9"),
                ("Lead after the arrival", "SUB(2, 1) then ADD(32, 3)", "13"),
            ],
        )
        + caption(
            "Illustrative reference trace with zero-based addresses. No model output is shown."
        )
        + topic(
            "How a write works",
            "The decoder scores one joint action over a unary load or six binary operations. With m available addresses, it scores m + 6m² legal choices, at most 9,640. Scores subtract log m for unary and twice that for binary choices. This equalizes operation mass at zero evidence. Greedy selection can still favor a single load, so the review reports calibration by literal count.",
        )
        + topic(
            "The bank changes after the read",
            "All eight registers start as usable constants. A selected action reads the old bank, combines the operation embedding with the chosen argument vectors and writes a learned representation to the next register. The second instruction reads register 32 without seeing the actual intermediate value.",
        )
        + topic(
            "How sequences end",
            "The first instruction must write. A shorter program learns an explicit halt. The eighth write ends implicitly. Training accepts proven local swaps for commutative operations and preserves order for subtraction and comparison. After one quarter of natural exposure, selected batches also use greedy prefixes. A conflicting prefix receives no contradictory reference suffix.",
        )
        + note(
            "<strong>Model lineage.</strong> "
            + paper("1506.03134", "Pointer Networks")
            + " motivate selecting input locations. "
            + paper("1511.06279", "Neural Programmer-Interpreters")
            + " motivate supervised instruction histories. Assembly uses a finite register bank and one checked execution after selection."
        )
    )


def grounding(corpus):
    totals = corpus["instruction"]["totals"]
    return (
        header(
            "Numerical grounding",
            "What the host tells the model",
            "The input path supplies original text, distinct numerical occurrences and requested clock inputs. It never labels the requested entity or chooses the operation.",
        )
        + topic(
            "A deterministic input failure",
            "The historical strict parser rejected four of six fixed stock and correction prompts. The IV scanner accepted all six, including a curly apostrophe, a grammatical hyphen and dollar amounts. A separately chosen test program exercised the actual WebAssembly interface. Six accepted strings establish a regression check only. "
            + reference("tests/iv/test_spans.py", "Test cases"),
        )
        + table(
            ("Instruction training prompts", "Count", "Treatment in tuning"),
            [
                ("Supported integer occurrences", f"{totals['ok']:,}", "No inferred route label"),
                (
                    "No detected occurrences",
                    f"{totals['empty']:,}",
                    "Low-weight no-call supervision",
                ),
                ("Unsupported notation", f"{totals['unsupported']:,}", "No inferred route label"),
            ],
        )
        + caption(
            "These are observed parser statuses before tuning. An unsupported prompt can still receive an ordinary language answer. The fractions depend on this particular source mixture."
        )
        + topic(
            "Text and identity",
            "The scanner retains half-open character spans and token ranges, including an attached sign or supported currency prefix. Each mention keeps its own address even when another value is equal. An unsupported number invalidates the whole operand list so later addresses cannot silently shift. Dates, decimals and ambiguous expressions are outside this integer interface.",
        )
        + topic(
            "Numbers and clocks",
            "The host encodes magnitude bytes, sign, zero, log magnitude, fractional distance and periodic features. Three temporal nodes represent elapsed seconds, Unix seconds and UTC time of day. Missing time has its own state. For each visible pair, the host subtracts in double precision before computing tanh and exponential closeness features at 1, 60, 3,600 and 86,400 seconds. This preserves adjacent modern timestamps.",
        )
        + note(
            "<strong>Explicit inductive bias.</strong> Pairwise features expose ordering information. The model must still identify the relevant pair, interpret the predicate and select a branch. Removing comparisons, removing time and changing irrelevant clocks test different dependencies. "
            + reference("src/cahokia/iv/features.py", "Host transforms")
        )
    )


def materials(d, c):
    order = c["balanced"]
    train = c["collections"]
    target = d["target"]
    sft = c["instruction"]
    return (
        header(
            "Fresh material",
            "Where the language comes from",
            f"We retained {c['curated']:,} records before the instruction length check. A fresh byte-level vocabulary was fitted on training data.",
        )
        + stats(
            (f"{c['files']:,}", "Pinned public files"),
            (f"{c['downloaded_bytes'] / 1e9:.2f} GB", "Downloaded"),
            (f"{sum(c['bpe']['training_bytes'].values()) / 1e6:.2f} M", "Bytes for BPE"),
        )
        + table(
            ("Natural domain", "Train records", "Balanced capacity", "Used so far"),
            [
                (
                    label,
                    f"{train[key]['train']['documents']:,}",
                    f"{order['targets'][key]:,}",
                    f"{d['domains'][key] * NATURAL:,}",
                )
                for key, label in DOMAINS.items()
            ],
        )
        + caption(
            "Capacity and use count shifted targets, including document boundaries. A text update scores 4,096 positions. "
            + source("iv-corpus", "Corpus measurements")
        )
        + topic(
            "Sources and exclusions",
            "The mixture draws on textbooks, Wikipedia, public-domain books, parliamentary debate, technical and mathematical Q&amp;A, and Python repositories with permissive license labels. We retain source metadata and attribution privately. Technical manuals are scarce. Repository labels and syntax checks do not guarantee file-level permission or quality. "
            + reference("docs/iv/DATA.md", "Source and license record"),
        )
        + p(
            "Whole works, threads and repository groups determine the split. Exact document hashes, shingle comparisons and earlier validation exclusions reduce overlap. Similar phrasing and conceptual duplicates can still cross a boundary. The tokenizer preserves byte fallback and code indentation and isolates ASCII signs and digits. Decoding checks ran on the packed text."
        )
        + topic(
            "A selected schedule and a separate instruction set",
            f"The balanced capacity is {sum(order['targets'].values()):,} natural targets. Of these, {target:,} are scheduled. Every 80 text batches contain 24 prose, 16 narrative, 12 technical, 16 Python and 12 quantitative batches, with depths in a 1-to-2-to-1 ratio within each domain.",
        )
        + note(
            f"<strong>Post-training material.</strong> {sft['totals']['pairs']:,} English question and answer pairs provide {sft['totals']['targets']:,} response targets. Public forum answers dominate these data. This narrows the evidence they can provide for dialogue and general instruction following."
        )
    )


def procedural(e):
    audit = e["coverage"]
    counts = audit["exposure"]
    tables = audit["tables"]
    tests = audit["cross_validation"]
    probes = [
        ("No-call majority", "intercept"),
        ("Directive opening", "opening"),
        ("Literal count", "literal_count"),
        ("Prompt length bin", "length"),
        ("Combined nuisance features", "interactions"),
        ("Arithmetic vocabulary", "keyword"),
    ]
    require(len(tables["length"]) == 8 and sum(tables["eighth_op"].values()) == counts["eighth"])
    comparisons = []
    for name, key in probes:
        t = tests[key]
        require(t["denominator"] == counts["route"])
        score = t["correct"] / t["denominator"]
        comparisons.append(
            (
                name,
                ratio(t["correct"], t["denominator"]),
                f"{score:.2%}",
                '<div class="bar"><i style="width:' + f'{score * 100:.4f}%"></i></div>',
            )
        )
    return (
        header(
            "Procedural material",
            "Can wording give away a call?",
            "Four related requests share a world. Names, fact order, original and corrected assignments, comparison direction and irrelevant information vary across worlds.",
        )
        + stats(
            (f"{counts['presentations']:,}", "Prepared requests"),
            (f"{counts['calls']:,}", "Required calls"),
            (f"{counts['supplied']:,}", "Supplied returns"),
        )
        + table(("Routing shortcut", "Correct / eligible", "Accuracy", "0 to 100%"), comparisons)
        + caption(
            "Five-fold classification keeps all siblings in one fold. Combined features include opening, count, time availability, length and sign. These probes cover the original pool before the change at 100,356. "
            + source("iv-events", "Material audit")
        )
        + topic(
            "What remains predictable",
            "Literal count alone ties the majority on routing. Arithmetic terms retain predictive value. The latter can convey genuine intent and can also provide an easy shortcut. Counting correct predictions over an entire pool cannot rule out an association within a family. We vary the question while holding facts fixed.",
        )
        + topic(
            "Coverage of hard cases",
            f"Programs contain {counts['action']:,} reference writes and {counts['halt']:,} legal halt labels. One-write cases dominate at {tables['length']['1'] / counts['calls']:.1%} of required requests. Only {counts['eighth']:,} fill all eight slots. The curriculum mixes reductions, registers, revised records, ordinary purchases, numerical comparison and time-conditioned operations. Among the temporal calculations, {tables['time_op']['4']:,} require multiplication.",
        )
        + p(
            "Events start at one in eight updates, peak at one in four and end at one in seven. Supplied results exclude gate and writer labels. Templated longer prompts can be repetitive."
        )
        + note(
            "<strong>Transfer test.</strong> Following "
            + paper("1912.09713", "Keysers et al.")
            + ", we separate familiar primitives from reserved combinations. New entity pools, revision syntax and expression structures test recombination. The split is specific to this project."
        )
    )


def signals(d):
    rows = d["blocks"]
    first, last = rows[0], rows[-1]
    latest = d["health"][-1]
    a, b = d["baseline"], latest["language"]

    def cell(row, key):
        pair = row[key]
        return f"{ratio(*pair)} &nbsp; {percent(pair)}" if pair[1] else "No eligible writes"

    metrics = (
        ("Required calls selected", "route_recall"),
        ("Unnecessary calls", "false_calls"),
        ("Correct operation", "operation_correct"),
        ("Correct complete write", "write_correct"),
        ("First write", "first_correct"),
        ("Eighth write", "eighth_correct"),
        ("Answer tokens", "token_correct"),
    )
    bounds = [f"{r['first']:,}–{r['last']:,}" for r in (first, last)]
    return (
        header(
            "Results · supervised writing",
            "The cost of choosing addresses",
            "The first and last complete windows use different training examples. Each decision receives its reference prefix.",
        )
        + table(
            ("Training measurement", *bounds),
            [(label, cell(first, k), cell(last, k)) for label, k in metrics],
        )
        + caption(
            "A complete write requires the operation and operand addresses, with equivalent local swaps permitted. A supplied marker bypasses routing. Accuracy on answer tokens includes the end of turn and can benefit from a supplied execution result."
        )
        + topic(
            "Where the errors occur",
            f"The final complete window has {last['operation_correct'][0] - last['write_correct'][0]:,} writes with the right operation but wrong arguments. Of {last['operation_correct'][0]:,} correct operation choices, {last['write_correct'][0] / last['operation_correct'][0]:.1%} also have correct addresses. The counters cannot distinguish wrong records, role reversals and register errors.",
        )
        + topic(
            "Prediction on the same held-out bytes",
            f"The {b['bytes']:,} bytes come from one 1,024-position window per domain at depth two. Fewer bits per byte indicate better prediction.",
        )
        + table(
            ("Domain", "Bytes", "Initialization", f"Update {latest['update']:,}"),
            [
                (
                    label,
                    f"{b['domains'][key]['bytes']:,}",
                    f"{a['domains'][key]['bpb']:.3f}",
                    f"{b['domains'][key]['bpb']:.3f}",
                )
                for key, label in DOMAINS.items()
            ]
            + [("<b>Pooled</b>", f"{b['bytes']:,}", f"{a['bpb']:.3f}", f"{b['bpb']:.3f}")],
            "compact",
        )
        + caption(
            "The pooled value weights by original bytes. The same small samples recur for monitoring. They cannot establish effective context, code correctness or general language quality."
        )
    )


def performance(d, eng):
    q = read(FIGURES / "iv-qualification.json")
    require(
        check(q) == 512
        and q["lineage"] == d["lineage"]
        and q["qualification"] == d["qualification"]
    )
    h = d["blocks_of_400"]
    s = d["saves"]
    k = d["ledger"]
    warm = []
    for key, title in (("text", "Language"), ("events", "Procedural")):
        for context in sorted(d["contexts"]["text" if key == "text" else "event"], key=int):
            parts = [r for name, r in d[key]["by_shape"].items() if name.startswith(context + "/")]
            n = sum(r["applications"] - r["cold"] for r in parts)
            sec = sum(r["seconds"] - r["cold_seconds"] for r in parts)
            warm.append(
                (title, f"{int(context):,}", f"{n:,}", f"{sec / n:.3f}" if n else "First use only")
            )
    snapshot = (
        "The timing row was still open. Its heartbeat can differ from the checkpoint time. We withhold an exact inclusive rate at this boundary."
        if not k["closed_at_boundary"]
        else f"Inclusive training speed reached {k['charged_targets_per_second']:,.0f} natural targets per charged second."
    )
    return (
        header(
            "Systems · native Metal",
            "The cost of one trajectory",
            "We count natural targets over the entire mixed optimizer loop on a single M3 Pro. Synchronized time includes both streams. Elapsed time also includes sleep.",
        )
        + stats(
            (f"{d['targets_per_second']:,.0f}", "Synchronized targets/s"),
            (f"{d['peak'] / 2**30:.2f} GiB", "Peak training allocation"),
            (f"{s['seconds']:.1f} s", f"Across {s['count']:,} saves"),
        )
        + table(("Stream", "Positions", "Warm updates", "Seconds per update"), warm, "compact")
        + caption(
            f"Warm rows exclude first uses of a shape and branch at each process start. The minimum and median across {h['count']:,} complete 400-update blocks were {h['minimum']:,.0f} and {h['median']:,.0f} synchronized targets/s. The overall rate includes first uses."
        )
        + topic(
            "Training versus charged time",
            f"Qualification reached {q['ledger']['charged_targets_per_second']:,.0f} targets per charged second including restart and saves. The campaign ledger at row {d['ledger_row']} showed {k['campaign_seconds'] / 3600:.2f} active hours including preparation and failures. {snapshot}",
        )
        + topic(
            "Optimization and memory",
            f"We clip the active gradient at unit norm. Of {d['text']['applications']:,} text and {d['events']['applications']:,} event updates, {d['text']['clipped']:,} and {d['events']['clipped']:,} clipped respectively. Event multipliers averaged {d['events']['mean_clip']:.3f}. Natural updates leave the event optimizer untouched. The direct readout gain received a gradient on its first event and its downstream projection on the second.",
        )
        + p(
            f"Backward checks through 8,192 text and 1,024 structured positions peaked at {eng['peak'] / 2**30:.2f} GiB. In training, block 52,401–52,800 had {h['windows'][131]['gaps_over_15s']} journal gaps over 15 seconds. Speed recovered to {h['windows'][134]['labels'] / h['windows'][134]['synchronized']:,.0f}/s by the block ending at 54,000."
        )
        + note(
            f"<strong>Recovery.</strong> Two verified generations rotate after 256 updates or 300 active seconds. Only the committed cursor advances exposure. Abandoned attempts remain charged. Through this checkpoint, {d['abandoned']:,} journaled applications fall outside the committed chain."
        )
    )


def optimization(d):
    h = read(FIGURES / "iv-health.json")
    require(health_check(h, d) == d["position"])
    groups = h["windows"]
    event = groups["post"]["event"]
    text = groups["post"]["text"]
    first = groups["first_2048"]["event"]
    recent = groups["recent_2048"]["event"]
    comps = event["components"]
    names = (
        ("action", "Joint action"),
        ("decoder", "Decoder"),
        ("prefix", "Program prefix"),
        ("memory", "Occurrence memory"),
        ("binding", "Binding"),
        ("compare", "Comparison"),
        ("interface.carry", "Recurrent carry"),
        ("answer.route", "Route vector"),
        ("reader", "Numerical reader"),
    )
    return (
        header(
            "Optimization · after warmup",
            "What did clipping leave active?",
            "The shared warmup ended at application 1,024. The event clock reached 256 at application 2,048. The table covers all later procedural work in this report.",
        )
        + stats(
            (f"{text['clipping']['fraction']:.1%}", "Text steps clipped"),
            (f"{event['clipping']['fraction']:.1%}", "Event steps clipped"),
            (f"{event['preclip']['median']:.2f}", "Median event norm"),
        )
        + table(
            ("Event component", "Gradient share", "RMS per scalar", "Update / weight"),
            [
                (
                    label,
                    f"{comps[k]['share']:.3%}",
                    f"{comps[k]['rms']:.2g}",
                    f"{comps[k]['update_ratio']['mean']:.3%}",
                )
                for k, label in names
            ],
            "compact",
        )
        + caption(
            f"Mean squared norm shares precede clipping. RMS pools gradients over applications and component scalars. The final column averages measured norm ratios over {comps['action']['update_ratio']['samples']:,} sampled updates. A small share need not imply little movement under adaptive optimization."
        )
        + topic(
            "Changing optimization signals",
            f"Across {event['applications']:,} events, mean preclip norm was {event['preclip']['mean']:.2f}, p95 was {event['preclip']['p95']:.2f} and the maximum was {event['preclip']['max']:.2f}. Mean multiplier was {event['clipping']['multiplier']['mean']:.3f}. The gate logit exceeded six in absolute value on {percent(event['teacher']['saturation'])} of eligible requests.",
        )
        + topic(
            "Is the writer learning?",
            f"Comparing the first and most recent 2,048 updates after warmup, complete supervised writes went from {percent(first['teacher']['write'])} to {percent(recent['teacher']['write'])}. Per-write joint loss went from {first['losses']['action']:.3f} to {recent['losses']['action']:.3f}. Predecessor loss went from {first['losses']['previous']:.3f} to {recent['losses']['previous']:.3f}, while role loss went from {first['losses']['role']:.3f} to {recent['losses']['role']:.3f}. The windows contain different examples.",
        )
        + note(
            "<strong>Interpretation.</strong> Component motion alone cannot show that a learned pathway is causally useful. "
            + source("iv-health", "Diagnostics by depth and context")
            + " distinguish expected zero carry gradients at depth one from inactivity at later passes."
        )
    )


def outlook(d):
    f = read(FIGURES / "iv-forecast.json")
    require(f == forecast(d, f["extended"]))
    cases = f["scenarios"]
    return (
        header(
            "Planning · single trajectory",
            "Budget at the pause" if paused(d) else "How much time is left?",
            f"Through the ledger heartbeat, {f['elapsed_campaign_seconds'] / 3600:.2f} hours passed and {d['ledger']['campaign_seconds'] / 3600:.2f} were charged. Sleep consumes the elapsed window. The heartbeat covers {f['heartbeat_offset_seconds']:.1f} seconds beyond the save.",
        )
        + stats(
            (f"{f['charged_training_through_heartbeat']:,.0f}", "Charged training targets/s"),
            (f"{f['charged_campaign_through_heartbeat']:,.0f}", "Including preparation"),
            (f"{f['minimum_future_targets_per_second']:,.0f}", "Minimum future rate"),
        )
        + p(
            f"{f['active_remaining'] / 3600:.1f} active hours remained at the recorded heartbeat. The plan reserved {f['reserve'] / 3600:.0f} hours for assessment, recovery and delivery. At the original planning cost the remaining pretraining margin was {f['registered_margin_seconds'] / 3600:.1f} hours."
        )
        + topic(
            "Allowing for changes in the work",
            "We price each length, depth and prefix condition. We use the corrected event graph once eight warm measurements exist for that shape. Until then we use pooled production timings or gradient probes with optimizer cost and depth scaling. The 4K and 8K probes were cold.",
        )
        + table(
            ("Phase", "Text updates", "Event updates", "Event share"),
            [
                (str(i + 1), f"{v['text']:,}", f"{v['events']:,}", f"{v['event_fraction']:.1%}")
                for i, v in enumerate(f["phase_plan"])
            ],
            "compact",
        )
        + topic(
            "Sensitivity to generated prefixes",
            f"{f['unpriced_prefix_updates']:,} planned prefix applications still lack eight warm timings for their shape. Each scenario adds the indicated seconds to the corresponding ordinary event cost, then allows {(f['training_overhead_factor'] - 1):.1%} for overhead.",
        )
        + table(
            ("Extra / event", "Training hours left", "Margin", "If uninterrupted · UTC"),
            [
                (
                    f"{extra} s",
                    f"{row['seconds'] / 3600:.1f}",
                    f"{row['margin_seconds'] / 3600:.1f} h",
                    datetime.fromisoformat(row["uninterrupted_utc"]).strftime("%d %b %H:%M"),
                )
                for extra, row in sorted(cases.items())
            ],
            "compact",
        )
        + caption(
            (
                "Training stopped. These dates assume uninterrupted work from the save. No restart is scheduled. The "
                if paused(d)
                else "Additional review time, a slowdown or downtime can delay completion. The "
            )
            + source("iv-forecast", "cost record")
            + " retains the original schedule and separate reserve."
        )
        + p(
            f"Across {f['generated_prefix_updates']:,} updates the model trained with generated prefixes. The "
            + reference("docs/iv/REVIEW.md", "supplementary decision policy")
            + " tests for persistent computational failure even if language accuracy improves."
        )
    )


def evaluation(e):
    panels = e["panels"]
    return (
        header(
            "Assessment protocol",
            "What would count as success?",
            "Freeze the decision policy before scoring a panel. For each autonomous response, retain the selected program, actual executor result, generated tokens and termination from that request.",
        )
        + stats(
            (str(panels["calibrate"]["roots"]), "Calibration worlds"),
            (str(panels["dev"]["roots"]), "Development worlds"),
            (str(panels["blind"]["roots"]), "Independent blind worlds"),
        )
        + topic(
            "1. Measure the decision",
            'Fit a positive scalar temperature on calibration requests, following <a href="https://proceedings.mlr.press/v70/guo17a.html">Guo et al.</a> Select a threshold to maximize recall subject to at most 2% false calls on that split. Retain the default gate counts. A calibrated gate that almost always declines cannot establish successful computation.',
        )
        + topic(
            "2. Prove the selected program",
            "Execution uses a fixed, fuel-limited WebAssembly interpreter with an independent host check. The engine verifies each signed 32-bit write. Strict computation requires a call, semantic proof of the chosen program, correct execution, the exact answer and a proper stop. Only reference or structurally proven alternatives qualify. Finite agreement and counterexamples are separate outcomes.",
        )
        + topic(
            "3. Locate failures with the same weights",
            "Compare autonomous dispatch with a supplied marker, then measure reading with verified, swapped, missing and invalid returns. Vary depth, commitment, carry, time, comparisons and irrelevant clocks. Check binding, first instruction, overwritten registers, length and complete input dependence. Wrong calculations can be read faithfully.",
        )
        + table(
            ("End-of-study goal", "Target"),
            [
                ("Strict autonomous computation", "At least 60%"),
                ("Clean direct retrieval without calls", "At least 80%"),
                ("Unnecessary calls", "At most 2%"),
                ("Faithful reading of supplied, verified results", "At least 99%"),
                ("Familiar register and edit calculations, separately", "At least 95%"),
            ],
            "compact",
        )
        + note(
            "<strong>Uncertainty.</strong> Compare paired judgments by resampling whole worlds within family 2,000 times. Intervals describe scenario sampling for these weights. Training seed uncertainty remains unknown."
        )
    )


def fraction(m):
    return ratio(m["count"], m["total"])


def opening_result(report):
    dev = report["dev"]
    a, m = dev["autonomous"], dev["marker"]
    x = report["exploratory"]
    n = a["recall"]["total"]
    delta = dev["marker_changes"]["strict"]
    low, high = delta["interval95"]
    rows = (
        ("Required calculations", n, INK),
        ("Valid programs executed", a["valid"]["count"], TEAL),
        ("Correct numerical result", a["numeric_agreement"]["count"], TEAL),
        ("Proved and answered", a["strict"]["count"], RUST),
    )
    art = ""
    for j, (label, value, color) in enumerate(rows):
        y = 8 + j * 33
        art += txt(4, y + 14, label, INK, 15)
        art += rect(202, y, 391, 17, "#edf3f2", 3)
        art += rect(202, y, round(391 * value / n, 2), 17, color, 3)
        art += txt(694, y + 14, f"{value} / {n}", color, 15, "end", 650)
    details = (
        ("First operation on calls", "first_operation"),
        ("First operand pair on calls", "first_pair"),
        ("Complete first instruction", "first"),
        ("Exact program up to valid swaps", "exact_sequence"),
        ("Numerical agreement", "numeric_agreement"),
        ("Strict autonomous or supplied success", "strict"),
    )
    return (
        header(
            "Opening review · 10% of natural exposure",
            "The reader can repeat a mistake",
            f"At update {report['update']:,}, the model answered {a['requests']} requests in {a['roots']} unfamiliar worlds. Its own call, selected program, execution, reply and termination must agree on the same request.",
        )
        + "<figure>"
        + svg(137, art, "Outcomes on required computations under autonomous routing")
        + "</figure>"
        + caption(
            f"Nine programs matched the reference and one was structurally equivalent. Input changes disproved {x['correct_number_disproved']} other programs that happened to get the right number. "
            + source("iv-opening", "Verified development evidence")
        )
        + stats(
            (fraction(a["clean_retrieval"]), "Clean numerical lookups"),
            (fraction(a["false_calls"]), "Unnecessary calls"),
            (fraction(report["diagnostics"]["verified"]), "Verified results read"),
        )
        + table(
            ("Required computations", "Autonomous", "Marker supplied"),
            [(name, fraction(a[key]), fraction(m[key])) for name, key in details],
            "compact",
        )
        + caption(
            f"The marker preserved {fraction(x['programs_equal_when_called'])} programs when both called. Across {delta['roots']} roots the paired result was {delta['gains']} gains, {delta['losses']} losses and {delta['ties']} ties. Strict success rose {100 * delta['difference']:.2f} percentage points, with a 95% interval of {100 * low:+.2f} to {100 * high:+.2f}."
        )
        + topic(
            "What the gate changes",
            f"The default gate recalled {fraction(a['default_recall'])} required calls and made {fraction(a['default_false'])} false calls. The calibrated threshold of {report['policy']['threshold']:.4f} gained one strict success and introduced four unnecessary calls. No change was made to the policy.",
        )
        + note(
            f"<strong>Reader limit.</strong> The model faithfully repeated {fraction(a['wrong_read_faithfully'])} incorrect results. Verified returns include supplied-only requests. All {a['requests']} autonomous answers terminated."
        )
    )


def opening_diagnosis(report):
    a = report["dev"]["autonomous"]
    x = report["exploratory"]
    diag = report["diagnostics"]
    lang = report["language"]
    group = diag["register"]
    ordered = diag["ordered"]
    rows = [
        ("Unfamiliar ordered pairs", ordered["ordered"]["addresses"]),
        ("Of these, pairs with revisions", ordered["revised_ordered"]["addresses"]),
        ("Strict computations with corrections", a["correction"]),
        ("Any reuse of a previous write when needed", group["any_reuse"]),
        ("Correct register dependency edges", group["registers"]),
        ("Correct eighth write at full length", a["eighth"]),
    ]
    choices = x["instructions"]
    return (
        header(
            "Opening review · mechanism checks",
            "Where selection breaks down",
            f"The parser found the expected number of literals on {fraction(a['extraction'])} eligible prompts. The first operation was wrong on {a['errors']['operation']} calls. Among calls with the correct operation, only {fraction(a['pair_by_operation'])} used the right pair.",
        )
        + table(
            ("Autonomous measurement", "Correct or present", "Rate"),
            [(label, fraction(v), f"{v['rate']:.1%}") for label, v in rows],
            "compact",
        )
        + topic(
            "Transfer across wording",
            f"On unfamiliar forms, {choices['op2.5']['selected']['4']} of {choices['op2.5']['strict']['total']} additions began with multiplication. A load began {choices['op3.5']['selected']['1']} of {choices['op3.5']['strict']['total']} subtractions. Commerce supplied {a['by_family']['commerce']['count']} of {a['strict']['count']} strict successes. These exploratory groups are small.",
        )
        + topic(
            "Does a correct prefix rescue the sequence?",
            f"Both reference and generated prefixes produced an exact sequence on the same {fraction(diag['prefix']['complete'])} called requests. A correct prefix cannot repair the initial action. Greedy-prefix training had yet to begin. The role probe improved on {a['repaired']} requests between first pass and commitment and regressed on {a['damaged']}. Its paired interval includes zero.",
        )
        + topic(
            "Do clock changes change decisions?",
            f"Scoring the comparison head at the relevant indices gave {fraction(x['time_order'])} correct temporal relations. Gate logits moved on all ten matched clock pairs. No calculation pair changed the marker program. One lookup pair changed text alongside a false call. No pair completed the transition correctly.",
        )
        + topic(
            "A language baseline for the main decision",
            f"At depth two and context 1,024, prediction cost was {lang['bpb']:.4f} bits per byte across {lang['bytes']:,} bytes. Python cost was {lang['domains']['python']['bpb']:.4f} on {lang['domains']['python']['bytes']:,} bytes. This sample is larger than the monitoring series. Compare identical bytes at the next review.",
        )
        + note(
            "<strong>Opening decision.</strong> Continue. Strict computation and clock behavior triggered follow-up. Persistence requires the next review on the same worlds and the expanded panel."
        )
    )


def assignment_result(report, d):
    windows = read(FIGURES / "iv-health.json")["binding_windows"]
    motion = read(FIGURES / "iv-binding-motion.json")
    a, b = motion["endpoints"]
    require(motion["lineage"] == d["lineage"] and b["update"] == windows[2]["last"])
    cohorts = report["exploratory"]["assignment_cohorts"]
    revised, untouched = cohorts["revised"], cohorts["unrevised"]
    identity = motion["components"]["binding.identity"]
    early, opening, recent = windows[:3]
    n = recent["labels"]["same"]
    prior = early["positives"] / early["labels"]["same"]
    p = recent["positives"] / n
    cost = -p * math.log(prior) - (1 - p) * math.log1p(-prior)
    comparisons = [
        ("All version flags correct", "assignments"),
        ("All previous references correct", "predecessors"),
        ("Clean numerical lookups", "retrieval"),
        ("First operation correct", "operation"),
        ("First pair correct", "pair"),
        ("Pair with supplied marker", "marker_pair"),
        ("Strict calculation", "strict"),
    ]
    return (
        header(
            "Follow-up · opening review and later training",
            "A shortcut in the assignment score",
            f"Assuming no value changes passes exactly the same {fraction(report['dev']['autonomous']['assignments'])} requests as the version probe. Each success requires every flag to be correct.",
        )
        + table(
            ("Opening development measure", "No revisions", "With revisions"),
            [(name, fraction(untouched[k]), fraction(revised[k])) for name, k in comparisons],
            "compact",
        )
        + caption(
            f"The groups contain {untouched['assignments']['roots']} and {revised['assignments']['roots']} worlds. They include different tasks. Their difference cannot isolate the effect of editing a fact."
        )
        + topic(
            "Do the labels reach the right positions?",
            f"Across {sum(w['presentations'] for w in windows[:3]):,} training presentations, we matched the packed inputs to the committed work and independently reconstructed the masks for {sum(w['labels']['same'] for w in windows[:3]):,} occurrence pairs, along with versions, predecessors and first-action roles. They agreed. "
            + source("iv-health", "Training audit"),
        )
        + table(
            ("Update window", "Same entity", "Pair loss", "Version loss"),
            [
                (
                    f"{w['first']:,}–{w['last']:,}",
                    ratio(w["positives"], w["labels"]["same"]),
                    f"{w['losses']['same']:.3f}",
                    f"{w['losses']['version']:.3f}",
                )
                for w in (early, opening, recent)
            ],
            "compact",
        )
        + caption(
            f"Mean loss in nats per eligible binary label. In the third window, {p:.2%} of pairs matched. Using only the first window’s rate of {prior:.1%} as a constant prediction costs {cost:.3f} nats. Predicting 50% costs {math.log(2):.3f}. Pair rankings are unavailable."
        )
        + topic(
            "A moving projection can still make poor predictions",
            f"From {a['update']:,} to {b['update']:,}, the net change in the identity projection was {identity['net_change_over_weight']:.2%} of its initial norm across {b['event'] - a['event']} event steps. Both optimizer moments were active on all {identity['parameters']:,} elements. A separate head predicts previous mentions. "
            + source("iv-binding-motion", "Checkpoint measurements"),
        )
        + note(
            "<strong>At opening.</strong> We reserved the same revisions for comparison at main. Weak matching probabilities alone cannot establish why the writer failed."
        )
    )


def main_change(opening, report):
    changes = report["versus_opening"]
    axes = (
        ("Strict computation", "strict"),
        ("First instruction", "first"),
        ("First pair", "addresses"),
        ("Unfamiliar ordered pair", "ordered_addresses"),
        ("Clean lookup", "retrieval"),
        ("Register dependencies", "registers"),
    )
    rows = [(title, changes[key]) for title, key in axes]
    pic = forest(
        [(title, dict(delta=r["difference"], interval=r["interval95"])) for title, r in rows],
        range(-20, 21, 10),
    )
    groups = report["exploratory"]["investigation"]["strict_by_group"]
    other = groups["other"]
    change = changes["strict"]
    reg = report["supplement"]
    language = report["language"]
    require(
        report["native_continue"] and reg["persistent"] == ["computation"] and not reg["stagnant"]
    )
    return (
        header(
            "Main decision · matched development requests",
            "Did computation improve?",
            f"At update {report['update']:,} we revisited 64 worlds. Strict success rose by {100 * change['difference']:.2f} percentage points. The 95% interval spans {100 * change['interval95'][0]:+.2f} to {100 * change['interval95'][1]:+.2f} points.",
        )
        + "<figure>"
        + pic
        + "</figure>"
        + caption(
            "Percentage points, resampled by world within family. Separate calibration per review. "
            + source("iv-main", "Main evidence")
        )
        + table(
            ("Same requests", "Opening", "Main", "Gains", "Losses", "Ties"),
            [
                (
                    label,
                    ratio(r["left"], r["n"]),
                    ratio(r["right"], r["n"]),
                    str(r["gains"]),
                    str(r["losses"]),
                    str(r["ties"]),
                )
                for label, r in rows
            ],
            "compact",
        )
        + p(
            f"<b>Where the gains came from.</b> Commerce accounted for {groups['commerce']['right'] - groups['commerce']['left']} of the {change['right'] - change['left']} net gains. On all other tasks, strict computation rose from {other['left']} to {other['right']} of {other['n']}. The interval there spans {100 * other['interval95'][0]:.2f} to {100 * other['interval95'][1]:+.2f} points. This exploratory split leaves broad transfer uncertain.",
        )
        + p(
            f"<b>Language.</b> Across {language['bytes']:,} bytes at depth two, pooled prediction cost fell from {opening['language']['bpb']:.4f} to {language['bpb']:.4f} bits per byte. On {language['domains']['python']['bytes']:,} Python bytes the change was {opening['language']['domains']['python']['bpb']:.4f} to {language['domains']['python']['bpb']:.4f}.",
        )
        + note(
            "<strong>Main decision.</strong> Continue. Only low strict success persisted across all three screens. Ordered selection remains weak. Paired calculation gains justify continuing independently of language progress."
        )
    )


def main_programs(report):
    dev = report["dev"]
    a, m = dev["autonomous"], dev["marker"]
    x = report["exploratory"]
    r = dev["reader"]
    diag = report["diagnostics"]
    gate = x["investigation"]
    details = (
        ("Invocations on required tasks", "recall"),
        ("Correct first operation on calls", "first_operation"),
        ("Correct first pair on calls", "first_pair"),
        ("Complete first instruction", "first"),
        ("Numerical agreement", "numeric_agreement"),
        ("Strict computation", "strict"),
    )
    timing = diag["temporal"]
    n = sum(v["complete"]["total"] for v in timing.values())
    require(sum(v["complete"]["count"] for v in timing.values()) == 0)
    return (
        header(
            "Main review · 320 development worlds",
            "Which decisions still go wrong?",
            f"On {a['requests']:,} requests the model gave {fraction(a['clean_retrieval'])} clean numerical lookups and made {fraction(a['false_calls'])} unnecessary calls. The parser extracted every required literal. Below, the supplied marker forces the model to write.",
        )
        + table(
            ("Computational decisions", "Autonomous", "Marker"),
            [(label, fraction(a[key]), fraction(m[key])) for label, key in details],
            "compact",
        )
        + caption(
            f"{a['proof']['reference']} reference programs and {a['proof']['structural']} structural proofs qualified. Counterexamples disproved {a['correct_by_chance']} other programs with a correct result. The model repeated {fraction(a['wrong_read_faithfully'])} wrong returns."
        )
        + topic(
            "How much would a better gate help?",
            f"A supplied marker solved {fraction(gate['marker_on_declines'])} declines. Among calls already made, {fraction(x['programs_equal_when_called'])} programs matched across runs. The differing batches yielded one gain and two losses. Reference prefixes gave {fraction(diag['prefix']['force_complete'])} exact sequences against {fraction(diag['prefix']['complete'])} with generated prefixes.",
        )
        + topic(
            "Registers and clocks",
            f"The model reused an overwritten register on {fraction(diag['register']['any_reuse'])} eligible questions but matched all edges on {fraction(diag['register']['registers'])}. It solved {fraction(a['by_length']['8'])} eight-write tasks. The order probe passed {fraction(x['time_order'])} temporal comparisons at the designated pair. Only {fraction(timing['lookup']['changed'])} direct answers and {fraction(timing['calculation']['changed'])} marker programs changed. None of the {n} clock contrasts was solved on both sides.",
        )
        + table(
            ("Supplied payload", "Terminated", "Faithful"),
            [
                (
                    k.title(),
                    fraction(v["termination"]),
                    fraction(v["faithful"]) if v["faithful"] else "No number",
                )
                for k in ("verified", "swapped", "missing", "invalid")
                for v in [r[k]]
            ],
            "compact",
        )
        + note(
            "<strong>Unusable error handling.</strong> Reading a valid number is reliable here. With no valid payload, nearly every answer ran to the generation cap. The training return path supplies successful executions.",
            warn=True,
        )
    )


def main_binding(report):
    x = report["exploratory"]
    audit = x["investigation"]
    links = x["linked_records"]
    versions = x["assignment_cohorts"]["revised"]
    current = x["assignment_overlap"]["revised"]
    changes = x["assignment_changes"]
    sub = audit["subtraction"]
    phrases = audit["training"]["contains"]
    choices = links["marker_pairs"]["revision"]
    same = links["contrasts"]["version"]
    window = read(FIGURES / "iv-health.json")["binding_windows"][3]
    require(window["last"] == report["update"])
    outcomes = sub["load_then_subtract"]
    return (
        header(
            "Main review · exploratory investigation",
            "Matching the right record",
            f"On revised records the model sometimes retrieved the right number even as the whole-request version probe failed. The shared subset covers {current['assignments']['roots']} worlds. The full panel includes {versions['assignments']['roots']} worlds with revisions.",
        )
        + table(
            ("Revised requests", "Opening", "Same at main", "All at main"),
            [
                (
                    title,
                    ratio(changes[key]["left"], changes[key]["n"]),
                    fraction(current[field]),
                    fraction(versions[field]),
                )
                for title, key, field in (
                    ("All version flags", "assignments", "assignments"),
                    ("All predecessors", "predecessors", "predecessors"),
                    ("Clean lookup", "retrieval", "retrieval"),
                    ("First pair", "addresses", "pair"),
                    ("Strict calculation", "strict", "strict"),
                )
            ],
            "compact",
        )
        + caption(
            f"All masks reconciled on {window['presentations']:,} more training examples. Only {window['positives']:,}/{window['labels']['same']:,} pairs shared an entity. Matching loss remained {window['losses']['same']:.3f} nats, above the 0.693 cost of predicting even odds."
        )
        + topic(
            "Distinguishing original and current values",
            f"On requests for both versions of the same name with different answers, the model retrieved both in {fraction(same['both'])} worlds. Its auxiliary role predictions were both correct on {fraction(same['both_roles'])}. In the revision family, only {choices['exact']} of 80 supplied-marker calculations used the correct first pair. Another {choices['version']} used the right names with a wrong version, {choices['other_entity']} used other names and {choices['register_or_unary']} used a register or unary load.",
        )
        + topic(
            "A load can be a legitimate first step",
            f"All {sum(sub['programs'].values())} unfamiliar subtractions started with a load. The model stopped there {sub['programs']['1']} times. In the other {sub['programs']['1/3']} it subtracted from the written register. Of those, {outcomes['correct']} were proved correct, {outcomes['reversed']} reversed distinct arguments and {outcomes['other_pair']} chose another pair.",
        )
        + topic(
            "Why that sequence?",
            f"Every one of the {phrases['the result']['1']:,} training requests that began with a load contained “the result”. The other {phrases['the result']['4']:,} occurrences led to multiplication. All {phrases['deduct']['3']:,} requests with the stem “deduct” began with subtraction. The unfamiliar phrase combines these signals. The association is suggestive. It cannot establish what drove a decision.",
        )
        + note(
            f"<strong>Transfer remains weak.</strong> Changing the operation on identical addresses produced both correct opcodes in {fraction(links['contrasts']['operation']['both'])} pairs. Reversing arguments produced both correct ordered pairs in {fraction(links['contrasts']['direction']['both'])}.",
            warn=True,
        )
    )


def repair_result(report):
    matched = report["matched"]
    raw, scaled = (matched[k] for k in ("incoming_path", "bounded_path"))
    a, b = (v["median_rms"] for v in (raw, scaled))
    n = matched["labels"]["named"]
    heads = raw["heads"]
    measures = (
        ("Correct earlier assignment", "predecessor_correct"),
        ("False earlier assignment", "false_link"),
        ("Both version bits, revised", "both_revised"),
        ("Both version bits, unchanged", "both_unchanged"),
        ("Correct direct pointer", "lookup_correct"),
        ("Correct first instruction", "first_correct"),
        ("Required calls", "true_call"),
        ("False calls", "false_call"),
        ("Exact valid return including stop", "ok_exact"),
    )
    return (
        header(
            "Intervention · update 100,356",
            "When attention runs out of range",
            "On frozen incoming weights we traced the same 16 upcoming event batches before and after limiting the scale of literal memory. No optimizer step separates these measurements.",
        )
        + stats(
            (f"{min(h['saturated'] for h in heads) / n:.1%}", "Least saturated head"),
            (ratio(max(h["hits"] for h in heads), n), "Best head on owner names"),
            (ratio(*raw["rates"]["nonliteral"]), "Lookups pointing off record"),
        )
        + p(
            "In the first pass and first layer, all eight heads put over 99.99% of their prompt attention on one token in nearly every named case. The direct read peaked at the readout or a clock. The backbone can still generate an answer."
        )
        + topic(
            "Bounding memory updates",
            f"We divide each affected vector by the square root of one plus its mean square. This bounds literal seeds and residuals, query and key vectors for literal attention, and the direct query. Median live-slot RMS after the two layers fell from {a['output0']:.1f} and {a['output1']:.1f} to {b['output0']:.2f} and {b['output1']:.2f}. Median final literal cosine fell from {raw['median_cosine']:.6f} to {scaled['median_cosine']:.6f}, still very high.",
        )
        + table(
            ("Training probe", "Incoming path", "Bounded path"),
            [(label, ratio(*raw["rates"][k]), ratio(*scaled["rates"][k])) for label, k in measures],
            "compact",
        )
        + caption(
            "Teacher-forced counts use a zero-logit gate and supplied program prefixes. Each revised occurrence must identify whether it was first and whether it is current. "
            + source("iv-repair", "Matched measurements")
        )
        + note(
            f"<b>Immediate cost.</b> Limiting the scale recovered some predecessor links and created false ones. With the proposed supervision on the first batch, the gradient norm before clipping fell from {raw['first_gradient']:.1f} to {scaled['first_gradient']:.2f}. This was an engineering check on future training examples. Transfer after the change remains unmeasured."
        )
    )


def repair_learning(report, d):
    exposure = report["coverage"]["exposure"]
    tables = report["coverage"]["tables"]
    original = report["coverage"]["cross_validation"]["keyword"]
    signed = report["resume"]
    records = read(FIGURES / "iv-health.json")["grounding"]
    first = d["treatment"]["after"] + 1
    last = d["position"]
    require(last - first + 1 >= 4096)
    columns = [
        (f"{first:,}–{first + 2047:,}", records["first_2048"]),
        (f"{last - 2047:,}–{last:,}", records["recent_2048"]),
    ]

    all_rates = records["all"]["rates"]

    def cell(pair):
        return f"{ratio(*pair)} &nbsp; {percent(pair)}" if pair[1] else "No examples"

    metrics = (
        ("Owner token selected", "anchor_correct"),
        ("Correct earlier link", "predecessor_correct"),
        ("False link", "false_link"),
        ("Revised flags correct", "both_revised"),
        ("Unchanged flags correct", "both_unchanged"),
        ("Direct pointer correct", "lookup_correct"),
        ("First operation correct", "first_op"),
        ("First instruction correct", "first_correct"),
        ("Both argument orders", "both_direction"),
        ("Both version pointers", "both_version"),
        ("Both clock-driven writes", "both_clock_write"),
        ("Valid reading with stop", "ok_exact"),
        ("Unavailable with stop", "unavailable_exact"),
        ("Invalid with stop", "invalid_exact"),
    )
    return (
        header(
            "Continuation · training evidence",
            "Learning to link changes",
            f"We preserved the weights, moments, clocks and work order. A new worker restored update {signed['restart']:,} and applied the expected next input. The save at {signed['covered']:,} covered the restart. The language stream did not change.",
        )
        + topic(
            "The same model with new supervision",
            f"For {exposure['presentations']:,} remaining requests, the builder added fact-name spans, linked contrasts and failure replies. It reworded {sum(tables['rewritten'].values()):,} computation requests. The phrase “the result” now occurs with all seven initial operations. A vocabulary shortcut still gets {original['correct'] / original['denominator']:.1%} of routing labels right.",
        )
        + p(
            "The loss balances real links against absent ones, and revised occurrences against unchanged ones. We train one head to find the owner name. Paired requests reward the right address or first action over its rival. These labels enter the loss only."
        )
        + table(
            ("Training diagnostic", *(label for label, _ in columns)),
            [(label, *(cell(c["rates"][key]) for _, c in columns)) for label, key in metrics],
            "compact",
        )
        + caption(
            f"The two windows contain {columns[0][1]['applications']} and {columns[1][1]['applications']} event batches. The two windows differ in curriculum and examples. Pairs require both decisions. Reading uses teacher forcing. "
            + source("iv-health", "Training diagnostics")
        )
        + note(
            f"<b>First instructions remain weak.</b> Across all revised training batches, both first writes were right on {ratio(*all_rates['both_direction'])} reversals and {ratio(*all_rates['both_clock_write'])} clock contrasts. Revised flags improved while unchanged flags regressed. Development wording informed the changes. Blind evaluation remains sealed."
        )
    )


def reproducibility(d):
    extra = read(FIGURES / "iv-practical-extra.json")
    require(
        extra["lineage"] == d["lineage"] and extra["requests"] == sum(extra["domains"].values())
    )
    remaining = d["target"] - d["labels"]
    return (
        header(
            "Limitations and reproducibility",
            "One model, one trajectory",
            (
                f"The operator paused training at {d['position']:,} updates. All applied work was saved. The schedule still had {remaining:,} natural labels left. No post-repair autonomous review or trained export was completed."
                if paused(d)
                else f"At the reported checkpoint {remaining:,} natural labels remained before the end of pretraining."
            ),
        )
        + topic(
            "What we can conclude",
            "The full-size model optimizes on the target laptop. Fresh processes restored both the model and optimizer. Held-out byte prediction improved. On unfamiliar development requests the reader reproduced supplied values accurately while the writer struggled with both operations and addresses.",
        )
        + topic(
            "What still needs testing",
            "A short answer under teacher forcing can be easy to predict even when a model acting alone would choose an incorrect program. Templated counterfactual worlds can reward superficial rules. A high average score can hide failures on rare long programs, passive subtraction, negative values or missing time. The blind panel remains closed through supervised tuning.",
        )
        + topic(
            "Practical use",
            f"Alongside 47 original practical prompts we reserved {extra['requests']} more in {extra['roots']} situations. Compare both exports on development before using blind results. Judge prose and Python against frozen rubrics. No generated code is executed. "
            + source("iv-practical-extra", "Practical reservation"),
        )
        + table(
            ("Public record", "What can be checked"),
            [
                (
                    reference("docs/iv/ASSEMBLY.md", "Architecture"),
                    "Causal paths, tensor shapes and method attribution",
                ),
                (
                    source("iv-corpus", "Corpus") + " · " + source("iv-events", "Procedural pool"),
                    "Ordering, split sizes, coverage and shortcut counts",
                ),
                (
                    source("iv-engineering", "Engineering")
                    + " · "
                    + source("iv-qualification", "Qualification"),
                    "Memory, actual restart and measured exposure decision",
                ),
                (
                    source("iv-progress", "Training observations"),
                    "Counters, gradients, timings and language measurements",
                ),
                (
                    reference("docs/figures/README.md#iv-assembly", "Reproduction guide"),
                    "Regenerate the figure and paper from the aggregates",
                ),
            ],
            "left",
        )
        + p(
            f"Fresh initialization seed <b>{SEED}</b>. Source through {d['treatment']['after']:,} <code>{d['revision']}</code>. Continuation <code>{d['treatment']['revision']}</code>. Public replay checks arithmetic and provenance. Private inference requires local data and weights."
        )
        + caption(
            f"Lineage &nbsp; <code>{d['lineage']}</code><br>Generation &nbsp; <code>{d['generation']}</code>"
        )
    )


STYLE = (
    CSS
    + """
h2{font-size:35px}
main{line-height:1.34}
main p.lead{line-height:1.32}
main th,main td{padding:5px 7px}
main h3{margin-top:14px}
svg{height:auto}
.cover .lead{margin-top:15px;font-size:18px}
.cover .tag{margin-top:26px}
.cover figure{border:1px solid #c9d7cf}
.cover .keyline{margin-top:12px}
.stats b{font-size:30px}
.bar{background:#e1edeb;height:11px;margin-top:3px;min-width:95px}
.bar i{display:block;background:#087970;height:100%}
.mentions{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0 16px}
.mentions>div{padding:12px 16px;background:#edf4f1;border-top:2px solid #087970}
.mentions small{color:#345563;font-weight:600}
.mentions b{display:block;font-weight:500;font-size:30px;margin-top:4px}
.mentions>div:first-child{background:#f7efe6;border-color:#b44923}
code{font-size:12px}
"""
)


def typeset(pages, d):
    html = []
    for i, (label, body) in enumerate(pages, 1):
        kind = "cover" if i == 1 else ""
        html.append(
            f'<section class="{kind}" id="page-{i}"><header><strong><i></i>Cahokia IV</strong>'
            f"<span>{escape(label)}</span><span>Research &nbsp; / &nbsp; Interim</span></header>"
            f"<main>{body}</main><footer><span>Assembly &nbsp; / &nbsp; {date(d)}</span>"
            f'<a href="#page-1">Overview</a><b>{i:02} &nbsp; / &nbsp; {len(pages):02}</b></footer></section>'
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>Cahokia IV — Assembly</title>"
        f"<style>{STYLE}</style></head><body>" + "".join(html) + LAYOUT + "</body></html>"
    )


def manuscript(d):
    require(check(d) >= 4096)
    corpus = read(FIGURES / "iv-corpus.json")
    events = read(FIGURES / "iv-events.json")
    eng = read(FIGURES / "iv-engineering.json")
    require(check_natural(corpus) >= d["target"])
    require(check_events(events, corpus) == d["planned_events"] * 16)
    opening = read(FIGURES / "iv-opening.json")
    require(check_report(opening) == 30683 and opening["lineage"] == d["lineage"])
    require(d["position"] >= opening["update"])
    if d["position"] == opening["update"]:
        require(
            opening["generation"] == d["generation"]
            and opening["continuity"]["clocks"] == d["clocks"]
        )
    reviewed = read(FIGURES / "iv-main.json")
    require(
        check_report(reviewed) == 81068
        and reviewed["lineage"] == d["lineage"]
        and d["position"] >= reviewed["update"]
    )
    if d["position"] == reviewed["update"]:
        require(
            reviewed["generation"] == d["generation"]
            and reviewed["continuity"]["clocks"] == d["clocks"]
        )
    repair = read(FIGURES / "iv-repair.json")
    require(check_repair(repair, d) == 16 * repair["remaining"])
    pages = [
        ("Overview", cover(d, reviewed)),
        ("Historical evidence", motivation()),
        ("The model", architecture(eng)),
        ("Program construction", example()),
        ("Input interface", grounding(corpus)),
        ("Corpus", materials(d, corpus)),
        ("Curriculum", procedural(events)),
        ("Learning measurements", signals(d)),
        ("Optimization", optimization(d)),
        ("Training and recovery", performance(d, eng)),
        ("Schedule and cost", outlook(d)),
        ("Evaluation", evaluation(events)),
        ("Autonomous results", opening_result(opening)),
        ("Development diagnostics", opening_diagnosis(opening)),
        ("Record matching", assignment_result(opening, d)),
        ("Continuation decision", main_change(opening, reviewed)),
        ("Development outcomes", main_programs(reviewed)),
        ("Version and wording", main_binding(reviewed)),
        ("Memory scale", repair_result(repair)),
        ("The continued trajectory", repair_learning(repair, d)),
        ("Interpretation", reproducibility(d)),
    ]
    return typeset(pages, d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--browser", type=Path)
    namespace = parser.parse_args()
    if not (namespace.html or namespace.pdf) or (
        namespace.html and namespace.pdf and namespace.html.resolve() == namespace.pdf.resolve()
    ):
        parser.error("supply distinct --html and/or --pdf destinations")
    data = read(FIGURES / "iv-progress.json")
    html = manuscript(data)
    if namespace.html:
        namespace.html.write_text(html, encoding="utf-8")
    if namespace.pdf:
        print_pdf(html, namespace.pdf, namespace.browser)


if __name__ == "__main__":
    main()
