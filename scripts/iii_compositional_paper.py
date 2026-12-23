"""Cahokia III.3. Typeset the research paper directly from public observations."""

import argparse
from html import escape
from pathlib import Path

from scripts import iii_paper as layout
from scripts import iii_compositional_report as report
from scripts import iii_compositional_figures as charts
from scripts.iii_paper import (
    TEAL,
    RUST,
    SOFT,
    INK,
    PAPER,
    LINE,
    txt,
    rect,
    line,
    dot,
    svg,
    stats,
    caption,
    note,
    table,
    require,
    load,
    header,
    legend,
    number,
    ratio,
    signed,
    bars,
    reference,
)


MINT = charts.MINT


def paragraph(text):
    return f"<p>{text}</p>"


def topic(label, text):
    return f"<h3>{label}</h3>" + paragraph(text)


def documentation(name, title):
    return reference("docs/iii/" + name + ".md", title)


def path_page(base, origin):
    a = base["architecture"]
    size = a["inventory"]
    added = size["parameters"] - a["retained"]
    require(a["commit"] == [1, 2, 2] and size["parameters"] == 82051792 and added == 2083729)
    return (
        header(
            "Architecture",
            "Where the model must learn",
            "The network decides whether to call the executor, what to compute and how to read the result.",
        )
        + charts.inference(origin)
        + caption(
            "At depth three one more shared pass can process the return. Every depth can read the result through the causal suffix."
        )
        + topic(
            "Address repair has a limit",
            "A learned selector and a second refinement can change which earlier values an instruction reads. Neither can change its opcode. The same two correct operands can still yield a sum where an ordered difference was requested.",
        )
        + table(
            ("Parameters", "Inherited network", "Existing refiner and clock additions", "Total"),
            [("Trainable", number(a["retained"]), number(added), number(size["parameters"]))],
        )
        + caption(
            f"All {size['leaves']} model tensors and the optimizer state come from the original migration. The network receives no reference program or task label at deployment."
        )
    )


def lineage_chart(start, end):
    body = ""
    for u, v, y in ((60, 643, 135), (60, 643, 44)):
        body += line(u, y, v, y, LINE, 2)
    body += (
        line(60, 44, 60, 135, LINE, 2)
        + line(311, 135, 311, 225, TEAL, 2)
        + line(311, 225, 643, 225, TEAL, 2)
    )
    for x, y, label, subtitle, tone in (
        (60, 135, "40,783", "Fallback", SOFT),
        (311, 135, number(start), "Migrated origin", TEAL),
        (643, 44, number(end), "III.1 extension", SOFT),
        (643, 135, number(end), "III.2", SOFT),
        (643, 225, number(end), "III.3 goal", TEAL),
    ):
        body += (
            dot(x, y, 6, tone)
            + txt(x, y - 14, label, tone, 16, "middle", 650)
            + txt(x, y + 25, subtitle, tone, 13, "middle", 600)
        )
    body += txt(310, 37, "Original extension schedule", SOFT, 13, "middle")
    body += txt(183, 123, "Binding", SOFT, 13, "middle")
    body += txt(470, 123, "Deliberation", SOFT, 13, "middle")
    body += txt(470, 213, "Revised curriculum", TEAL, 13, "middle", 600)
    return svg(
        263,
        body,
        "The qualified parent branches to the III.1 extension and Binding. Both newer endpoints share Binding's migrated origin. Lengths are schematic.",
    )


def design_page(d, base):
    start = base["incoming"]["update"]
    end = base["work"]["update"]
    require((start, end) == (49161, 76369) and d["steps"] == end - start)
    return (
        header(
            "Design",
            "The comparison starts before training",
            "The 49,161 checkpoint already contains the complete III.2 migration. We restored it for III.3, with the optimizer and the next batch intact. The failed III.2 endpoint remained frozen.",
        )
        + lineage_chart(start, end)
        + caption(
            "Numbers are cumulative optimizer applications. Spacing is schematic. The III.3 endpoint is planned. The design holds cumulative text exposure fixed at 76,369. The original control has a different procedural history."
        )
        + topic(
            "What the matched comparison estimates",
            f"III.2 and III.3 share all work to the fork. Each then receives {number(d['matching_text_batches'])} natural batches of 4,096 targets in the same order, and {number(d['changed'])} different procedural batches in the same slots. Both use the same recurrent depths and learning-rate fractions. The primary contrast estimates the combined intervention on this trajectory.",
        )
        + topic(
            "Why the earlier controls matter",
            "The equal-exposure III.1 extension supplies the original statistical comparisons. It predates the refiner and the expanded time features. The revised 40,783 checkpoint provides the qualified fallback. Its earlier stopping point makes a difference from that model harder to interpret.",
        )
        + note(
            "A single seed permits a paired comparison of scenarios. It cannot estimate variation over random initializations or separate the effects of wording, label support and practice allocation.",
            True,
        )
        + caption(
            documentation("COMPOSITIONAL_PROTOCOL", "Prospective protocol")
            + " · "
            + documentation("RETENTION_RESULTS", "Qualified parent")
            + " · "
            + documentation("DELIBERATION_RESULTS", "Historical comparison")
        )
    )


def routing_page(d):
    tables = d["audit"]["tables"]
    rule = d["audit"]["coverage"]["word_rule"]
    group = tables["focused/give_only"]["counts"]["1"]
    require(group["direct"] == group["call"] and d["audit"]["distinct"]["routing_groups"] == 676)
    return (
        header(
            "Curriculum",
            "The same directive can ask for either task",
            "In the earlier focused examples every direct request contained the same phrase and every calculation omitted it. That shortcut made the question answerable before inspecting the facts.",
        )
        + charts.routing(d)
        + topic(
            "A controlled change in meaning",
            f"Each group now holds names, facts, numbers, metadata, directives and note placement fixed. Each of two irrelevant labels appears with both retrieval and calculation. Of the focused requests using “Give only”, {group['direct']} were direct and {group['call']} required a program.",
        )
        + topic(
            "What the model could still exploit",
            f"The matched groups are a subset of the {number(rule['total'])} routing decisions. Choosing the in-sample majority separately for each literal count reaches {tables['routing/literal_count']['accuracy']:.1%} overall. An analyst told the family reaches {tables['routing/family']['accuracy']:.1%}. The family tag is hidden, though the text can reveal the kind of question.",
        )
        + caption(
            "The figure reports a fixed lexical rule on training material. It does not measure the model. The upper two rows use different conditional denominators. The final row scores the whole routing stream, excluding supplied returns."
        )
    )


def capacity_page(d):
    a = d["audit"]["coverage"]
    c = d["counts"]
    n = a["writes"]["8"]
    by_depth = [c[f"bounded/{depth}"] for depth in (1, 2, 3)]
    require(sum(by_depth) == n == 430)
    return (
        header(
            "Teacher interface",
            "The eighth instruction becomes reachable",
            "The bounded decoder could already run eight writes. The old training encoder always kept one of those slots for an explicit halt. It therefore rejected every full program.",
        )
        + charts.capacity(d)
        + topic(
            "Where supervision ends",
            "A shorter program teaches the next opcode to halt. An eight-write program fills the last slot with its real opcode and addresses. Execution ends at the existing bound. For binary instructions the difference is 22 labels at seven writes and 24 at eight. Nothing asks the writer to emit a ninth instruction.",
        )
        + topic(
            "Coverage and remaining imbalance",
            f"Depths one, two and three saw {by_depth[0]}, {by_depth[1]} and {by_depth[2]} full programs. The table covers reductions only. Across all required tasks, {ratio(a['writes']['1'], c['calls'])} programs still need just one write.",
        )
        + caption(
            "Each required program passed a label round trip through the legal decoder and a separate run in the bounded executor. That check establishes target reachability. The endpoint test asks whether the model can generate the program itself."
        )
    )


def problem_page(old):
    a = old["research"]["registered"]["summary"]
    outcomes = [arm["cells"]["all/required"] for arm in (a["control"], a["candidate"])]
    prior = old["research"]["candidate"]["audit"]["all/autonomous"]
    require(
        outcomes[1]["strict"] == 466 and outcomes[1]["historical"] == 555 and prior["removed"] == 89
    )
    example = (
        rect(5, 4, 690, 175, PAPER, 6)
        + txt(24, 32, "One record, three tasks", INK, 17, "start", 650)
        + txt(24, 60, "Suppose a record lists A, B and C, then revises B to a new value.", SOFT, 15)
        + txt(24, 100, "Retrieve B as first reported", INK, 15, "start", 550)
        + txt(391, 100, "Copy the earlier B", TEAL, 15, "start", 650)
        + txt(24, 128, "Subtract A from the current B", INK, 15, "start", 550)
        + txt(391, 128, "Compute B revised − A", TEAL, 15, "start", 650)
        + txt(24, 156, "Subtract the current B from A", INK, 15, "start", 550)
        + txt(391, 156, "Compute A − B revised", TEAL, 15, "start", 650)
    )
    return (
        header(
            "Question",
            "Which numbers belong in the answer?",
            "A short correction can change the answer to one question and leave another untouched. Even the two numbers needed for a subtraction can stay the same when their roles reverse.",
        )
        + svg(184, example, "The same record permits retrieval and both directions of subtraction.")
        + caption("Illustration only. Each name points to a distinct quantity.")
        + topic(
            "What the previous experiment established",
            "III.2 solved all 896 crossed arithmetic problems. It still struggled to choose the right operation and facts when several names or revisions competed for attention.",
        )
        + legend((SOFT, "III.1 extension"), (TEAL, "III.2"))
        + bars(
            [
                (
                    "Complete state cells",
                    a["control"]["autonomous"]["solved"],
                    a["candidate"]["autonomous"]["solved"],
                    192,
                ),
                ("Strict computations", *[v["strict"] for v in outcomes], 1408),
                (
                    "Strict list calculations",
                    *[
                        v["cells"]["chain/required"]["strict"]
                        for v in (a["control"], a["candidate"])
                    ],
                    512,
                ),
            ]
        )
        + caption(
            "Independent development assessment at equal text exposure, before III.3. A state cell requires success under two names and two displays. The other bars count individual requests."
        )
        + topic(
            "The hypothesis",
            "Varying wording, corrections, time and program length within linked requests may improve transfer. We test whether the model can use familiar ingredients in new combinations.",
        )
        + note(
            "III.2 received credit on 555 independent calculations under the older score. Changing the inputs disproved 89 accepted programs. The strict count was 466. This study records both scores.",
            True,
        )
    )


def roles_page(d):
    tables = d["audit"]["tables"]
    read = tables["state/read"]["counts"]
    change = tables["state/newest"]["counts"]
    last = tables["state/last_literal"]["counts"]
    sides = tables["state/opcode_side"]["counts"]
    tasks = tables["integrated/downstream"]["counts"]
    require(
        read["True"] == {"current": 454, "original": 454}
        and read["False"] == {"current": 906, "original": 906}
        and len(tasks) == 4
        and all(v == {"0": 169, "2": 169, "3": 169, "4": 169} for v in tasks.values())
    )
    data = []
    for label, op in (("Sum", "2"), ("Ordered difference", "3"), ("Product", "4")):
        row = sides[op]
        data.append(
            (
                label,
                number(row["0"]),
                number(row["1"]),
                number(row["2"]),
                number(row.get("both", 0) + row.get("neither", 0)),
                number(sum(row.values())),
            )
        )
    return (
        header(
            "Curriculum",
            "Holding the facts fixed",
            "A correction about a third account should leave a calculation on the first two intact.",
        )
        + legend((SOFT, "Uses the revised value"), (TEAL, "Uses the final literal in the prompt"))
        + bars(
            [
                (
                    name.title() + " values",
                    change[name].get("1", 0),
                    last[name]["1"],
                    sum(change[name].values()),
                )
                for name in ("original", "current")
            ],
            pitch=61,
        )
        + caption(
            "Overlapping counts on record calculations. Distractors can separate the last literal from the revision."
        )
        + topic(
            "Address and operation must agree",
            "For 454 of 1,360 direct lookup pairs a correction changes the answer. For 906 pairs both dates give the same answer. Calculations vary which operand changes.",
        )
        + table(("Record calculation", "Left", "Right", "Other", "Repeated role", "Total"), data)
        + caption(
            "Left and right refer to operand roles. Repeated references use the same key twice."
        )
        + topic(
            "A clock can change the input to an operation",
            "III.2 always added in this family when time was available. The native task required multiplication. III.3 pairs each time condition with four tasks.",
        )
        + table(
            ("Elapsed condition", "Lookup", "Sum", "Difference", "Product"),
            [
                (name, *[number(tasks[str(i)][op]) for op in ("0", "2", "3", "4")])
                for i, name in enumerate(("Before", "At equality", "After", "Missing"))
            ],
            "compact",
        )
        + caption(
            "With time missing, all four tasks call for an unknown answer. Strict and inclusive tests differ at equality."
        )
        + note("Clock features are unchanged. Detecting presence alone cannot locate a threshold.")
    )


def natural_page(d):
    s = d["corpus"]
    section = s["intervals"]["matched"]
    total = sum(r["targets"] for r in section.values())
    docs = sum(r["documents"] for r in section.values())
    top = section["python"]
    chunks = sum(r["chunks"] for r in s["sample"].values())
    repeated = sum(r["repeated"] for r in s["sample"].values())
    require(
        d["natural"] == d["compare_text"]["extension"] == d["compare_text"]["deliberation"]
        and total == d["added_targets"] == 100298752
        and docs == 62389
        and sum(r["n"] for r in s["sample"].values()) == 360
        and chunks == 32717
        and repeated == 33
        and not s["exact_repeats"]
        and not s["dev_overlap"]
    )
    rows = []
    for k, v in sorted(section.items(), key=lambda item: -item[1]["targets"]):
        require(s["intervals"]["remaining"][k]["targets"] > 0)
        rows.append(
            (
                k.title(),
                number(v["targets"]),
                f"{v['targets'] / total:.1%}",
                number(v["documents"]),
                number(v["groups"]),
                f"{v['top5'] / v['targets']:.1%}",
            )
        )
    return (
        header(
            "Natural text",
            "An identical stream at every text step",
            "The three schedules share text batches of four contexts with 1,024 targets each. Promotion requires language retention.",
        )
        + table(("Domain", "Targets", "Share", "Documents", "Groups", "Top five"), rows)
        + caption(
            "Top five gives the share of a domain’s targets from its five largest source groups."
        )
        + topic(
            "Source concentration",
            f"The five largest Python groups account for {number(top['top5'])} targets. Matching the order preserves this concentration. Language intervals use document groups.",
        )
        + topic(
            "Duplicate checks",
            f"Index checks found no exact document repeats or development overlap. In the prefixes of 360 sampled documents, {repeated} of {number(chunks)} short chunks repeated within a sample. Python supplied {s['sample']['python']['repeated']} of them. These checks can miss near duplicates and do not assess factual quality.",
        )
        + topic(
            "The label budget",
            "Matching presentations, routes and supplied returns still allows answer lengths and field counts to vary.",
        )
        + table(
            ("Procedural supervision", "III.2", "III.3", "Change"),
            [
                (
                    label,
                    number(d["previous"][k]),
                    number(d["counts"][k]),
                    f"{d['counts'][k] / d['previous'][k] - 1:+.2%}",
                )
                for k, label in (
                    ("rows", "Presentations"),
                    ("assistant", "Assistant tokens"),
                    ("fields", "Program fields"),
                    ("places", "Reader positions"),
                )
            ],
            "compact",
        )
        + caption(
            "The optimizer uses the actual label counts of each four-microbatch update. The routing token and final stop are already included in the assistant objective."
        )
    )


def native_counts(panel):
    z = panel["counts"]
    return (
        report.review.clean_numeric(panel),
        panel["families"]["records"]["joint"],
        z["false"],
        z["joint"],
        panel["verified"]["exact"],
    )


def incoming_page(origin, qualification):
    rows = []
    old = load("iii-deliberation-baseline")["panels"]
    deltas = []
    for name, short in (("standard", "Standard"), ("transfer", "Transfer")):
        a = old[name]["transition"]
        b = origin["panels"][name]
        for label, v in (("Binding", a), ("Migrated", b)):
            rows.append((short + " · " + label, *map(number, native_counts(v))))
        changes = origin["comparisons"][name]["binding"]["pairs"]
        for target, title in (("numeric", "retrieval"), ("current", "current")):
            z = changes[target]
            r = z["rows"]
            left, right = z["roots"]["interval"]
            deltas.append(
                (
                    short + " · " + title,
                    number(r["gains"]),
                    number(r["losses"]),
                    number(r["ties"]),
                    signed(z["roots"]["delta"], 2),
                    f"[{signed(left, 2)}, {signed(right, 2)}]",
                )
            )
        require(a["language"] == b["language"])
    fork = origin["fork"]
    g = fork["engineering"]["gradients"]["bounded"]["eighth"]
    require(fork["next"] == qualification["origin_next"])
    return (
        header(
            "Starting conditions",
            "The migrated origin has its own baseline",
            "We measured the migrated checkpoint before training. The language losses match Binding exactly, even though some calculations change.",
        )
        + table(("Panel and model", "Retrieve", "Current", "False calls", "Joint", "Read"), rows)
        + caption(
            "Out of 896 clean retrievals, 128 calculations on current records, 1,216 direct requests, 1,408 required computations and 1,472 supplied returns, respectively. Joint success includes historical program support and a correct terminated answer."
        )
        + topic(
            "Change from Binding to the migrated model",
            "The Standard current total stays at 68 even though two requests switch outcomes.",
        )
        + table(("Panel and measure", "Gains", "Losses", "Ties", "Change", "95% interval"), deltas)
        + caption(
            "Changes and paired intervals in percentage points. Draws preserve entire scenarios."
        )
        + topic(
            "Native qualification",
            f"On the Apple M3 Pro the fork reproduced the next loss of {fork['next']['loss']:.7f} at depth one. The first five applied text batches matched III.2 in work, loss, gradient norm and clipping. The first scheduled procedural batch differed at 49,167.",
        )
        + stats(
            *[
                (f"{g[k]:.3f}", name)
                for k, name in (
                    ("opcode", "Opcode gradient"),
                    ("left", "Left address"),
                    ("right", "Right address"),
                )
            ]
        )
        + caption(
            "Eighth-slot gradient norms on a full-width batch before training. The incoming model chose one instruction on the tested example with a supplied marker. This check applied no update."
        )
    )


def field_guide(d):
    previous = d["independent"]
    new = d["new"]
    require(
        previous["autonomous"] == 4672
        and new["roots"] == 160
        and new["autonomous"] == 2048
        and new["ordered"] == 256
        and new["practical"] == 10
        and new["continuations"] == 4
    )
    return (
        header(
            "Evaluation design",
            "The unit of evidence is a situation",
            "Each prompt variant can test a different skill. Treating every variant as independent would overstate the amount of evidence. We draw whole situations with replacement, keeping their questions together.",
        )
        + table(
            ("Assessment", "Paired unit", "What has to survive"),
            [
                ("Native", "768 scenarios per panel", "Frozen Standard and transfer tasks"),
                ("Updated records", "32 scenarios", "Six cells per scenario, four variants each"),
                ("New differences", "64 account scenarios", "Both directions in both displays"),
                ("Language", "168 document groups", "Same targets across seven domains"),
            ],
            "left",
        )
        + topic(
            "Two locked references",
            "The original development gates still compare with the III.1 extension. The main matched comparison uses III.2. Pooled and Python bits per byte may rise by at most 1% against either control. We keep the earlier foundation, retention, arithmetic and companion checks.",
        )
        + topic(
            "A stricter test of transfer",
            "The historical independent panel has 4,672 autonomous requests. A successful state cell must solve all four renaming and display variants. The gate requires at least 96 of 192 complete cells and a gain of ten percentage points against the extension. Both autonomous and supplied-marker lower bounds must be positive. Irrelevant edits, reading and latency have separate safeguards.",
        )
        + topic(
            "A separate claim for unfamiliar wording",
            "We reserved 2,048 additional autonomous requests before training. The confirmatory contrast uses all 256 ordered differences. It pairs each model’s strict success on the same request, then resamples 16 whole accounts within each of four wording strata. Its lower bound against III.2 must exceed zero.",
        )
        + note(
            "Each registered interval uses 2,000 draws. The new contrast takes the sorted values at indices 50 and 1,950. The limits describe scenario variation for these checkpoints. They give no estimate of variation across training seeds."
        )
        + caption(
            documentation("COMPOSITIONAL_PROTOCOL", "Registered criteria")
            + " · "
            + documentation("GENERALIZATION", "Development panels")
            + " · The protected final evaluation remained sealed."
        )
    )


def proof_page(previous):
    evidence = previous["research"]["candidate"]["audit"]["all/autonomous"]
    correct = evidence["strict"]
    require(
        evidence["registered"] == 555
        and correct == 466
        and evidence["removed"] == 89
        and not evidence["added"]
    )
    body = ""
    for j, (title, info) in enumerate(
        (
            ("Call", "The model invokes the writer on this request."),
            ("Execution", "The bounded machine returns the expected integer."),
            ("Proof", "The selected program has the required meaning."),
            ("Answer", "The model writes that answer and ends the turn."),
        )
    ):
        y = j * 55 + 4
        body += rect(0, y, 700, 49, MINT if j == 2 else PAPER, 5)
        body += dot(23, y + 24, 12, TEAL) + txt(23, y + 29, str(j + 1), "#fff", 14, "middle", 650)
        body += txt(48, y + 29, title, INK, 16, "start", 650) + txt(180, y + 29, info, INK, 15)
    return (
        header(
            "Program verification",
            "A right number can hide a wrong program",
            "A short list makes it possible to guess the largest entry by copying the final one. Changing a different entry can disprove that strategy even if the original reply was exact.",
        )
        + svg(224, body, "Four conditions for a strict autonomous success.")
        + caption(
            "Every condition is checked on a single saved response. A correct answer after an unnecessary call does not count as clean retrieval."
        )
        + topic(
            "What qualifies as proof",
            "The selected instructions must equal the reference or yield an equivalent expression under a restricted set of rules. The comparison preserves individual literal addresses and checked arithmetic that can overflow. Pure minima and maxima can traverse the list in another order. A sum of signed integers may overflow if regrouped.",
        )
        + topic(
            "Where counterexamples enter",
            "For a different expression we test changed inputs, ties and signed integer limits with the same bounded executor. A disagreement disproves equivalence. A finite set of agreements cannot establish it. Neither a declined calculation nor an incorrect execution earns strict credit.",
        )
        + topic(
            "Separating the stages",
            "A supplied marker forces invocation, measuring whether the writer can produce a valid solution. A verified return bypasses both routing and program selection to test reading. An opposite return changes the supplied value while keeping the prompt fixed.",
        )
        + note(
            f"The earlier independent panel illustrates why this matters. Its {evidence['registered']} accepted III.2 calculations included {evidence['removed']} disproved programs. The comparison uses all {correct} strict successes as the baseline."
        )
        + caption(
            documentation("PROGRAM_AUDIT", "Program equivalence")
            + " · "
            + reference("scripts/iii_program_audit.py", "Rules and counterexamples")
        )
    )


def methods(d, origin, qualification):
    previous = load("iii-deliberation-result")
    base = load("iii-deliberation-preparation")
    return [
        ("Motivation", problem_page(previous)),
        ("Matched histories", design_page(d, base)),
        ("Computation path", path_page(base, origin)),
        ("Origin and qualification", incoming_page(origin, qualification)),
        ("Routing contrasts", routing_page(d)),
        ("State and elapsed time", roles_page(d)),
        ("Learning full programs", capacity_page(d)),
        ("Exposure and text", natural_page(d)),
        ("Decision criteria", field_guide(d)),
        ("Evidence of computation", proof_page(previous)),
    ]


CSS = (
    layout.CSS
    + """
h2{font-size:35px;letter-spacing:-.86px}
table tr{break-inside:avoid}
footer a{font-size:12px}
"""
)
LAYOUT = """
<script>
function checkLayout() {
  const inPage=(el,left,right)=>{
      const pos=el.getBoundingClientRect();
      return pos.right<=right+3 && pos.left>=left-3;
  };
  for(const s of document.querySelectorAll('section')){
    const main=s.querySelector('main'), foot=s.querySelector('footer').getBoundingClientRect();
    const box=main.getBoundingClientRect(), extra=box.bottom-foot.top+10;
    const bad=[...main.querySelectorAll('svg text,table,td,p,aside,a,h2,h3,code')].filter(
      el=>!inPage(el,box.left,box.right));
    s.dataset.spare=Math.floor(-extra);
    if(bad.length) s.dataset.problem=bad.map(el=>el.textContent.slice(0,40)).join('|');
    s.classList.toggle('bad-fit',extra>0 || bad.length>0);
    const flag=s.querySelector('footer span');
    if(s.classList.contains('bad-fit')) flag.textContent="LAYOUT OVERFLOW";
  }
}
window.addEventListener('load',checkLayout);
window.addEventListener('beforeprint',checkLayout);
</script>"""


def typeset(parts):
    require(len(set(t for t, _ in parts)) == len(parts))
    pages = []
    for i, (title, body) in enumerate(parts, 1):
        kind = "cover" if i == 1 and "<h1>" in body else ""
        pages.append(
            f'<section id="page-{i}" class="{kind}"><header><strong><i></i>Cahokia</strong>'
            f"<span>{escape(title)}</span><span>III.3 &nbsp; / &nbsp; Research</span></header>"
            f"<main>{body}</main><footer><span>Compositional Generalization</span>"
            '<a href="#page-2">Contents</a>'
            f"<b>{i:02} &nbsp; / &nbsp; {len(parts):02}</b></footer></section>"
        )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>Cahokia III.3 — Compositional Generalization</title>"
        f"<style>{CSS}</style></head><body>" + "".join(pages) + LAYOUT + "</body></html>"
    )


def literature_page():
    def cite(key, label):
        return f'<a href="https://arxiv.org/abs/{key}">{label}</a>'

    return (
        header(
            "Methods in context",
            "Testing combinations separately from recall",
            "A model can learn the words in a task and still fail to recombine their meanings. Four earlier lines of work motivate the comparison and help define its limits.",
        )
        + topic(
            "Familiar pieces in unfamiliar combinations",
            cite("1711.00350", "Lake and Baroni (2018)")
            + " used command sequences to separate several kinds of generalization. Here a familiar operation can appear with new verbs, reversed roles, renamed entities and edited facts. The paired display test asks whether a correct result survives a change that preserves meaning.",
        )
        + topic(
            "How the data are split",
            cite("1912.09713", "Keysers et al. (2020)")
            + " constructed splits that preserve familiar constituents while increasing divergence in how they combine. Our split uses designated families, reserved arithmetic pairs and exact prompt exclusions. We did not optimize a divergence measure. Familiar fragments can remain in the new requests.",
        )
        + topic(
            "Repeated computation",
            cite("1807.03819", "Dehghani et al., Universal Transformers (2019)")
            + " studied recurrence over representations with shared parameters. Cahokia uses a fixed mixture of three depths and a scheduled program commitment. Changing commitment on frozen weights measures a timing effect. It cannot isolate what the same model would have learned with a different schedule.",
        )
        + topic(
            "Learning a bounded program",
            cite("1611.01989", "Balog et al., DeepCoder")
            + " used learned predictions to guide program search. Cahokia directly selects instructions from a bounded vocabulary. It has one dispatch and no search over repairs. The equivalence checker tests the selected program during assessment. It never changes that program or chooses an answer.",
        )
        + note(
            "Cahokia combines a recurrent language model, a learned call marker, a writer and operand selector, a bounded WebAssembly module and a learned numerical reader. III.3 changes the examples and supervision around those components."
        )
        + caption(
            reference("docs/architecture.md", "Model and attribution")
            + " · "
            + documentation("COMPOSITIONAL_PROTOCOL", "Prospective comparison")
            + " · "
            + reference("scripts/compositional/teacher.py", "Full-capacity supervision")
        )
    )


def stop_page():
    """Show exactly what was covered before the first interrupted restoration."""
    from scripts import iii_compositional_progress as observations

    halted = report.public("progress")["stops"][:2]
    first, second = halted
    applied, durable = first["applied"], first["durable"]
    saved = list(first["serialized"])
    earlier = saved[-2][0]
    require(
        [x["id"] for x in halted] == [471, 472]
        and all(x["pending"] == 381 and x["checkpoint"] == first["checkpoint"] for x in halted)
        and second["start"] == second["applied"] == applied
        and not second["serialized"]
        and earlier < durable < applied
    )
    new, old = map(observations.position, (applied, durable))
    jobs = (new.text_steps - old.text_steps, new.event_steps - old.event_steps)
    require(sum(jobs) == first["pending"])

    def pos(n):
        return 67 + (n - earlier) * 546 / (applied - earlier)

    a, b, c = map(pos, (earlier, durable, applied))
    art = rect(a, 75, b - a, 16, TEAL, 2) + rect(b, 75, c - b, 16, RUST, 2)
    for x, update, label, tone in (
        (a, earlier, "Rollback", TEAL),
        (b, durable, "Newest save", TEAL),
        (c, applied, "Applied", RUST),
    ):
        art += line(x, 45, x, 100, tone, 1.8) + txt(x, 22, number(update), INK, 20, "middle", 700)
        art += txt(x, 39, label, SOFT, 13, "middle", 500)
    art += txt(
        (a + b) / 2,
        118,
        f"{number(durable - earlier)} updates covered by the new save",
        TEAL,
        14,
        "middle",
        600,
    )
    art += txt((b + c) / 2, 118, f"{first['pending']} to restore", RUST, 14, "middle", 600)
    rows = []
    for r in halted:
        require(all(s - r["first_swap_mib"] > 1024 for s in r["last_two_swap_mib"]))
        rows.append(
            (
                r["id"],
                f"{r['seconds']:,.3f}",
                number(r["samples"]),
                f"{r['first_swap_mib']:,.2f}",
                f"{r['max_swap_mib']:,.2f}",
                f"{r['sampled_memory'] / 2**30:.2f}",
            )
        )
    return (
        header(
            "Recovery",
            "A checkpoint and a journal can disagree on progress",
            "The resource guard halted training between scheduled saves. The last published model and optimizer were intact. The application journal was further ahead.",
        )
        + svg(135, art, "Rolling checkpoints and recorded steps after the first resource stop.")
        + caption(
            "The stop occurred before a new checkpoint could cover the final part of the journal. A status message can also lag the journal."
        )
        + table(("Row", "Seconds", "Samples", "Swap start", "Swap max", "MLX GiB"), rows)
        + caption(
            "Swap in MiB. Each maximum covers retained telemetry only. The sample that raises a guard exception is not appended."
        )
        + topic(
            "A second stop while restoring",
            "The last two stored swap observations in each operation exceeded its starting value by more than 1,024 MiB. No heat or power warning appeared in those samples. Other large workloads were active on the Mac. Their individual effects are unknown.",
        )
        + topic(
            "Counting a replay",
            f"The missing state covered {jobs[0]} text and {jobs[1]} procedural applications. Both stopped attempts retained the same journal head. The original replay gate required exact work IDs, losses, learning rates, gradient summaries and clipping at every step. Rows 473 and 474 failed that check. The next page explains how the trajectory was recovered.",
        )
        + note(
            "The campaign pays for every attempt. Only the original, unique updates contribute exposure or enter the synchronized timing blocks."
        )
        + caption(
            documentation("OPERATIONS", "Guard stop recovery")
            + " · "
            + reference("docs/figures/iii-compositional-progress.json", "Signed observations")
        )
    )


def numerical_page():
    """Distinguish fixed-state gradients from differences between evolving trajectories."""
    t = report.public("recovery")
    r = t["data"]
    total = sum(v["entries"] for v in r["probes"])
    embed = sum(v["groups"].get("embedding", 0) for v in r["probes"])
    largest = max(v["maximum"] for v in r["probes"])
    first = r["summary"]["first_difference"]
    exact = r["summary"]["exact"]
    records = r["summary"]["streams"]
    require(
        total == 1498
        and embed == 1480
        and exact == 29
        and first == 52337
        and all(p["norms"][0] == p["norms"][1] for p in r["probes"])
        and all(v["clip_switches"] == 0 for v in records.values())
    )
    rows = []
    for name, key in (("Text", "text"), ("Procedure", "event")):
        v = records[key]
        loss = v["loss"]
        rows.append(
            (
                name,
                v["n"],
                *[f"{loss[k]:.6f}" for k in ("before", "after", "mean_absolute", "maximum")],
            )
        )
    return (
        header(
            "Numerical reconstruction",
            "The same inputs can give different gradients",
            f"Two gradient evaluations left every model and optimizer byte unchanged. Of {total:,} differing entries across the five pairs, {embed:,} were in the embedding. The largest absolute difference was {largest:.2e}. No test identified a particular kernel.",
        )
        + '<div style="margin:8px auto 0;width:90%">'
        + charts.recovery(r)
        + "</div>"
        + topic(
            "After the first difference",
            f"On the evolving trajectory only {exact} of 381 steps matched all original summaries. The first different norm appeared at {first:,}. The first different loss followed one step later. Whether to clip agreed every time.",
        )
        + table(("Loss", "Steps", "Original", "Recovered", "Mean |Δ|", "Max |Δ|"), rows)
        + caption(
            "Row 475 used the same native stepper, labels, rates and depths. Both journals are retained. The original, unsaved tensors cannot be compared. All subsequent results use the one recovered trajectory. "
            + reference("docs/figures/iii-compositional-recovery.json", "Reconciliation record")
        )
    )


def observations():
    """Replay the exact three pairs available when the second AC stop closed."""
    from scripts import iii_compositional_health as health

    periodic = report.public("recovery")["data"]["interim"]["periodic"]
    stops = {r["id"]: r for r in report.public("progress")["stops"]}
    periodic = [*periodic, *stops[476]["periodic"]]
    control = health.historical()
    pairs = [(health.nearest(control, r["update"]), r) for r in periodic]
    require([r["update"] for c, r in pairs] == [50365, 51922, 53399])
    for c, r in pairs:
        require(r["nearby"] == c["update"])
        health.verify(r, control)
    return pairs, stops


def changes(r, task):
    rows = [v for k, v in r["paired"].items() if k.startswith(task + "/")]
    a, b, g, lost, t, n = (
        sum(v[k] for v in rows) for k in ("before", "after", "gains", "losses", "ties", "n")
    )
    require(n == g + lost + t and b - a == g - lost and 0 <= b - g <= t)
    return a, b, g, lost, t, n


def switching_chart(r):
    a, b, g, lost, t, n = changes(r, "direct")
    require((a, b, g, lost, t, n) == (10, 10, 5, 5, 8, 18))
    parts = (
        ("Both correct", b - g, TEAL),
        ("Only III.3", g, "#2c6384"),
        ("Only III.2", lost, RUST),
        ("Neither correct", n - b - lost, SOFT),
    )
    body = ""
    j = 0
    for label, count, color in parts:
        x = 7 + j * 38
        for _ in range(count):
            body += rect(7 + j * 38, 22, 33, 43, color, 3)
            j += 1
        body += txt(x, 86, label, INK, 13, "start", 550) + txt(
            x, 107, f"{count} of {n}", color, 15, "start", 650
        )
    require(j == n)
    return svg(
        120,
        body,
        "Five jointly correct, five gained, five lost and three jointly missed on direct requests.",
    )


def screen_page(pairs):
    old, new = pairs[-1]
    require(
        [r["joint"] for _, r in pairs] == [14] * 3 and [r["false"] for _, r in pairs] == [0, 4, 0]
    )
    require(new["paired"]["required/register"]["after"] == 4 and new["exact"] == 24)
    rows = []
    for c, r in pairs:
        for model, s in (("III.2", c), ("III.3", r)):
            rows.append(
                (
                    model + " · " + number(s["update"]),
                    s["clean"],
                    s["false"],
                    s["calls"],
                    s["joint"],
                    s["exact"],
                    f"{s['pooled']:.4f}",
                    f"{s['python']:.4f}",
                )
            )
    relative = {k: new[k] / old[k] - 1 for k in ("pooled", "python")}
    require(relative["pooled"] < 0 < relative["python"])
    return (
        header(
            "Repeated development checks",
            "The same score can hide different mistakes",
            "Each model solved ten of eighteen direct requests on the third check. Only five successes were common to both models. Each rectangle below represents one matched request.",
        )
        + switching_chart(new)
        + caption(
            "Clean direct success requires an exact answer with no computation call. The display groups requests by outcome. It does not represent their presentation order."
        )
        + topic(
            "Three views of the same twelve situations",
            "Each III.3 measurement is paired with the nearest III.2 measurement by update. The checks followed the validation clock, so their update numbers differ.",
        )
        + table(
            ("Model · update", "Direct", "False", "Calls", "Joint", "Read", "Pooled", "Python"),
            rows,
            "compact",
        )
        + caption(
            "Direct and false calls out of 18. Required calls and joint successes out of 23. Joint success needs a robust calculation and exact answer. Read counts exact answers after 24 supplied returns. Language scores are bits per byte, lower is better."
        )
        + topic(
            "Signals to test at the endpoint",
            f"The third check showed {abs(relative['pooled']):.2%} lower pooled loss and {relative['python']:.2%} higher Python loss. Four unnecessary calls in one time scenario disappeared. Register arithmetic recovered to four of four. The gains on a reduction and a revised sum did not persist.",
        )
        + note(
            "All three checks gave III.3 fourteen joint successes. Repetition, few situations and the historical program scorer limit the inference. No training choice is based on these scores.",
            True,
        )
        + caption(
            documentation("COMPOSITIONAL_TRAINING", "Health checks")
            + " · "
            + reference("scripts/iii_compositional_health.py", "Pairing and success rules")
        )
    )


def learning_page():
    r = report.public("recovery")["data"]
    d = r["interim"]
    windows = d["early"]
    rows = []
    for k, label in (
        ("opcode", "Opcode and halt"),
        ("left", "Left address"),
        ("right", "Right address"),
        ("routing", "Route"),
        ("direct", "Direct tokens"),
        ("returned", "Returned tokens"),
        ("termination", "Termination"),
    ):
        a, b = [v[k] for v in windows["candidate"][:2]]
        before, after = [v[k]["mean"] for v in windows["previous"][:2]]
        rows.append(
            (
                label,
                number(a["n"]),
                number(b["n"]),
                f"{a['mean']:.5f}",
                f"{b['mean']:.5f}",
                f"{b['mean'] / a['mean'] - 1:+.1%}",
                f"{after / before - 1:+.1%}",
            )
        )
    text = windows["candidate"][-1]["natural"]
    control = windows["previous"][-1]["natural"]
    old, new = r["original"]["natural"], r["actual"]["natural"]
    require(text["n"] == control["n"] == 13000704 and old["n"] == new["n"] == 343 * 4096)
    effective = (text["nll"] - old["nll"] + new["nll"]) / text["n"]
    return (
        header(
            "Training objectives",
            "Program losses fell faster than routing loss",
            "The first two windows each span 1,600 applications. Program and address losses fell more rapidly than routing loss. The training tasks and their label counts changed between windows.",
        )
        + table(
            ("Objective", "Labels 1", "Labels 2", "Loss 1", "Loss 2", "III.3 Δ", "III.2 Δ"), rows
        )
        + caption(
            "Each loss is summed negative log likelihood divided by the number of supervised labels. Changes are relative to the first window. Returned tokens and termination overlap. III.2 had a different mix of procedural targets."
        )
        + topic(
            "Scope of the training comparison",
            "The table uses the original journal for 49,162–50,761 and 50,762–52,361. The second window includes 54 positions later re-executed after the swap stop. The relative losses describe learning on the presented examples. They cannot establish a change in generalization.",
        )
        + topic(
            "The same natural documents",
            f"Through 52,688, both models trained on the same {number(text['n'])} natural targets. Replacing the losses of the lost 343 text batches with the corresponding losses on the restored path gives the third value below.",
        )
        + stats(
            (f"{control['mean']:.5f}", "III.2 text loss"),
            (f"{text['mean']:.5f}", "III.3 as first recorded"),
            (f"{effective:.5f}", "III.3 recovery path"),
        )
        + note(
            "Near-equal loss on the training text leaves an open question. The endpoint language test evaluates held-out documents, including a separate Python slice."
        )
        + caption(
            reference(
                "docs/figures/iii-compositional-recovery.json", "Original and restored losses"
            )
            + " · "
            + documentation("PERFORMANCE", "Timing and recovery")
        )
    )


def power_stop_page(stops):
    a, b = stops[476], stops[478]
    c = b["abandoned"]
    require(
        a["continuity"] == b["continuity"]
        and a["checkpoint"] == b["checkpoint"]
        and a["pending"] == b["pending"] == 593
        and c["positions"] == 0
        and c["on_ac"] is False
        and c["through"] == 54127
        and c["first_difference"] == 53807
        and c["exact"] == 84
    )
    first = c["streams"]
    art = ""
    for y, title, amount, color in (
        (32, "Pending after AC loss", a["pending"], SOFT),
        (79, "Re-executed before stop", c["count"], RUST),
        (126, "Newly saved", 0, TEAL),
    ):
        art += txt(3, y + 6, title, INK, 15, "start", 550)
        art += rect(218, y - 10, 411, 21, PAPER, 3)
        if amount:
            art += rect(218, y - 10, 411 * amount / a["pending"], 21, color, 3)
        art += txt(682, y + 6, number(amount), color, 16, "end", 650)
    return (
        header(
            "Second interruption",
            "A partial rebuild cannot restore the model",
            f"The AC guard stopped the worker with {number(a['applied'])} updates recorded and {number(a['durable'])} on disk. The prior development check was covered. Both rolling checkpoints verified.",
        )
        + svg(
            156,
            art,
            "Of 593 pending applications, 405 were re-executed on row 478. No new state was published.",
        )
        + caption(
            "These bars refer to the same 593 positions. They cannot be added. The original journal, failed attempts and their charges are retained."
        )
        + topic(
            "What the machine could reproduce",
            "After power returned, ordinary replay on row 477 reproduced 84 application summaries before the gradient norm changed. The strict comparison stopped the attempt at 53,807. It never accepted an approximate match.",
        )
        + topic(
            "What stopped the next attempt",
            f"Row 478 recorded {first['text']} text and {first['event']} procedural applications before AC disconnected again. Each matched the original work identity, learning rate, depth and label counts. The first numerical difference was again at {number(c['first_difference'])}. No partial state was promoted.",
        )
        + stats(
            (f"{c['synchronized']:.1f} s", "Synchronized work"),
            (f"{b['seconds']:.1f} s", "Charged on row 478"),
            (str(b["samples"]), "Completed AC samples"),
        )
        + caption(
            "The monitor also retained the failing battery sample separately. No new evaluation occurred in the affected interval."
        )
        + note(
            "The journal lacks the model and optimizer tensors. Recovery requires stable power, a fresh decision and a verified checkpoint after all 593 steps from 53,722.",
            True,
        )
        + caption(
            reference(
                "docs/figures/iii-compositional-progress.json", "Training and stop observations"
            )
            + " · "
            + documentation("OPERATIONS", "Power recovery and verification")
        )
    )


def contents(parts):
    items = "".join(
        f'<a href="#page-{i}"><span>{escape(name)}</span><b>{i:02}</b></a>'
        for i, (name, _) in enumerate(parts, 3)
    )
    return (
        header(
            "Reader’s guide",
            "How to read the comparison",
            "The paper separates changes in the training material, evidence about the optimizer, and tests of what the network can do with unfamiliar requests.",
        )
        + f'<nav class="index" aria-label="Contents">{items}</nav>'
        + topic(
            "Which evidence answers which question?",
            "The curriculum audit checks what the model was asked to learn. The small repeated checks can reveal broken execution or a reader collapse. Performance on fresh combinations requires the separate paired assessment.",
        )
        + topic(
            "Reproducibility",
            "Each table and diagram uses public aggregates with checked identities. The repository records the execution revisions and the exact authorized intervals. Private tensors, prompts, answers and operational receipts remain on the training machine.",
        )
        + note(
            documentation("COMPOSITIONAL_PROTOCOL", "Registered criteria")
            + " · "
            + documentation("OPERATIONS", "Public review commands")
            + " · "
            + reference("docs/figures/README.md", "Evidence index")
        )
    )


def opening(d, pairs, stops):
    a = stops[478]
    update = a["applied"]
    from scripts.deliberation import spec

    start = spec.BASE
    end = spec.END
    require(d["start"] == vars(spec.START) and d["end"] == vars(spec.FINAL))
    require((start, update, end) == (49161, 54315, 76369) and d["steps"] == end - start)
    old, new = pairs[-1]
    bar = rect(6, 44, 686, 16, "#d3e0de", 4)

    def x(u):
        return 6 + 686 * (u - start) / (end - start)

    bar += rect(6, 44, x(a["durable"]) - 6, 16, TEAL, 4)
    bar += rect(x(a["durable"]), 44, x(update) - x(a["durable"]), 16, RUST, 1)
    bar += txt(6, 27, "49,161", SOFT, 15, "start", 550) + txt(
        x(update), 27, number(update) + " applied", INK, 15, "middle", 600
    )
    bar += txt(692, 27, number(end) + " goal", SOFT, 15, "end", 550)
    bar += txt(6, 88, number(a["durable"]) + " saved", TEAL, 15, "start", 600)
    bar += txt(
        692,
        88,
        f"{(update - start) / (end - start):.1%} of planned applications recorded",
        SOFT,
        15,
        "end",
        550,
    )
    return (
        '<div class="tag">Methods and early observations · December 23, 2026</div>'
        "<h1>Compositional<br>Generalization</h1>"
        '<p class="lead">Can a recurrent language model learn when to compute, which values to use and how to order them when the wording changes?</p>'
        + stats(
            ("82.1 M", "Parameters"),
            (number(d["counts"]["rows"]), "Planned task presentations"),
            (number(d["added_targets"]), "Planned text targets"),
        )
        + svg(113, bar, "Application journal and last durable checkpoint through row 478.")
        + '<p class="summary">We kept the model, text stream and optimizer fixed. We changed how the training examples combine operations, revised facts, time and names, and taught the last legal instruction of an eight-step program.</p>'
        + paragraph(
            f"On the third small check, III.3 solved {new['joint']} of 23 calculations against {old['joint']} for III.2. Both read {new['exact']} of 24 supplied returns. There is no clear evidence of improved transfer at this point."
        )
        + note(
            "Interim evidence through row 478. Two losses of AC interrupted training and recovery. The registered 76,369 comparison is outstanding.",
            True,
        )
        + '<p class="keyline">Cahokia III.3 &nbsp; / &nbsp; Apple M3 Pro &nbsp; / &nbsp; MLX and Metal &nbsp; / &nbsp; One matched training trajectory</p>'
    )


def manuscript():
    data, origin, q = [report.public(k)["data"] for k in ("material", "origin", "qualification")]
    pairs, stops = observations()
    body = methods(data, origin, q) + [
        ("Early objectives", learning_page()),
        ("First three screens", screen_page(pairs)),
        ("Resource stop", stop_page()),
        ("Numerical recovery", numerical_page()),
        ("Interrupted rebuild", power_stop_page(stops)),
        ("Related work", literature_page()),
    ]
    return typeset(
        [("Research draft", opening(data, pairs, stops)), ("Contents", contents(body)), *body]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    if not (args.html or args.pdf) or (
        args.html and args.pdf and args.html.resolve() == args.pdf.resolve()
    ):
        parser.error("choose distinct --html and/or --pdf outputs")
    html = manuscript()
    if args.html:
        args.html.write_text(html, encoding="utf-8")
    if args.pdf:
        layout.print_pdf(html, args.pdf, args.browser)


if __name__ == "__main__":
    main()
