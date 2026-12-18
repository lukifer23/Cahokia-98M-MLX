"""Typeset the public Cahokia research draft from checked aggregate records only.

Run as a module. --html writes a single self-contained source for inspection.
--pdf invokes a local Chromium browser in a fresh profile, with no remote assets.
"""

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from shutil import which
from statistics import median
import subprocess
import tempfile

from cahokia.iii.artifacts import check
from scripts.iii_deliberation_review import clean_numeric

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/figures"
REPO = "https://github.com/lukifer23/Cahokia-98M-MLX"
SOURCES = {
    "iii-confluence-elementary-result": "d7444c81d78dfa9f3e3dd27d39ed70e6620359c474b71d1b226e9383c088545a",
    "iii-retention-development": "5719ddfb9b5abed74c67928c59703249b934fef598c248270635b30641dd62e7",
    "iii-retention-result": "03909707b725920d0fd35efa8e6eb656c9fa0b29bd3e39fb8b47769f85644d81",
    "iii-extension-training": "21b657cc6b516a7ea31d09d2808dfb580cbf2001ad0a5edeb231f85da64c720c",
    "iii-extension-result": "0e923f7b502df6c1e374ddab86d8a30480312ef67e483cbd6b073e975b682ebb",
    "iii-reduction-audit": "ad83c0b22da84d1fc81bdbaa8dac2aa286e72bbe8de2473b10a97ba3f1abbd6c",
    "iii-binding-training": "37a4e16de9d0ff2f0f5270227dc1e9cc75d929ba471ef4edd2cde422c1872b59",
    "iii-binding-coverage": "290912858f787d24c87e6d0a9de618c070a5b552f51f669652fc54d794f83027",
}
HISTORY = tuple(SOURCES)
SOURCES.update(
    {
        "iii-deliberation-result": "f214f84dcc60817f19c377647e03811e5f23ffc37be0aec71418b1beeb5364a0",
        "iii-deliberation-result-storage": "e1ac4a2b3110d80e645bdbd4e864050f7a9b75232d8ae399c983fe0b7c95b477",
        "iii-binding-storage": "fbec636168084f8b27ee0d00949b6cd911280dd9455e8a65501e36ae1d2853ed",
        "iii-deliberation-review": "3fc942413c513f57d412740495f96a318672badd1586a0ffc162aaf94f305300",
        "iii-deliberation-training": "8e05fecb96dbf39194da2ce69ca296fcad8f747e15796d18743662718791bc7a",
        "iii-deliberation-quarter": "99a0b84591e70669eac613d4b6e084889bf5ee2ecaf64155e2ea8f6ba822982a",
        "iii-deliberation-segment": "73d96063bfbb9594a9889b8da3f4eb7fcb000320468871ba0ca41b0819ae74f4",
        "iii-deliberation-observation": "7797c30356d84e8475d422e887e0e7277a3393dff4e5d7b2d4f0a874614e3667",
        "iii-deliberation-preparation": "266597601e82a2bcec7f48ee9fbb97051eb545b815cfa94a882954694004944e",
        "iii-deliberation-baseline": "0aebf4f35ef814842b4f47a81e57386b44e81394d048ed51dfe10f44130dc1f2",
        "iii-deliberation-migration": "cc24b207ddd6fc4c343eb1097d454e6b9b27ea60d2cd0f9b3fbcdef6de49a1dc",
        "iii-deliberation-qualification": "e43a83d2eaf33f72cfbf0568f4006d5c65970047b7d8414f70520b5281ba8c55",
    }
)


def load(name):
    return check(json.loads((PUBLIC / (name + ".json")).read_text()), SOURCES[name])


def require(value):
    if not value:
        raise ValueError("paper and source evidence disagree")


INK, TEAL, RUST, SOFT = "#123947", "#087970", "#b44923", "#57717b"
LINE, PAPER = "#cbdbdb", "#f3f7f5"
CSS = """
@page { margin:0;size:letter }
*{box-sizing:border-box}
body{margin:0;background:#e6ecec;color:#193b47;font:15.5px/1.37 'Helvetica Neue',Arial,sans-serif;
-webkit-print-color-adjust:exact;print-color-adjust:exact;font-variant-numeric:tabular-nums;
text-rendering:optimizeLegibility}
section{width:816px;height:1056px;margin:0 auto;background:#fff;position:relative;
padding:43px 58px 78px;break-after:page;overflow:visible}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center}
header{font-size:12px;font-weight:600;letter-spacing:1.2px;text-transform:uppercase;
border-bottom:1.5px solid #b0c7c8;padding-bottom:12px;color:#41606a}
header strong{color:#143948;letter-spacing:2.7px;font-size:13px}
header i{display:inline-block;width:11px;height:11px;background:#b44923;border-radius:50%;margin-right:8px}
footer{position:absolute;bottom:32px;left:58px;right:58px;color:#506971;
border-top:1px solid #c1d1d1;padding-top:10px;font-size:12px}
footer b{color:#123947;font-size:13px;letter-spacing:1px}
h1,h2,h3{margin:0;color:#103440}
h1,h2,.serif{font-family:Georgia,'Times New Roman',serif;font-weight:normal}
h1{font-size:61px;line-height:1.045;letter-spacing:-1.85px}
h2{font-size:38px;letter-spacing:-1.05px;line-height:1.12;margin:9px 0 13px}
h3{font-size:18px;letter-spacing:-.28px;line-height:1.25;margin:16px 0 6px}
.tag{font-weight:700;letter-spacing:1.7px;color:#a44320;text-transform:uppercase;
font-size:12px;margin:22px 0 6px}
p{margin:0 0 11px}p.lead{font-size:17px;color:#325460;line-height:1.37;margin:0 0 15px}
.caption,.refs{font-size:13.5px;line-height:1.33;color:#4e6873;margin:6px 0 10px}
.fine{font-size:14.5px;line-height:1.43}
h3+.caption{margin:2px 0 10px}
figure{margin:14px 0 12px;padding:0}
svg{width:100%;display:block;overflow:visible;font-variant-numeric:tabular-nums}
svg text{font-family:'Helvetica Neue',Arial,sans-serif}
.side{display:grid;grid-template-columns:1fr 1fr;gap:28px}
.side p{font-size:15.5px}
aside{border-left:4px solid #087970;padding:11px 16px;background:#eef6f3;margin:14px 0 0;line-height:1.34;font-size:15px}
aside strong{color:#05665f}
aside.warn{border-color:#b44923;background:#fbf3eb}aside.warn strong{color:#a1401f}
table{width:100%;border-collapse:collapse;font-size:14.5px;line-height:1.23;margin:10px 0}
th,td{text-align:right;border-bottom:1px solid #d3dfe0;padding:6px 7px;vertical-align:top}
th{color:#40616a;font-size:12.5px;letter-spacing:.25px;font-weight:600;background:#f0f5f5;border-bottom:1px solid #9cb6bb}
td:first-child,th:first-child{text-align:left}
.left td,.left th{text-align:left}
.left td:first-child{font-weight:600;color:#143949}
.compact td{padding:4px 7px;font-size:14px}
b.good{color:#076d64}b.bad{color:#a24020}
.key{display:flex;gap:20px;font-size:13px;margin:10px 0 0;color:#40616a}
.key span:before{content:'';display:inline-block;height:10px;width:10px;background:var(--c);margin-right:7px}
.stats{display:flex;margin:15px 0 8px;border-top:1px solid #b1c8ca;padding:10px 0 5px;gap:18px}
.cover .stats{margin:22px 0 10px;padding:17px 0}
section:nth-last-child(-n+2) .left td{padding:4px 7px}
section:nth-last-child(-n+2) .fine{font-size:14px;line-height:1.34}
section:last-child .keyline{font-size:14px}
.index{display:grid;grid-template-columns:1fr 1fr;column-gap:24px;margin:8px 0 12px}
.index a{padding:5px 0 6px;color:#1f5b60;border-bottom:1px solid #cfdddb;display:flex;justify-content:space-between;
gap:4px;align-items:baseline;font-size:13.6px;text-decoration:none}
.index code{letter-spacing:-.25px;color:#345566;font-size:11.9px}
.stats>div{flex:1;color:#45636c;font-size:14px;line-height:1.34}
.stats b{font-size:34px;line-height:1.22;font-weight:500;letter-spacing:-1px;display:block;color:#133845;margin:0 0 5px}
ol{padding-left:22px}li{padding-left:7px;margin:0 0 9px}li::marker{color:#087970;font-weight:bold}
a{color:#086861;text-decoration:underline;text-decoration-color:#82b4b0;text-underline-offset:2px}
code{font:13px/1.3 Menlo,Consolas,monospace}
.cover{background:#f6f6ef}
.cover .tag{margin:38px 0 16px}
.cover .lead{font-size:20px;margin-top:18px;max-width:670px}
.cover .summary{font:21px/1.43 Georgia,serif;color:#183b46;margin-top:15px}
.cover .keyline{font-size:13px;color:#425e67;margin-top:20px}
.cover .stats b{font-size:39px}
.toc{color:#087970;text-transform:uppercase;letter-spacing:1.2px;font-weight:600;font-size:11.5px}
@media screen {section{margin:24px auto;box-shadow:0 6px 24px #132e3820}}
@media print {.bad-fit{outline:8px solid red}.bad-fit header:after{content:"LAYOUT OVERFLOW"}}
"""


def txt(x, y, label, color=INK, size=14, anchor="start", weight=400):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
        f'font-weight="{weight}" font-size="{size}">{escape(str(label))}</text>'
    )


def rect(x, y, w, h, c, r=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>'


def line(x, y, u, v, c=LINE, w=1, dash=""):
    return f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>'


def dot(x, y, r=4, c=TEAL):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'


def svg(h, body, label):
    return f'<svg viewBox="0 0 700 {h}" role="img" aria-label="{escape(label)}">{body}</svg>'


def legend(*items):
    require(all(c.startswith("#") and not t.startswith("#") for c, t in items))
    return (
        '<div class="key">'
        + "".join(f'<span style="--c:{c}">{t}</span>' for c, t in items)
        + "</div>"
    )


def table(headers, data, style=""):
    head = "".join(f"<th>{x}</th>" for x in headers)
    rows = "".join("<tr>" + "".join(f"<td>{n}</td>" for n in cells) + "</tr>" for cells in data)
    return f'<table class="{style}"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'


def stats(*pairs):
    return '<div class="stats">' + "".join(f"<div><b>{v}</b>{t}</div>" for v, t in pairs) + "</div>"


def caption(s):
    return f'<p class="caption">{s}</p>'


def note(s, warn=False):
    return f'<aside class="{"warn" if warn else ""}">{s}</aside>'


def reference(path, text):
    return f'<a href="{REPO}/blob/main/{path}">{text}</a>'


def header(kicker, heading, lead):
    return f'<div class="tag">{kicker}</div><h2>{heading}</h2><p class="lead">{lead}</p>'


def number(n):
    return f"{n:,}"


def signed(n, decimals=1):
    return f"{100 * n:+.{decimals}f}".replace("-", "−")


def ratio(n, d):
    require(0 <= n <= d and d > 0)
    return f"{n:,} / {d:,}"


def bars(rows, colors=(SOFT, TEAL), pitch=53):
    """Display paired counts and keep both scales fixed at 0 to 100 percent."""
    x, width = 215, 352
    h = len(rows) * pitch + 25
    s = ""
    for percent in range(0, 101, 25):
        p = x + width * percent / 100
        s += line(p, 22, p, h - 7) + txt(p, 13, f"{percent}%", SOFT, 12, "middle")
    for i, (title, a, b, d) in enumerate(rows):
        y = 27 + i * pitch
        s += txt(0, y + 19, title, INK, 14.5, "start", 500)
        for j, n in enumerate((a, b)):
            t = y + j * 16
            s += rect(x, t, width * n / d, 10, colors[j], 1)
            if n == 0:
                s += dot(x, t + 5, 2, colors[j])
            s += txt(695, t + 10, ratio(n, d), colors[j], 13, "end", 600)
    return svg(h, s, "Paired success counts using identical denominators")


def forest(rows, ticks=range(-40, 81, 20)):
    """Paired percentage point effects. One bootstrap draw retains the entire scenario."""

    def scale(f):
        return 222 + (100 * f - ticks[0]) * 321 / (ticks[-1] - ticks[0])

    s = ""
    h = 28 + 35 * len(rows)
    for i in ticks:
        x = scale(i / 100)
        s += line(x, 22, x, h - 7, INK if i == 0 else LINE, 1.4 if i == 0 else 1)
        s += txt(x, 12, str(i).replace("-", "−"), SOFT, 12, "middle")
    s += txt(698, 12, "Change  [95% range]", SOFT, 12, "end")
    for i, (label, r) in enumerate(rows):
        a, b = r["interval"]
        d = r["delta"]
        require(ticks[0] / 100 <= a <= d <= b <= ticks[-1] / 100)
        c = TEAL if a > 0 else RUST if b < 0 else SOFT
        y = 37 + i * 35
        s += txt(0, y + 5, label, INK, 14.5)
        s += line(scale(a), y, scale(b), y, c, 2.5) + dot(scale(d), y, 4.5, c)
        for p in (a, b):
            s += line(scale(p), y - 5, scale(p), y + 5, c, 1.7)
        s += txt(698, y + 5, f"{signed(d)}  [{signed(a)}, {signed(b)}]", c, 13, "end", 600)
    return svg(h, s, "Paired changes in percentage points with 95 percent intervals")


def spark(values, low, high, ticks, title, threshold=(), step=1, height=208):
    """Draw a complete series in order. No interpolation of missing measurements."""
    x0, y0, w, h = 63, 15, 617, height - 49

    def px(i):
        return x0 + i * w / (len(values) - 1)

    def py(v):
        return y0 + h * (high - v) / (high - low)

    s = ""
    for v in ticks:
        y = py(v)
        s += line(x0, y, x0 + w, y) + txt(x0 - 10, y + 4, f"{v:,}", SOFT, 12.5, "end")
    for n, c in threshold:
        s += line(x0, py(n), x0 + w, py(n), c, 1.6, "6 4")
    for i, v in enumerate(values):
        require(low <= v <= high)
        x, y = px(i), py(v)
        if i:
            s += line(px(i - 1), py(values[i - 1]), x, y, TEAL, 2)
        bad = threshold and v <= threshold[0][0]
        s += dot(x, y, 3.3 if bad or len(values) < 40 else 2, RUST if bad else TEAL)
        if (
            i == 0
            or step == 1
            or (i + 1) % step == 0
            and len(values) - i > 2
            or i == len(values) - 1
        ):
            s += txt(x, height - 9, str(i + 1), SOFT, 12.5, "middle")
    return svg(height, s, title)


def read():
    original, parent, result, training, end, audit, transition, coverage = (
        load(n) for n in HISTORY
    )
    require(
        parent["identity"] == result["panels"]["review"]
        and end["training"] == training["identity"]
        and end["checkpoint"] == training["checkpoint"]
        and end["source"] == result["verified"]
        and end["draws"] == 2000
        and transition["control"] == end["checkpoint"]
        and transition["parent"] == parent["standard"]["checkpoint"] == result["verified"]
    )
    models = (original["standard"], parent["standard"], end["development"]["standard"])
    for m, update, direct, clean, joint, current, reg, read in zip(
        models,
        (40783, 40783, 76369),
        (524, 651, 553),
        (524, 747, 759),
        (545, 900, 843),
        (3, 90, 55),
        (20, 252, 256),
        (1452, 1471, 1472),
        strict=True,
    ):
        totals = m["counts"]["total"]
        by = m["counts"]["family"]
        require(
            m["update"] == update
            and totals["joint"] == joint
            and totals["clean"] == clean
            and totals["direct"] == 1216
            and totals["required"] == 1408
            and m["numeric"]["direct"]["all"]["n"] == 896
            and m["numeric"]["direct"]["all"]["exact"] == direct
            and by["records"]["joint"] == current
            and by["records"]["required"] == 128
            and by["register"]["joint"] == reg
            and by["register"]["required"] == 256
            and m["conditions"]["verified"]["exact"] == read
            and m["conditions"]["verified"]["n"] == 1472
        )
    before, after = (v["counts"]["total"] for v in models[1:])
    arithmetic = end["arithmetic"]["counts"]["autonomous/all"]
    transfer = end["transfer"]["standard"]
    gains = result["comparisons"]["transfer"]["rates"]
    require(
        before["false"] == 0
        and after["false"] == 24
        and after["called"] == after["valid"] == 1048
        and after["wrong_value"] == 203
        and after["accidental"] == 2
        and after["supported"] == after["joint"]
        and arithmetic["n"] == arithmetic["supported_exact"] == 896
        and transfer["numeric"]["direct"]["all"]["exact"] == 555
        and transfer["counts"]["total"]["joint"] == 897
        and gains["direct/clean"]["delta"] == (708 - 511) / 1216
        and gains["required/supported_exact"]["delta"] == (937 - 576) / 1408
    )
    return parent, result, training, end, audit, coverage, models, transition


def cover(status, summary, review):
    candidate = review["panels"]["standard"]["candidate"]
    require(
        clean_numeric(candidate) == 523
        and candidate["numeric"]["exact"] == 524
        and review["arithmetic"]["counts"]["autonomous/all"]["supported_exact"] == 896
    )
    # Depth three has two passes before commitment, then one after the return.
    s = rect(0, 0, 700, 191, INK, 6)
    for col in range(39):
        for row in range(7):
            s += dot(27 + col * 17, 28 + row * 17, 1.1, "#365969")
    s += txt(27, 32, "A CALCULATION AT DEPTH THREE", "#b5d2d5", 12, "start", 600)
    s += txt(673, 32, "III.2   /   2 passes before, 1 after", "#b5d2d5", 13, "end", 500)
    s += line(27, 115, 673, 115, "#e6f2ea", 2)
    for j, (x, label) in enumerate(((61, "Pass 1"), (186, "Pass 2"), (486, "Pass 3"))):
        color = "#8bdbcb" if j < 2 else "#f6c69a"
        s += f'<path d="M{x},115 C{x + 10},39 {x + 94},39 {x + 104},115" fill="none" stroke="{color}" stroke-width="3.3"/>'
        s += dot(x + 52, 58, 4.5, color)
        s += txt(x + 52, 94, label, color, 14, "middle", 600)
    for x in (27, 61, 165, 186, 290, 318, 486, 590, 673):
        s += dot(x, 115, 4.4, "#e6f2ea")
    for x in (173, 461, 622):
        s += f'<path d="M{x},109 l8,6 l-8,6" fill="none" stroke="#e6f2ea" stroke-width="2"/>'
    s += rect(349, 84, 98, 62, "#f1b393", 4)
    s += txt(398, 111, "WASM", INK, 17, "middle", 600)
    s += txt(398, 130, "calculator", INK, 13, "middle")
    for x, label, anchor in (
        (27, "Read", "start"),
        (180, "Reuse two layers", "middle"),
        (318, "Write", "middle"),
        (538, "Use the result", "middle"),
        (673, "Answer", "end"),
    ):
        s += txt(x, 164, label, PAPER, 15, anchor, 500)
    return (
        f'<div class="tag">Research draft &nbsp; / &nbsp; {status}</div>'
        "<h1>When should a small<br>language model calculate?</h1>"
        '<p class="lead">Cahokia III.2 · Deliberation<br>Learning to choose the right numbers before calling a calculator.</p>'
        + svg(
            191, s, "Depth three uses two passes before the program, then one to process its result"
        )
        + '<p class="summary">III.2 solved all 896 arithmetic challenges on one laptop. After a correction to a record, it often used the newest number twice. More practice and an extra pass before calculation did not solve that problem.</p>'
        + stats(
            (
                ratio(candidate["verified"]["exact"], 1472),
                "Correct answers with a verified number supplied",
            ),
            (
                ratio(candidate["counts"]["joint"], 1408),
                "Supported exact answers under the original rule",
            ),
            (
                ratio(review["display_and_clock"]["display"]["sum"]["both"], 64),
                "Current sums correct in both orders of the same facts",
            ),
        )
        + caption(
            "Three different tests of III.2 at update 76,369. Each score uses its own denominator. The first measures reading, the second the entire task and the third stability under reversal."
        )
        + '<p class="fine"><b>Goal</b> &nbsp; Build a useful language and Python model on one laptop. The new model reached 283,398,144 of 944,656,384 planned text targets. Each target is one opportunity to predict the next token, a piece of text.</p>'
        + f'<p class="keyline"><b>In this edition</b> &nbsp; {summary}</p>'
    )


def history():
    return (
        header(
            "01 &nbsp; / &nbsp; Research history",
            "How we got here",
            "A model can get better at predicting written text while still making unreliable decisions about numbers. We followed those two abilities separately.",
        )
        + table(
            ("Generation", "Checkpoint", "What the experiment established"),
            [
                (
                    "I",
                    "90,668",
                    "A shared pair of layers could be reused at different depths. Longer training did not guarantee better Python predictions.",
                ),
                (
                    "II.1",
                    "76,804",
                    "Of 16 questions requiring a call, the model tried 11 and calculated three correct values. It gave none of those three as an exact, finished answer.",
                ),
                (
                    "III",
                    "25,175",
                    "A new model learned to read numbers from the calculator. On the larger development set, 208 of 1,408 required computations succeeded end to end.",
                ),
                (
                    "III.1",
                    "28,247",
                    "Adding a learned selector and changing training together raised that count to 610. Some changes in wording still broke the model.",
                ),
            ],
            "left",
        )
        + caption(
            "An update is one change to the learned weights. Each generation has its own training history. The first two generations used different tests, so their scores are historical context."
        )
        + "<h3>How the two 76,369 models are related</h3>"
        + lineage()
        + caption(
            "Each box shows a saved model and its update count. Both paths from the revised 40,783 model used the same text in the same order. Only the lower path continued from 49,161 with the new architecture."
        )
        + note(
            "<strong>Why keep the earlier model?</strong> The revised 40,783 checkpoint cleared the previous retention tests. The later model lost important state and routing skills. We kept both and used the earlier one to start the Binding branch."
        )
    )


def lineage():
    s = ""
    nodes = [
        (0, 82, 124, "28,247", "Foundation", False),
        (163, 10, 161, "40,783", "First curriculum", False),
        (163, 152, 161, "40,783", "Revised curriculum", True),
        (527, 56, 169, "76,369", "III.1 control", False),
        (371, 152, 118, "49,161", "Binding", True),
        (527, 152, 169, "76,369", "III.2 Deliberation", True),
    ]
    for a, b, mid, x, y in (
        (124, 114, 143, 163, 42),
        (124, 114, 143, 163, 184),
        (324, 184, 347, 527, 88),
        (324, 184, 347, 371, 184),
        (489, 184, 508, 527, 184),
    ):
        s += f'<path d="M{a},{b} H{mid} V{y} H{x}" fill="none" stroke="#779398" stroke-width="2"/>'
    for x, y, w, n, name, on in nodes:
        s += rect(x, y, w, 64, TEAL if on else "#e8f0ef", 4)
        s += txt(x + 14, y + 26, n, "white" if on else INK, 21, "start", 600)
        s += txt(x + 14, y + 48, name, "white" if on else INK, 14)
    return svg(
        226,
        s,
        "The revised 40,783 checkpoint led to both the III.1 control and, via Binding, III.2",
    )


def path_page(e):
    model = e["development"]["standard"]
    t = model["counts"]["total"]
    require(
        (t["called"], t["valid"], t["wrong_value"], t["supported"], t["joint"])
        == (1048, 1048, 203, 843, 843)
    )
    layers = [
        ("Required questions", t["required"], "All computations"),
        ("Chose to calculate", t["called"], "360 missed calls"),
        ("Returned a number", t["valid"], "No execution errors"),
        ("Returned the right value", t["valid"] - t["wrong_value"], "203 wrong values"),
        ("Supported and exact", t["joint"], "2 chance matches"),
    ]
    s = ""
    for i, (name, n, right) in enumerate(layers):
        y = 8 + i * 47
        s += txt(0, y + 20, name, INK, 15, "start", 500)
        s += rect(191, y, 312, 29, PAPER, 2)
        c = TEAL if i == 4 else INK
        s += rect(191, y, 312 * n / 1408, 29, c, 2)
        s += txt(203, y + 20, number(n), "white", 15, "start", 600)
        s += txt(516, y + 20, right, SOFT, 14)
    return (
        header(
            "02 &nbsp; / &nbsp; Measurement",
            "Five steps behind a correct answer",
            "Imagine an inventory sheet with a correction. First decide whether to look up a value or calculate. For a calculation, choose the operation and the entries, then read the answer back.",
        )
        + "<h3>Where the historical 76,369 model lost 565 answers</h3>"
        + caption("Standard development · Required computations, counted on the same questions")
        + svg(239, s, "From 1,408 required computations to 843 supported exact answers")
        + caption(
            "A supported answer requires the correct value from a program that passes the historical checks, the exact requested text and a normal stop. A correct guess without the required call receives no credit."
        )
        + '<div class="side"><div><h3>What the model learns</h3><p>It chooses whether to call, writes up to eight instructions and selects the numbers by their positions in the prompt or in working registers. A small numerical reader helps the ordinary output layer spell the result.</p></div>'
        "<div><h3>What the calculator guarantees</h3><p>WebAssembly (WASM) runs the selected instructions in a bounded environment. It can faithfully calculate the wrong thing if the model picks an old value. No rule selects the answer for the model.</p></div></div>"
        + note(
            "<strong>A useful distinction.</strong> When we supplied a verified result, the model gave 1,472 correct, finished answers out of 1,472. This separate test bypasses program choice. It cannot show how often the model writes a correct program."
        )
        + caption(
            "The 565 losses split into 360 missed calls, 203 wrong values and two unsupported matches. In this review every historically supported value was read correctly."
        )
    )


def matched_page(parent, result, m):
    a, b, _ = m

    def f(v, k):
        return v["counts"]["family"][k]["joint"]

    def t(v, k):
        return v["counts"]["total"][k]

    rows = [
        ("Clean direct answers", t(a, "clean"), t(b, "clean"), 1216),
        ("Supported computations", t(a, "joint"), t(b, "joint"), 1408),
        ("Corrected records", f(a, "records"), f(b, "records"), 128),
        ("Working registers", f(a, "register"), f(b, "register"), 256),
        ("Long arithmetic", 26, 396, 400),
    ]
    paired = parent["records"]["elementary"]["computations"]
    long = result["comparisons"]["probe"]["by_width"]["long"]
    require(long["presentations"] == 400 and long["delta"] == 370 / 400 and paired["n"] == 64)
    return (
        header(
            "03 &nbsp; / &nbsp; Matched training",
            "What better practice changed",
            "We trained two versions from the same foundation. Both saw the same 11,283 batches of natural text and used the same model and optimizer. The mix of practice questions changed.",
        )
        + "<h3>Two models at update 40,783</h3>"
        + legend((SOFT, "First curriculum"), (TEAL, "Revised curriculum"))
        + bars(rows, pitch=47)
        + caption(
            "Each pair uses the same questions. The long arithmetic challenge tests five- and six-digit results. A register is a place where the program can store a result for a later instruction."
        )
        + "<h3>Did the gains extend beyond the familiar questions?</h3>"
        + table(
            ("Separate transfer panel", "First", "Revised", "Change"),
            [
                ("Clean direct answers", "511 / 1,216", "708 / 1,216", "+197"),
                ("Supported computations", "576 / 1,408", "937 / 1,408", "+361"),
            ],
        )
        + "<p>The revision mixed long signed numbers, corrections, paired lookups and calculations, and programs that reuse earlier results. Both scores also rose on transfer.</p>"
        + note(
            f"<strong>Check the same cases.</strong> On the 64 record scenarios, {paired['gains']} improved, {paired['losses']} regressed and {paired['ties']} tied. Each scenario contributed two computations. The estimated gain was 68.0 percentage points, with a paired 95% interval of 59.4 to 75.8 points."
        )
        + caption(
            "These results compare two whole curricula on one trajectory per version. They cannot identify the contribution of any one type of practice."
        )
    )


def longer_page(parent, e):
    first = parent["paired"]["elementary"]["rates"]
    later = e["paired"]["standard"]["rates"]
    effects = [
        ("Matched · direct", first["direct/clean"]),
        ("Matched · computation", first["required/supported_exact"]),
        ("Matched · records", parent["records"]["elementary"]["computations"]),
        ("Longer · direct", later["direct/clean"]),
        ("Longer · computation", later["required/supported_exact"]),
        ("Longer · records", e["paired"]["records"]["computations"]),
    ]
    return (
        header(
            "04 &nbsp; / &nbsp; The extension",
            "More training had a cost",
            "Starting from the revised checkpoint, we trained for 35,586 more updates. Arithmetic became exceptionally accurate on a focused test. Several other skills went backwards.",
        )
        + "<h3>Matched curriculum change and subsequent training</h3>"
        + caption(
            "Change in percentage points · Right of zero means improvement · Bars show paired 95% intervals"
        )
        + forest(effects)
        + caption(
            "“Matched” compares the two 40,783 models. “Longer” compares revised 40,783 with its 76,369 extension. Each interval resamples whole scenarios 2,000 times, preserving linked questions. It measures uncertainty over the tested examples."
        )
        + table(
            ("Standard development", "Revised 40,783", "Extended 76,369", "Change"),
            [
                ("Clean direct, all", "747 / 1,216", "759 / 1,216", "+12"),
                ("Of these, numerical", "651 / 896", "553 / 896", "−98"),
                ("Current computations", "90 / 128", "55 / 128", "−35"),
                ("All supported computations", "900 / 1,408", "843 / 1,408", "−57"),
                ("Unnecessary calls", "0 / 1,216", "24 / 1,216", "+24"),
            ],
        )
        + note(
            "<strong>The combined score hid a reversal.</strong> The model gained 110 clean answers on the other direct questions, largely through time and missing-clock responses. That outweighed 98 lost numerical answers. On transfer it also lost 57 numerical answers and 40 supported computations.",
            True,
        )
        + caption(
            "The extended checkpoint reached 896/896 on a separate crossed arithmetic challenge. It failed its retention requirement because it made unnecessary calls."
        )
    )


def state_page(r, e, coverage):
    before = r["followup"]["candidate"]["summary"]["display"]
    after = e["contrasts"]["display"]
    counts = []
    for name, model in (("Revised 40,783", before), ("Extended 76,369", after)):
        for k, v in (("Sum", "sum"), ("Difference", "difference")):
            d = model[v]
            require(d["n"] == 64 and d["original"] + d["swapped"] - d["both"] <= 64)
            counts.append((name, k, d["original"], d["swapped"], f"<b>{d['both']}</b>"))
    require(coverage["panels"]["development"]["revised"] == {"role/2/left": 64, "role/3/right": 64})
    require(
        before["sum"]["fixed_slots"] == 64
        and before["sum"]["original_only"] == 32
        and before["sum"]["swapped_only"] == 32
        and before["sum"]["both"] == after["sum"]["both"] == after["sum"]["fixed_slots"] == 0
        and e["contrasts"]["time"]["crosses"] == 0
        and e["development"]["standard"]["temporal_and_state"]["time/missing"]["clean"] == 64
    )
    boxes = ""
    for i in range(64):
        x = 4 + 10.75 * i
        for j in (0, 1):
            boxes += rect(x, 10 + 22 * j, 8, 16, TEAL if (i < 32) == (j == 0) else "#dce7e5", 1.5)
    boxes += txt(5, 70, "32 succeeded only in the original order", TEAL, 14, "start", 500)
    boxes += txt(695, 70, "32 succeeded only after reversal", TEAL, 14, "end", 500)
    return (
        header(
            "05 &nbsp; / &nbsp; State and time",
            "A small edit can change the answer",
            "If the facts stay the same, switching the order of two entries should leave a sum unchanged. Asking both ways exposed a weakness that was invisible in a single score.",
        )
        + "<h3>Each column shows one scenario in both orders</h3>"
        + caption(
            "Revised checkpoint · Current sums · Top row shows original order, bottom row shows reversal"
        )
        + svg(81, boxes, "Disjoint sets of 32 successful sums in each display order")
        + "<p>The revised model always used the first and third numbers. Each order scored 32/64, with no overlap. The extended model never repeated that exact pattern across both orders, yet still solved zero both ways.</p>"
        + table(("Model", "Task", "Original", "Reversed", "Both of 64"), counts)
        + caption(
            "The original test always updates the left operand for sums and the right one for differences. It cannot establish how well the model identifies an arbitrary revised entity."
        )
        + "<h3>Detecting a clock is easier than comparing times</h3>"
        + stats(
            ("64 / 64", "Missing elapsed times identified"),
            ("0 / 64", "Full before, equal and after groups solved"),
            ("0 / 64", "Decision margins crossing at the correct boundary"),
        )
        + "<p>At 76,369 the model recognized missing time. Its first decision still failed to switch at the threshold. A strategy that notices missing time and always gives the more frequent answer otherwise can score 192/256 while missing every complete transition.</p>"
        + note(
            "<strong>What we changed.</strong> III.2 separately tests left, right and unrelated edits. It also changes elapsed time while holding the question fixed. Numerical comparisons include both near and distant values on each side of equality."
        )
    )


def language_page(parent, e, m):
    a, b = (v["language"] for v in m[1:])
    diff = e["paired"]["standard"]["language"]
    domains = (
        "educational",
        "python",
        "math",
        "records",
        "science",
        "dialogue",
        "encyclopedic",
        "pooled",
    )
    data = []
    s = ""
    for i, k in enumerate(domains):
        j = diff[k]
        d = j["pooled_relative"]
        require(abs(b[k]["bpb"] / a[k]["bpb"] - 1 - d) < 1e-10 and b[k]["groups"] == a[k]["groups"])
        data.append(
            (
                k.capitalize(),
                f"{a[k]['bpb']:.4f}",
                f"{b[k]['bpb']:.4f}",
                f"{j['improved']} / {a[k]['groups']}",
                f"{signed(d, 2)}%",
            )
        )
        x = 465
        y = 43 + i * 27
        color = RUST if d > 0 else TEAL
        s += txt(0, y + 5, k.capitalize(), INK, 14, weight=600 if k == "pooled" else 400)
        s += rect(min(x, x + d * 8000), y - 7, abs(d) * 8000, 14, color, 1.5)
        s += txt(696, y + 5, signed(d, 2) + "%", color, 14, "end", 600)
    for i in range(-3, 3):
        x = 465 + i * 80
        s += line(x, 20, x, 246, INK if i == 0 else LINE, 1.4 if i == 0 else 0.65)
        s += txt(x, 13, f"{i}%".replace("-", "−"), SOFT, 12, "middle")
    return (
        header(
            "06 &nbsp; / &nbsp; Natural text and Python",
            "Language improved modestly",
            "We measured how much information the model needed to predict an unseen byte of text. A smaller number means the model was less surprised by what came next.",
        )
        + "<h3>Change in bits per byte from 40,783 to 76,369</h3>"
        + caption("Percentage change on the same development documents · Lower is better")
        + svg(249, s, "Signed relative changes by source, with pooled result")
        + table(("Source", "Before", "After", "Groups improved", "Change"), data, "compact")
        + caption(
            "Each source contributes 24 document groups. The pooled score weights bytes, so longer documents contribute more. Groups improved counts each group once."
        )
        + note(
            "<strong>How much confidence?</strong> The average change giving each group equal weight was −0.0086 bits per byte. Its paired 95% interval ran from −0.0193 to +0.0017. Better average prediction alone cannot establish that the model can write working Python."
        )
        + caption(
            "The same 209,164 prediction targets and 785,826 bytes were scored at depth two. Generated Python is never executed."
        )
    )


def audit_page(audit, coverage):
    counts = [audit["panels"][p]["counts"]["all"] for p in ("development", "transfer")]
    require(
        all(
            (c["requests"], c["load_probed"], c["any_omission_probed"], c["reversed_proved"])
            == (128, 35, 121, 128)
            for c in counts
        )
    )
    required = coverage["historical"]["development"]
    require([required[s]["calls_without"]["reduction"] for s in ("parent", "control")] == [69, 1])
    return (
        header(
            "07 &nbsp; / &nbsp; Evaluation audit",
            "A correct number can be a fluke",
            "A program that always takes the first entry can appear to find a minimum. Small changes to the other entries may leave the same winner. A stronger test forces each entry to win in turn.",
        )
        + "<h3>Could a deliberately wrong program get credit?</h3>"
        + caption("Minimum and maximum tasks · Same design in two namespaces · Real WASM execution")
        + table(
            ("Stress test", "Standard", "Transfer"),
            [
                ("Load the winning entry and ignore the rest", "35 / 128", "35 / 128"),
                ("At least one losing entry can be omitted", "121 / 128", "121 / 128"),
                ("Valid reverse order proved equivalent", "128 / 128", "128 / 128"),
            ],
        )
        + "<p>The first two rows count cases where the historical numerical checks accepted a constructed shortcut. The last row is a positive control for the stronger checker. These counts measure the evaluator’s vulnerability. They do not measure model behavior.</p>"
        + '<div class="side"><div><h3>What counts as proof</h3><p>For pure minima and maxima, compare the complete sets of input addresses in the result trees. Legal changes in order or grouping can preserve meaning. Check every intermediate operation that could overflow.</p></div>'
        "<div><h3>What a test can rule out</h3><p>One counterexample disproves equivalence. Finite agreement still leaves uncertainty. We report stronger tests alongside the historical score and preserve signed values, ties and separate addresses.</p></div></div>"
        + "<h3>Wording can also hide a weak decision rule</h3>"
        + table(
            ("Standard required calls", "Revised 40,783", "Extended 76,369"),
            [
                ("Contains the tracked arithmetic cue", "1,004 / 1,004", "963 / 1,004"),
                ("No cue, edited program", "84 / 84", "84 / 84"),
                ("No cue, reduction", "69 / 128", "1 / 128"),
                ("No cue, time with calculation", "0 / 192", "0 / 192"),
            ],
            "compact",
        )
        + note(
            "<strong>An association has several explanations.</strong> None of the 1,216 direct questions contained the cue. The earlier panel cannot isolate the effect of the words from the kind of task. The successor panel varies an irrelevant quoted word while keeping the request fixed."
        )
    )


def cost_page(t):
    blocks = t["blocks"]
    rates = [v["rate"] for v in blocks]
    require(
        len(rates) == 89
        and t["counts"]["natural"] == 131182592
        and abs(t["charged_rate"] * t["charged"] - t["counts"]["natural"]) < 0.1
    )
    threshold = t["control_rate"] * 0.95
    peak = max(v["closure"]["peak"] for v in t["attempts"]) / 2**30
    cost = sum(seconds for row in t["attempts"] for _, seconds in row["closure"]["saves"])
    rank = t["rank"]["event"]

    def share(name):
        top = sum(rank["upper"][name].values())
        return 100 * top / (top + sum(rank["rest"][name].values()))

    return (
        header(
            "08 &nbsp; / &nbsp; Cost and optimization",
            "What one laptop delivered",
            "The historical extension ran on an Apple M3 Pro with 18 GB of unified memory. It trained on 131,182,592 additional natural targets and 56,944 procedural examples.",
        )
        + stats(
            (f"{t['charged'] / 3600:.2f} h", "Charged training time, including recovery and saves"),
            (f"{t['charged_rate']:,.0f} / s", "Natural targets per charged second"),
            (f"{peak:.2f} GiB", "Peak MLX allocation during training"),
        )
        + "<h3>Throughput over 89 consecutive blocks</h3>"
        + caption(
            "Natural targets per synchronized second · Horizontal axis shows 400-update block number"
        )
        + spark(
            rates,
            3150,
            3350,
            [3150, 3200, 3250, 3300, 3350],
            "III.1 historical extension block speeds",
            [(threshold, RUST)],
            10,
        )
        + caption(
            f"The dashed line marks 95% of the {t['control_rate']:,.0f} reference. The first block includes earlier training. The charged rate above covers only the extension. The synchronized rate, which measures the update loop, was {t['synchronized_rate']:,.0f} targets per second."
        )
        + '<div class="side"><div><h3>Cost of keeping recovery safe</h3>'
        + f"<p>Checkpoint saves took {cost:.1f} seconds, {100 * cost / t['charged']:.2f}% of training time. Restoring and checking the next work protects against wasting hours on a bad resume.</p></div>"
        + "<div><h3>Why clipping matters</h3>"
        + f"<p>The largest eighth of procedural gradients held {share('pre'):.1f}% of squared gradient size before clipping and {share('post'):.1f}% after. Clipping limits unusually large changes.</p></div></div>"
        + note(
            "<strong>What this does not tell us.</strong> A gradient measures a proposed direction. The optimizer also uses previous steps. These shares cannot establish how much each skill changed or whether a smaller gradient meant weaker learning."
        )
        + caption(
            "The training charge excludes separate evaluation tickets. MLX allocation is a device measure, distinct from whole-system memory use."
        )
    )


def transition_page(z):
    q = z["attempts"][-1]
    require(
        z["disposition"] == "operator-transition"
        and not z["fixed_endpoint_reached"]
        and q["ledger"] == 453
        and q["applied"] == z["publications"][-1]["update"] == z["update"] == 49161
        and q["checkpoint"] == z["publications"][-1]["state"] == z["checkpoint"]
        and z["targets"] == 183099392
        and z["changed"] == 763
    )
    blocks = z["blocks"]
    rates = [v["rate"] for v in blocks]
    reference = z["control_rate"]
    require(
        len(blocks) == 21
        and sum(v["inherited"] for v in blocks) == 136
        and sum(r <= reference * 0.95 for r in rates) == 11
        and min(rates) > reference * 0.90
    )

    def warm(first):
        group = blocks[first : first + 10]
        require(
            len(group) == 10
            and all(v["ledgers"] == [453] and v["cold_text"] + v["cold_event"] == 0 for v in group)
        )
        return (
            f"{median(v['rate'] for v in group):,.2f}",
            f"{sum(v['diagnostic'] for v in group)} / 10",
        )

    left, right = warm(1), warm(11)
    return (
        header(
            "09 &nbsp; / &nbsp; Binding and state correction",
            "Where the old run ended",
            "A second branch practiced tracking changes to the same facts. We ended it early to move to Deliberation. The last saved state is the starting point for III.2.",
        )
        + stats(
            ("49,161", "Updates completed and saved"),
            ("183.10 M", "Text targets seen since training began"),
            (f"{z['charged'] / 3600:.2f} h", "Charged training time on this branch"),
        )
        + "<h3>Processing speed during the shorter run</h3>"
        + legend(
            (TEAL, "Targets per second"),
            (RUST, "At or below 95% of reference"),
            (SOFT, "Reference"),
        )
        + spark(
            rates,
            2975,
            3360,
            (3000, 3100, 3200, 3300),
            "All complete blocks of 400 updates",
            ((reference * 0.95, RUST), (reference, SOFT)),
            step=2,
            height=178,
        )
        + caption(
            "Each dot covers 400 updates. The first includes 136 inherited updates and both qualifications. The next 20 fall within one ticket. The last 114 updates fall outside these blocks."
        )
        + table(
            ("Comparison", "First ten warm blocks", "Last ten warm blocks"),
            [
                ("Median text targets per second", left[0], right[0]),
                (f"Blocks at or below 95% of {reference:,.2f}", left[1], right[1]),
                ("Blocks at or below 90%", "0 / 10", "0 / 10"),
            ],
        )
        + "<h3>The slowdown lasted beyond startup</h3>"
        + f"<p>Every block ran slower than the corresponding part of the historical extension. Most of the extra time came from calculating gradients on text. Speed recovered somewhat in the second half. Including saves and other overhead, the run processed {z['charged_rate']:,.0f} text targets per second.</p>"
        + note(
            "<strong>What we can conclude.</strong> We changed 763 of 838 practice batches and completed 8,378 of the intended 35,586 updates. This leaves the original comparison unanswered. A measurement at this transition has a different training history and less text than the longer run."
        )
    )


def transition_records(z):
    """Follow the closed branch, measurement, copy and successful first applications."""
    p, base, move, q = (
        load("iii-deliberation-" + k)
        for k in ("preparation", "baseline", "migration", "qualification")
    )
    require(
        p["transition"] == z["identity"]
        and p["incoming"]["checkpoint"]
        == z["checkpoint"]
        == base["attempt"]["checkpoint"]
        == move["parent"]
        and p["incoming"]["tensors"] == move["copied"]["copied"]
        and p["incoming"]["proof"] == move["next"]
        and p["material"] == base["material"] == q["material"]
        and p["window"] == base["window"] == move["window"] == q["window"]
        and q["run"] == move["lineage"]
        and q["origin"] == move["checkpoint"]
        and p["incoming"]["run"] != move["lineage"]
        and p["pending"]["remaining"] == 0
        and p["pending"]["pending"] == 1
        and p["pending"]["carry"] == p["work"]["carry"]
        and p["work"]["added_targets"] == 100298752
        and p["changed"] == 2721
        and p["counts"]["rows"] == 43536
    )
    last = p["incoming"]["prefix"]
    for i, ticket in enumerate(
        (p["attempt"], base["attempt"], move["attempt"], *q["attempts"]), 454
    ):
        require(
            ticket["before"] == last
            and ticket["ledger"] == i
            and ticket["applied"] == ticket["durable"]
        )
        last = ticket["after"]
    require(q["targets"] == z["targets"] + q["added"] == 183570432)
    return p, base, move, q


def baseline_page(base):
    effects = []
    for split, title in (("standard", "Standard"), ("transfer", "Transfer")):
        observed = base["comparisons"][split]["parent"]["pairs"]
        for k, label, n, roots in (
            ("numeric", "lookups", 896, 336),
            ("current", "current math", 128, 64),
        ):
            row = observed[k]
            require(row["rows"]["n"] == n and row["roots"]["n"] == roots)
            effects.append((f"{title} · {label}", row["roots"]))
    rows = []
    for split, title in (("standard", "Standard"), ("transfer", "Transfer")):
        p = base["panels"][split]
        for metric, den, key in (
            ("number lookups", 896, lambda a: a["numeric"]["exact"]),
            ("current math", 128, lambda a: a["families"]["records"]["joint"]),
            ("supported answers", 1408, lambda a: a["counts"]["joint"]),
            ("unnecessary calls", 1216, lambda a: a["counts"]["false"]),
        ):
            rows.append(
                (
                    title + " · " + metric,
                    number(den),
                    *(number(key(p[arm])) for arm in ("parent", "transition", "control")),
                )
            )
    require(
        base["panels"]["standard"]["transition"]["numeric"]["exact"] == 686
        and base["panels"]["standard"]["transition"]["families"]["records"]["joint"] == 68
        and base["panels"]["transfer"]["transition"]["counts"]["false"] == 164
    )
    return (
        header(
            "10 &nbsp; / &nbsp; Transition assessment",
            "Better lookup, weaker transfer",
            "Before changing the model, we tested the saved weights once. The shorter branch retrieved more numbers on familiar questions. It struggled when we changed the wording and values.",
        )
        + table(
            (
                "Same questions",
                "Out of",
                "Parent<br>40,783",
                "Transition<br>49,161",
                "Control<br>76,369",
            ),
            rows,
            "compact",
        )
        + caption(
            "The parent is the starting point for two different branches. The final column has seen more text than the transition. A lower count is better only for unnecessary calls."
        )
        + "<h3>How uncertain are the changes?</h3>"
        + forest(effects)
        + caption(
            "Transition minus parent, in percentage points. Each 95% interval uses 2,000 resamples, keeping all questions from a scenario together. There are 336 lookup scenarios and 64 current calculation scenarios per panel."
        )
        + note(
            "<strong>The main warning was the decision to call.</strong> On transfer, the model tried to calculate on 164 questions that needed a direct answer. None of those calls produced a correct, finished answer. The revised parent made zero such calls.",
            True,
        )
        + caption(
            "These are measurements of one branch at a lower exposure. They cannot settle the planned full-length Binding comparison."
        )
    )


def address_page(base):
    a = base["panels"]["standard"]["transition"]
    seen = a["address"]["sum/autonomous"]
    display = base["display_and_clock"]["display"]["sum"]
    require(
        seen["old"] == 52
        and seen["found"] == seen["n"] == seen["opcode"] == 64
        and (display["original"], display["swapped"], display["both"]) == (12, 9, 0)
    )
    s = ""
    for i, (name, key) in enumerate(
        (
            ("First + second", "slots/0/1"),
            ("First + third", "slots/0/2"),
            ("Third + second", "slots/2/1"),
        )
    ):
        y = 12 + i * 36
        n = seen[key]
        col = RUST if i < 2 else TEAL
        s += txt(0, y + 14, name, INK, 15)
        s += rect(153, y, 458, 17, PAPER, 2) + rect(153, y, 458 * n / 64, 17, col, 2)
        s += txt(698, y + 14, ratio(n, 64), col, 14, "end", 600)
    require(seen["slots/0/1"] + seen["slots/0/2"] == seen["old"] and seen["slots/2/1"] == 12)
    rows = []
    for arm, label in (("parent", "Parent"), ("transition", "Transition"), ("control", "Control")):
        row = [label]
        for split in ("standard", "transfer"):
            record = base["panels"][split][arm]
            p = record["proof"]["autonomous/all"]
            lost = p.get("exact/inequivalent", 0)
            require(p["joint"] == record["counts"]["joint"] and lost == p.get("probed_exact", 0))
            row += [p["joint"], lost, p["joint"] - lost]
        rows.append(row)
    require(a["all_programs"]["autonomous/all"]["proven"] == rows[1][3] == 859)
    return (
        header(
            "11 &nbsp; / &nbsp; Examining individual decisions",
            "Right operation, wrong numbers",
            "At the transition, all 64 original current-sum questions triggered a call. Every program chose addition. The model still used an outdated value 52 times.",
        )
        + "<h3>Which numbers went into the addition?</h3>"
        + legend((RUST, "Used the old value"), (TEAL, "Used the updated pair"))
        + svg(119, s, "Operand positions on the original display, out of 64 sums")
        + caption(
            "First, second and third refer to the order in which numbers appeared. A test for a single known position shortcut missed this preference for the first pair."
        )
        + stats(
            ("12 / 64", "Correct in the original order"),
            ("9 / 64", "Correct in the reversed order"),
            ("0 / 64", "Correct on both versions"),
        )
        + "<h3>Some correct results came from the wrong program</h3>"
        + "<p>We changed the numbers and reran the same instructions. A single disagreement proves the program can fail. A list of matching answers alone cannot prove it works for all inputs.</p>"
        + table(("Model", "Standard", "Disproved", "Left", "Transfer", "Disproved", "Left"), rows)
        + caption(
            "Each panel has 1,408 required computations. The first column for each panel keeps the historical count. ‘Left’ subtracts cases with a counterexample. For older checkpoints the audit covers only programs accepted through numerical probes."
        )
        + note(
            "<strong>Stronger evidence at the transition.</strong> We retained every called program. Of 871 Standard successes, 856 matched the reference and three had a different but provably equivalent structure. We found a counterexample for each of the remaining 12."
        )
    )


def architecture_page():
    s = ""
    for i, (name, commit, depth) in enumerate(
        [
            ("III.1 · three passes", 1, 3),
            ("III.2 · one pass", 1, 1),
            ("III.2 · two passes", 2, 2),
            ("III.2 · three passes", 2, 3),
        ]
    ):
        y = 7 + i * 49
        s += txt(0, y + 22, name, INK, 15, weight=500)
        x = 166
        for k in range(1, depth + 1):
            fill = INK if k <= commit else TEAL
            s += rect(x, y, 103, 34, fill, 3) + txt(
                x + 51, y + 22, f"Pass {k}", "white", 14, "middle", 500
            )
            x += 109
            if k == commit:
                s += rect(x, y, 75, 34, "#f5d2bb", 3) + txt(
                    x + 37.5, y + 22, "Run", RUST, 14, "middle", 600
                )
                x += 81
        s += rect(x, y, 116, 34, "#e2ebeb", 3) + txt(
            x + 58, y + 22, "Read out", INK, 14, "middle", 500
        )
    return (
        header(
            "12 &nbsp; / &nbsp; Successor design",
            "A second look before execution",
            "Cahokia III.1 commits its program after the first pass through the shared layers. Once the calculator has run, later passes can use the returned number but cannot revise that program.",
        )
        + "<h3>When the model commits to a program</h3>"
        + legend(
            (INK, "Before execution"), ("#f5d2bb", "One WASM call"), (TEAL, "After the return")
        )
        + svg(201, s, "Commitment after pass one or pass two, retaining overall depth")
        + caption(
            "Each pass uses the same two learned layers. The diagram shows an actual call path. A direct answer skips execution. At depth two in III.2 the return goes straight into the final layers and reader."
        )
        + '<div class="side"><div><h3>Which number belongs here?</h3><p>The model looks at the words around each number and at the question. A small learned component adjusts scores for the left and right inputs at every instruction. Earlier results and repeated numbers remain possible choices.</p></div>'
        "<div><h3>How much time has passed?</h3><p>A clock can be present without being useful. We add signals that vary over several time scales and keep the existing elapsed reading. The model still has to compare that reading with the question.</p></div></div>"
        + stats(
            ("79.97 M", "Parameters copied exactly"),
            ("+2.08 M", "New learned parameters for state and time"),
            ("82.05 M", "Total in the III.2 architecture"),
        )
        + note(
            "<strong>The trade-off.</strong> At depth three, one more pass before writing leaves one fewer to process the return. We test both ends of the exchange. Changing the training examples at the same time limits what we can attribute to the architecture."
        )
    )


def migration_page(move, q):
    inv = move["copied"]
    m = move["inventory"]["model"]
    test = q["qualification"]
    require(
        inv["retained"] == m["retained/scalars"] == 79968063
        and inv["initialized"] == m["fresh/scalars"] == 2083729
        and inv["slots"] == 174
        and inv["weights"] == 126
        and inv["new_moments"] == 20
        and len(move["activity"]) == m["fresh/leaves"] == 10
        and min(move["activity"].values()) > 0
        and all(move["paths"][d]["dispatched"] == 1 for d in ("1", "2", "3"))
        and [move["paths"][d]["commit"] for d in ("1", "2", "3")] == [1, 2, 2]
        and test["passed"]
        and test["verified"] == test["read"] == 24
        and test["terminated"] == test["autonomous"] == 41
        and test["updates"] == 128
        and q["counts"]["rows"] == 16 * test["events"] == 208
        and q["added"] == 115 * 4096
        and q["through"] == 49289
    )
    for stage in ("source", "migrated"):
        pair = move["elapsed"][stage]["bf16"]["boundary"]
        require(pair["aliases"] == 0 and pair["n"] == 97 and pair["minimum"] > 0)
    return (
        header(
            "13 &nbsp; / &nbsp; Migration and qualification",
            "What survived the move?",
            "We copied the old weights and the optimizer history that guides their next change. The new parts joined at the same training step.",
        )
        + table(
            ("At migration", "Retained", "New", "Total"),
            [
                (
                    "Learned parameters",
                    number(inv["retained"]),
                    number(inv["initialized"]),
                    number(inv["retained"] + inv["initialized"]),
                ),
                ("Parameter arrays", 126, 10, 136),
                ("Optimizer state arrays and counters", 174, 20, 194),
            ],
        )
        + caption(
            f"All retained arrays matched byte for byte. The old and new models gave the same loss of {move['next']['loss']:.6f} on the next text batch at depth one. We also reloaded the new saved state and checked that result again."
        )
        + "<h3>What the engineering checks tell us</h3>"
        + '<div class="side"><div><p><b>Program timing.</b> Each tested call ran once. Changing a later answer could not change the earlier program. All ten new arrays received a learning signal during a real practice calculation.</p></div>'
        + "<div><p><b>Clock precision.</b> The two time readings produced distinct signals in all 97 pairs for both models. Whether those differences change an answer is a separate question.</p></div></div>"
        + "<h3>First 128 updates with the new model</h3>"
        + stats(
            ("115", "Text batches of 4,096 targets each"),
            ("13", "Practice batches with 208 examples"),
            ("49,289", "Global update saved and reloaded"),
        )
        + table(
            ("Qualification measurement", "Result"),
            [
                (
                    "Correct when supplied with a verified number",
                    ratio(test["read"], test["verified"]),
                ),
                (
                    "Autonomous answers with a normal stop",
                    ratio(test["terminated"], test["autonomous"]),
                ),
                ("Charged time including startup and checks", f"{q['charged']:.1f} seconds"),
                (
                    "Peak MLX allocation",
                    f"{max(t['memory']['peak'] for t in q['attempts']) / 2**30:.2f} GiB",
                ),
            ],
            "compact",
        )
        + note(
            "<strong>What qualification checks.</strong> A complete answer can still be wrong. The results from page 20 onward show which skills survived training."
        )
    )


def curriculum_page(p):
    corpus = p["corpus"]
    interval = corpus["intervals"]["matched"]
    sources = sorted(interval, key=lambda k: -interval[k]["targets"])
    total = sum(v["targets"] for v in interval.values())
    require(
        total == p["work"]["added_targets"]
        and total // 4096 == 24487
        and sum(v["documents"] for v in corpus["stream"].values()) == 595182
        and sum(v["targets"] for v in corpus["stream"].values())
        == p["work"]["targets"]
        == 944656384
        and corpus["dev_overlap"] == corpus["exact_repeats"] == 0
        and interval["python"]["targets"] == 12043132
        and p["cells"]["routing"] == {"0/0": 17020, "0/1": 1022, "1/0": 4454, "1/1": 15612}
        and p["counts"]["returns"] == 25494
        and p["counts"]["returns"] - p["counts"]["calls"] == p["cells"]["families"]["echo"] == 5428
        and p["counts"]["routing"] == 38108
    )
    s = ""
    for i, domain in enumerate(sources):
        y = 3 + 26 * i
        n = interval[domain]["targets"]
        c = TEAL if domain == "python" else SOFT
        s += txt(0, y + 12, domain.capitalize(), INK, 14, weight=500)
        s += rect(125, y, 370, 14, PAPER, 2) + rect(125, y, 370 * n / total, 14, c, 2)
        s += txt(554, y + 12, f"{n / total:.0%}", c, 14, "end", 600)
        s += txt(697, y + 12, number(n), INK, 14, "end")
    return (
        header(
            "14 &nbsp; / &nbsp; Training material",
            "What the new model practices",
            "Both models see the same text at the same point in training. We changed the practice questions interleaved with that text, about one batch in ten.",
        )
        + "<h3>100,298,752 additional text targets in the successor schedule</h3>"
        + svg(
            182,
            s,
            "Seven sources of text. Each full bar represents 100 percent of the additional training targets.",
        )
        + caption(
            "We checked the full index of 595,182 training documents. No exact document repeats or shared development documents appeared. Similar passages can still occur. The tokenizer and text order stayed fixed."
        )
        + "<h3>43,536 practice questions and demonstrations</h3>"
        + "<p>In a single situation the model may see a correction to either quantity or to an unrelated one. We change the order of the facts and ask for the old or new value. Other examples ask it to compare a number with a cutoff or to track time when a second can change the answer.</p>"
        + "<p>Longer programs combine up to eight values, reuse intermediate results and make later corrections. We check each step with the same bounded calculator used by the model.</p>"
        + table(
            ("What the model should do", "No tracked word", "With a tracked word"),
            [("Answer directly", "17,020", "1,022"), ("Call the calculator", "4,454", "15,612")],
        )
        + caption(
            "These 38,108 choices exclude 5,428 demonstrations where we supplied a numerical return. The word list is fixed. Wording remains associated with calling, even with the added exceptions."
        )
        + note(
            "<strong>Keeping related examples together.</strong> At the early stop, one two-part situation was incomplete. The new run used the four missing questions at their original position. It did not repeat the four already seen."
        )
    )


def training_page(t):
    count = t["through"] - 49161
    require(
        t["proof"]["durable"] == t["proof"]["applied"] == t["through"]
        and t["added"] == t["streams"]["text"]["n"] * 4096
        and t["counts"]["rows"] == t["streams"]["event"]["n"] * 16
        and t["targets"] == 183099392 + t["added"]
        and t["charged"] == sum(attempt["charged"] for attempt in t["attempts"])
        and t["charged_rate"] == t["added"] / t["charged"]
        and t["synchronized_rate"] == t["added"] / t["synchronized_seconds"]
        and sum(row["n"] for row in t["streams"].values()) == count
    )
    blocks = t["blocks"]
    rates = [r["rate"] for r in blocks]
    observation = load("iii-deliberation-observation")
    require(
        rates[: observation["blocks"]] == observation["rates"]
        and observation["candidate"] == t["run"]
    )
    reference = t["reference"]
    guard = 0.95 * reference
    slow = sum(b["slow"] for b in blocks)
    require(
        len(blocks) == count // 400
        and len(blocks) > 1
        and all(
            b["end"] == 49161 + i * 400
            and b["diagnostic"] == (b["rate"] <= guard)
            and b["slow"] == (b["rate"] <= 0.9 * reference)
            and b["rate"] == 1474560 / b["seconds"]
            for i, b in enumerate(blocks, 1)
        )
    )
    start = 100 * int((min(min(rates), guard) - 30) // 100)
    stop = 100 * int((max(max(rates), reference) + 129) // 100)
    step = 100 * ((stop - start + 499) // 500)
    saves = sum(v for a in t["attempts"] for _, v in a["saves"])
    peak = max(a["memory"]["peak"] for a in t["attempts"])
    p = 100 * t["targets"] / 944656384
    return (
        header(
            "15 &nbsp; / &nbsp; Deliberation on the M3 Pro",
            "What the new training cost",
            f"The model reached update {number(t['through'])}. All {number(count)} updates since migration count toward the measured rates. The chart covers {len(blocks)} full blocks.",
        )
        + stats(
            (number(count), "Updates since migration"),
            (f"{t['targets'] / 1e6:,.2f} M", "Cumulative text targets"),
            (f"{p:.2f}%", "Share of the full text plan"),
        )
        + "<h3>Text targets per second in each complete 400-update block</h3>"
        + legend((TEAL, "Observed"), (RUST, "At or below 95%"), (SOFT, "Incoming reference"))
        + spark(
            rates,
            start,
            stop,
            range(start, stop + 1, step),
            "Deliberation training rate over consecutive blocks",
            ((guard, RUST), (reference, SOFT)),
            step=4 if len(rates) < 50 else 8,
            height=183,
        )
        + caption(
            f"The reference is {reference:,.1f}, the median of the incoming warm blocks. Each dot includes 360 text batches and 40 practice batches. {sum(b['diagnostic'] for b in blocks)} of {len(blocks)} crossed the 95% warning line and {slow} reached the 90% slowdown line."
        )
        + table(
            ("Measure", "Observed"),
            [
                (
                    "Slowest, median and latest complete block",
                    f"{min(rates):,.1f}  /  {median(rates):,.1f}  /  {rates[-1]:,.1f}",
                ),
                (
                    "Synchronized rate across all updates",
                    f"{t['synchronized_rate']:,.1f} text targets/s",
                ),
                (
                    "Rate across all charged training time",
                    f"{t['charged_rate']:,.1f} text targets/s",
                ),
                ("Charged training time", f"{t['charged'] / 3600:.3f} hours"),
                (
                    "Time spent saving · included in the charge",
                    f"{saves:.1f} s · {100 * saves / t['charged']:.2f}%",
                ),
                ("Peak allocation measured by MLX", f"{peak / 2**30:.3f} GiB"),
            ],
        )
        + caption(
            f"The charge includes saves and checks. The chart excludes the last eight updates. Totals include them. Both rates include all {number(t['added'])} additional text targets. Preparation, migration and separate assessments use their own charges."
        )
        + note(
            f"<strong>How much practice?</strong> The model also saw {number(t['counts']['rows'])} structured examples. Those examples take time to process and add no text targets to the speed calculation."
        )
    )


def completion_page(t, previous, quarter):
    """Separate earlier checkpoints from the equal-exposure comparison."""
    plan, milestone = 944656384, 283398144
    c = quarter["quarter"]
    n = t["targets"]
    x = t["counts"]
    streams = t["streams"]
    health = t["health"]
    require(
        t["through"] == 76369
        and t["run"] == previous["run"] == quarter["candidate"]
        and previous["identity"] == quarter["segment"]
        and previous["blocks"] == t["blocks"][: len(previous["blocks"])]
        and quarter["rates"] == [b["rate"] for b in t["blocks"][: quarter["blocks"]]]
        and c["targets"] - 4096
        < plan / 4
        <= c["targets"]
        <= c["saved_targets"]
        < quarter["natural"]
        < n
        and (n - 4096) * 10 < 3 * plan <= n * 10
        and n == milestone
        and t["added"] == 100298752
        and x["rows"] == 43536
        and streams["text"]["n"] == 24487
        and streams["event"]["n"] == 2721
        and t["proof"]["durable"] == t["through"]
        and health
    )
    picture = ""
    for j, (title, value, total) in enumerate(
        (
            ("Full text plan", n, plan),
            ("Text required for this assessment", n, milestone),
            ("Updates since migration", t["through"] - 49161, 27208),
        )
    ):
        y = 17 + 55 * j
        picture += txt(1, y, title, INK, 15, "start", 600)
        picture += txt(610, y, f"{value:,} of {total:,}", SOFT, 14, "end")
        picture += rect(1, y + 10, 609, 13, "#e0ebea", 3)
        picture += rect(1, y + 10, 609 * value / total, 13, TEAL if j != 2 else INK, 3)
        picture += txt(698, y + 21, f"{100 * value / total:.2f}%", INK, 16, "end", 600)

    def spread(key):
        a = [v[key] for v in health]
        return str(min(a)) if min(a) == max(a) else f"{min(a)}–{max(a)}"

    return (
        header(
            "16 &nbsp; / &nbsp; The 30% milestone",
            "Comparing equal amounts of text",
            "The old and new models reached the same text in the same order. Their architecture and practice questions differ. A comparison can measure the combined change.",
        )
        + svg(160, picture, "Full text plan, evaluation exposure and updates after migration")
        + caption(
            f"The first complete batch at 25% fell at update {number(c['first'])}. The 30% milestone leaves {number(plan - n)} text targets in the original plan. The bottom bar counts only the new training."
        )
        + "<h3>Which models can we compare?</h3>"
        + table(
            ("Checkpoint", "Update", "Text targets", "Purpose"),
            [
                ("Revised III.1", "40,783", number(152215552), "Qualified fallback"),
                ("III.1 Binding", "49,161", "183,099,392", "Migration source"),
                ("III.1 extension", "76,369", number(n), "Same text exposure"),
                ("III.2 Deliberation", "76,369", number(n), "New model"),
            ],
        )
        + caption(
            "The first two comparisons also change the amount of training. The 76,369 models share a common ancestor at 40,783. They followed separate training paths."
        )
        + "<h3>Small checks during training</h3>"
        + stats(
            (f"{spread('exact')} / 24", "Correct with a verified number"),
            (f"{spread('joint')} / 23", "Supported, exact calculations"),
            (f"{spread('false')} / 18", "Unnecessary calls"),
        )
        + caption(
            f"Range across {len(health)} visits to the same small set. We used the planned endpoint regardless of these scores."
        )
        + note(
            "<strong>Why test again?</strong> A supplied answer from the calculator skips the hardest decisions. The full assessment requires the model to call at the right time, choose the right inputs and finish the answer on the same question."
        )
    )


def method_page():
    return (
        header(
            "17 &nbsp; / &nbsp; Prospective test",
            "What would count as progress?",
            "The successor must learn new tasks and keep its old skills on the same laptop. An independent panel targets gaps in the earlier tests.",
        )
        + table(
            ("Independent test", "Scenarios", "Questions", "Need a call"),
            [
                ("Updated facts, new names and order", 32, "2,304", 768),
                ("Irrelevant arithmetic words", 64, 256, 128),
                ("Numbers around a threshold", 32, 640, 0),
                ("Time boundaries and irrelevant time", 32, 960, 0),
                ("Lists and working registers", 32, 512, 512),
                ("<b>Total</b>", 192, "4,672", "1,408"),
            ],
        )
        + caption(
            "For required calls we also supply the marker or the correct number in two diagnostic tests. Neither earns autonomous credit."
        )
        + "<h3>First, test the same situation several ways</h3>"
        "<p>Each scenario tests sums and differences after left, right and unrelated corrections. Each case must pass both fact orders with familiar and unfamiliar names. We keep all six cases together when estimating uncertainty.</p>"
        + "<h3>Then, protect existing abilities</h3>"
        + table(
            ("Selected advancement requirements", "Minimum or limit"),
            [
                ("Independent state cases", "96 / 192 and ≥10 points gained"),
                ("Standard numerical lookups and current computations", "651 / 896 and 90 / 128"),
                ("Both orders, sums and differences", "32 / 64 and 54 / 64"),
                ("Unnecessary calls on either historical set", "Zero"),
                ("Crossed arithmetic and verified reading", "888 / 896 and 1,470 / 1,472"),
                ("Relative increase in pooled and Python bits per byte", "At most 1% each"),
            ],
            "compact",
        )
        + note(
            "<strong>One trajectory, two kinds of evidence.</strong> We compare the trained model with the historical model at equal text exposure. We also move the call earlier on the same frozen weights to test sensitivity to timing. This cannot substitute for two independently trained timing variants."
        )
        + caption(
            "The protocol also checks paired gains, edits, registers, transfer and latency. The final set stays sealed."
        )
    )


def endpoint_panels(base, train, review):
    """Use the fixed native comparison. Check all branches before drawing the figures."""
    result = {}
    a = review["attempt"]
    require(
        review["job"] == "review"
        and a["source"] == train["attempts"][-1]["source"]
        and a["run"] == train["run"]
        and a["incoming"] == a["checkpoint"] == train["proof"]["checkpoint"]
        and a["applied"] == a["durable"] == train["through"] == 76369
        and a["chain"] == train["proof"]["continuity"]
        and a["before"] == train["attempts"][-1]["after"]
    )
    for split in ("standard", "transfer"):
        models = {**base["panels"][split], **review["panels"][split]}
        require(
            len({v["checkpoint"] for v in models.values()}) == 4
            and models["candidate"]["checkpoint"] == a["checkpoint"]
        )
        for name, step in (
            ("parent", 40783),
            ("transition", 49161),
            ("control", 76369),
            ("candidate", 76369),
        ):
            q = models[name]
            require(
                q["update"] == step
                and q["numeric"]["n"] == 896
                and q["counts"]["direct"] == 1216
                and q["counts"]["required"] == 1408
                and q["verified"]["n"] == 1472
                and q["families"]["records"]["required"] == 128
            )
            if name == "candidate":
                continue
            for task, roots, n, key in (
                ("numeric", 336, 896, clean_numeric),
                ("current", 64, 128, lambda r: r["families"]["records"]["joint"]),
            ):
                v = review["comparisons"][split][name]["pairs"][task]
                x, y = v["rows"], v["roots"]
                require(
                    x["n"] == y["presentations"] == n
                    and y["n"] == roots
                    and x["before"] == key(q)
                    and x["after"] == key(models["candidate"])
                    and x["before"] + x["gains"] == x["after"] + x["losses"]
                    and sum(x[t] for t in ("gains", "losses", "ties")) == n
                )
        result[split] = models
    return result


def endpoint_page(models, review):
    rows = []
    effects = []
    for split, label in (("standard", "Standard"), ("transfer", "Transfer")):
        p = models[split]
        for metric, den, key in (
            ("Number lookups", 896, clean_numeric),
            ("Current calculations", 128, lambda a: a["families"]["records"]["joint"]),
            ("All supported", 1408, lambda a: a["counts"]["joint"]),
            ("Unnecessary calls", 1216, lambda a: a["counts"]["false"]),
        ):
            row = [number(key(p[arm])) for arm in ("parent", "transition", "control", "candidate")]
            rows.append((label + " · " + metric, number(den), *row[:-1], f"<b>{row[-1]}</b>"))
        for key, task in (("numeric", "lookups"), ("current", "current math")):
            effects.append(
                (
                    label + " · " + task,
                    review["comparisons"][split]["control"]["pairs"][key]["roots"],
                )
            )
    return (
        header(
            "18 &nbsp; / &nbsp; Native assessment",
            "How did III.2 compare?",
            "The last two columns compare models that trained on the same amount of text. The transition marks where we changed both the model and the practice tasks.",
        )
        + table(
            (
                "Task",
                "Out of",
                "Parent<br>40,783",
                "Transition<br>49,161",
                "Control<br>76,369",
                "III.2<br>76,369",
            ),
            rows,
            "compact",
        )
        + caption(
            "Fewer unnecessary calls are better. Of 524 correct Standard number lookups, one followed an unnecessary call. That leaves 523 clean answers. The calculation rows use the original program rule and require a correct, finished answer."
        )
        + "<h3>How much changed at equal text exposure?</h3>"
        + forest(effects, range(-15, 16, 5))
        + caption(
            "III.2 minus the control, in percentage points. Each 95% interval comes from 2,000 paired draws of whole scenarios. We keep all questions from one scenario together. The lookup test has 336 scenarios and the calculation test has 64."
        )
        + note(
            "<strong>Recovery fell short.</strong> Both Standard intervals include zero. III.2 needed at least 651 clean lookups and 90 current calculations, with no unnecessary calls on either panel."
        )
        + caption(
            "Each model followed one training path. These intervals describe variation across scenarios. They cannot tell us how much results would change across training runs."
        )
    )


def programs_page(models):
    left, right = (models["standard"][k] for k in ("control", "candidate"))
    rows = []
    for key, title in (
        ("action", "Single operations"),
        ("records", "Updated records"),
        ("register", "Earlier results"),
        ("edit", "Edited programs"),
        ("invariance", "Irrelevant changes"),
        ("reduction", "Lists of numbers"),
        ("integrated", "Time and arithmetic"),
    ):
        x, y = left["families"][key], right["families"][key]
        require(x["required"] == y["required"])
        rows.append((title, x["joint"], y["joint"], x["required"]))
    for j, arm in enumerate((left, right), 1):
        require(
            sum(item[j] for item in rows) == arm["counts"]["joint"]
            and sum(item[3] for item in rows) == 1408
        )
    flow = right["details"]["stages"]["all"]
    steps = [
        flow.get(k, 0)
        for k in (
            "declined",
            "invalid",
            "wrong_value",
            "accidental",
            "other_unsupported",
            "reader",
            "success",
        )
    ]
    require(sum(steps) == 1408 and steps[-1] == right["counts"]["joint"])
    evidence = []
    for split, title in (("standard", "Standard"), ("transfer", "Transfer")):
        p = models[split]["candidate"]
        q = p["all_programs"]["autonomous/all"]
        require(
            q["historical"] == p["counts"]["joint"]
            and q["n"] == 1408
            and q["proven"] + q["finite"] <= 1408
        )
        evidence.append(
            (
                title,
                number(q["historical"]),
                number(q["proven"]),
                number(q["finite"]),
                number(p["proof"]["autonomous/all"].get("exact/inequivalent", 0)),
            )
        )
    return (
        header(
            "19 &nbsp; / &nbsp; Calculator use",
            "Which calculations worked?",
            "Each bar counts questions where the model chose to call, ran a supported program and finished with the correct answer. These are the original Standard scores.",
        )
        + legend((SOFT, "III.1 control"), (TEAL, "III.2"))
        + bars(rows, pitch=45)
        + "<h3>Where the new model lost answers</h3>"
        + table(
            ("No call", "Invalid run", "Wrong number", "Unsupported", "Reading or stop", "Success"),
            [(steps[0], steps[1], steps[2], steps[3] + steps[4], steps[5], number(steps[6]))],
        )
        + caption(
            "We count the first failed step. On a separate test that supplies the correct result, the control read 1,472 / 1,472 and III.2 read 1,471 / 1,472."
        )
        + "<h3>Checking the same programs more closely</h3>"
        + table(
            ("III.2", "Original", "Proven", "Finite tests only", "Credited but disproved"), evidence
        )
        + caption(
            "All columns require a correct, finished answer. Proof means the exact program or a structural equivalent. Finite agreement is weaker. Counterexamples disprove one credited program on Standard and ten on transfer."
        )
    )


def order_page(models, review):
    p = models["standard"]["candidate"]
    display = review["display_and_clock"]["display"]
    rows = []
    for op, title, minimum in (("sum", "Addition", 32), ("difference", "Ordered subtraction", 54)):
        g = display[op]
        require(
            g["n"] == 64
            and g["original"] == g["original_only"] + g["both"]
            and g["swapped"] == g["swapped_only"] + g["both"]
        )
        rows.append(
            (
                title,
                g["original"],
                g["swapped"],
                g["both"],
                64 - g["original_only"] - g["swapped"],
                minimum,
            )
        )
    require(sum(row[1] for row in rows) == p["families"]["records"]["joint"])
    state = review["state"]
    columns = []
    for split, label in (("development", "Standard"), ("transfer", "Transfer")):
        m = state[split]
        require(m["n"] == 256)
        columns.append(
            (
                label,
                m["original_changed"],
                m["original_other"],
                m["current_changed"],
                m["current_other"],
                m["all_four"],
            )
        )
    clocks = []
    for family, label in (("time", "Time only"), ("integrated", "Time and arithmetic")):
        for case in ("at least", "below"):
            row = p["details"]["clock"][family + "/" + case]
            require(row["roots"] == 32)
            clocks.append(
                (
                    label + " · " + case,
                    *(row[k] for k in ("before", "equal", "after", "missing", "complete")),
                )
            )
    return (
        header(
            "20 &nbsp; / &nbsp; State and time",
            "Does the answer survive a change?",
            "We kept the meaning fixed and reversed the order of the facts. A robust calculation must work both ways. We also kept the words fixed and changed the clock.",
        )
        + "<h3>Correct calculations across 64 pairs of displays</h3>"
        + table(("Standard", "Original", "Reversed", "Both", "Neither", "Both needed"), rows)
        + caption(
            "On the original displays III.2 chose addition on all 64 sums. In 37 of them it pointed to the latest value twice. It made the same choice on 43 of 64 transfer sums."
        )
        + "<h3>Can the model recall what changed?</h3>"
        + table(
            (
                "64 scenarios",
                "Old<br>changed",
                "Old<br>other",
                "Now<br>changed",
                "Now<br>other",
                "All four",
            ),
            columns,
        )
        + caption(
            "Each scenario asks for the earlier and current values of a revised record and an untouched record. The final column requires all four clean answers in that same scenario."
        )
        + "<h3>Crossing a time limit</h3>"
        + table(("32 scenarios each", "Before", "Equal", "After", "Missing", "All four"), clocks)
        + caption(
            "For ‘at least’, the answer should switch when elapsed time reaches the threshold. ‘Below’ requires the reverse. The last column counts entire scenarios including the missing reading."
        )
        + note(
            "<strong>Why count the group?</strong> A model that recognizes missing time and always chooses the more common answer when time is present can score three out of four. It would fail every complete transition."
        )
    )


ARMS = ("control", "candidate")


def outcome_chart(review, r):
    """A common zero-based percentage axis with exact denominators for every bar."""
    ext = load("iii-extension-result")
    display = review["display_and_clock"]["display"]
    pairs = review["comparisons"]["standard"]["control"]["pairs"]
    rows = []
    for key, label, goal in (
        ("numeric", "Clean number lookups", 651),
        ("current", "Current calculations", 90),
    ):
        v = pairs[key]["rows"]
        rows.append((label, v["before"], v["after"], v["n"], goal))
    for key, label, goal in (
        ("sum", "Sums in both orders", 32),
        ("difference", "Differences in both orders", 54),
    ):
        u = ext["contrasts"]["display"][key]
        v = display[key]
        require(u["n"] == v["n"] == 64)
        rows.append((label, u["both"], v["both"], 64, goal))
    u, v = (part["arithmetic"]["counts"]["autonomous/all"] for part in (ext, review))
    require(u["n"] == v["n"] == 896)
    rows.append(("Crossed arithmetic", u["supported_exact"], v["supported_exact"], 896, 888))
    cells = r["research"]["registered"]["paired"]["autonomous"]
    require(cells["cells"] == 192 and cells["n"] == 32 and r["native"] == review["identity"])
    rows.append(("New state tests", cells["before"], cells["after"], 192, 96))
    require([x[3] for x in rows] == [896, 128, 64, 64, 896, 192])
    x, w = 211, 300
    s = rect(0, 0, 700, 410, "#f5f8f6", 8)
    s += txt(17, 32, "Equal text exposure  /  76,369 updates", INK, 18, "start", 600)
    for col, color, title in (
        (407, SOFT, "III.1 control"),
        (517, TEAL, "III.2"),
        (594, RUST, "Minimum"),
    ):
        s += rect(col, 21, 11, 11, color, 1) + txt(col + 17, 32, title, INK, 13, "start", 500)
    for i in range(5):
        x0 = x + i * w / 4
        s += line(x0, 74, x0, 348, LINE) + txt(x0, 65, str(i * 25) + "%", SOFT, 11.8, "middle")
    s += txt(596, 65, "III.1", SOFT, 13, "end", 600) + txt(686, 65, "III.2", TEAL, 13, "end", 600)
    for j, (title, old, new, n, goal) in enumerate(rows):
        y = 82 + 46 * j
        require(0 <= old <= n and 0 <= new <= n and 0 < goal <= n)
        s += txt(17, y + 17, title, INK, 14, "start", 500)
        for offset, k, c, end in ((0, old, SOFT, 596), (14, new, TEAL, 686)):
            s += rect(x, y + offset, w * k / n, 9, c, 1) if k else dot(x, y + offset + 4.5, 2, c)
            s += txt(end, y + 17, str(k) + "/" + str(n), c, 13.5, "end", 600)
        cut = x + goal * w / n
        s += line(cut, y - 3, cut, y + 26, RUST, 2.5)
    s += line(16, 359, 684, 359)
    s += txt(
        17,
        379,
        "The orange line marks the registered minimum count. Other conditions also apply.",
        INK,
        13,
    )
    s += txt(
        17,
        397,
        "The last row requires all four naming and display variants of each calculation.",
        SOFT,
        13,
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 410" width="1050" height="615" '
        'style="width:100%;height:auto;font-family:Helvetica Neue,Arial,sans-serif" role="img" '
        'aria-label="The two models at equal text exposure, with exact counts and registered minimums">'
        "<title>Comparing Cahokia III.1 and III.2 at 30% exposure</title>" + s + "</svg>"
    )


def highlights_page(review, r):
    return (
        header(
            "Findings in brief &nbsp; / &nbsp; 18 December 2026",
            "Good arithmetic, unreliable choices",
            "We trained an 82-million-parameter model to deliberate before writing a calculation. We also changed its practice questions. We tested the combination against an earlier model that had read exactly as much text.",
        )
        + outcome_chart(review, r)
        + caption(
            "The first five rows use existing tests. In the new test, III.2 solved 33 of 192 cases across both name sets and both display orders. The earlier model solved 52."
        )
        + '<div class="side"><div><h3>What improved?</h3><p>Unwanted Standard calls fell from 24 to 2. On 512 new multi-step questions, proven answers rose from zero to 147. Overall text prediction improved slightly.</p></div>'
        "<div><h3>What broke?</h3><p>It lost 30 clean Standard lookups. On new questions with an irrelevant label, III.2 called the calculator in 95 of 128 lookups. The control did so five times.</p></div></div>"
        + note(
            '<strong>Jump to a section</strong> &nbsp; <a href="#page-3">History · 3</a> &nbsp; · &nbsp; <a href="#page-15">Migration · 15</a> &nbsp; · &nbsp; <a href="#page-17">Training · 17</a> &nbsp; · &nbsp; <a href="#page-20">Results · 20</a><br>'
            '<a href="#page-23">New tests · 23</a> &nbsp; · &nbsp; <a href="#page-29">Language · 29</a> &nbsp; · &nbsp; <a href="#page-32">Costs · 32</a> &nbsp; · &nbsp; <a href="#page-33">Decision · 33</a> &nbsp; · &nbsp; <a href="#page-34">Sources · 34</a>'
        )
    )


def state_research_page(p):
    r = p["registered"]
    auto, marker = (r["paired"][k] for k in ("autonomous", "marker"))

    def revision(arm, kind):
        return r["summary"][arm][kind]["by_revision"]

    columns = []
    for side, label in (
        ("left", "Left value"),
        ("right", "Right value"),
        ("irrelevant", "Unrelated value"),
    ):
        for op, name in (("sum", "sum"), ("difference", "difference")):
            key = side + "/" + op
            columns.append(
                (
                    label + " · " + name,
                    *[revision(a, k)[key] for k in ("autonomous", "marker") for a in ARMS],
                )
            )
    for i, stat in enumerate((auto, marker)):
        require(
            stat["cells"] == 192
            and stat["n"] == 32
            and stat["draws"] == 2000
            and stat["before"] == sum(c[1 + i * 2] for c in columns)
            and stat["after"] == sum(c[2 + i * 2] for c in columns)
            and stat["gains"] - stat["losses"] == stat["after"] - stat["before"]
            and stat["gains"] + stat["losses"] + stat["ties"] == 192
        )
    return (
        header(
            "21 &nbsp; / &nbsp; Independent questions",
            "Does the answer survive a change of names?",
            "We reserved these cases before training. Each correction must work in two fact orders with two sets of names.",
        )
        + stats(
            (ratio(auto["before"], 192), "III.1 on its own"),
            (ratio(auto["after"], 192), "III.2 on its own"),
            (ratio(marker["after"], 192), "III.2 with a call marker"),
        )
        + caption(
            "Each of 32 scenarios contributes six tests. On its own, the model must calculate and finish correctly. With the marker supplied we score its program alone."
        )
        + "<h3>Which entry changed?</h3>"
        + table(
            (
                "32 tests per row",
                "III.1<br>alone",
                "III.2<br>alone",
                "III.1<br>marker",
                "III.2<br>marker",
            ),
            columns,
        )
        + caption(
            "An unrelated edit leaves both inputs intact. Only sums allow the two numbers to trade places."
        )
        + "<h3>How much did performance change?</h3>"
        + forest([("On its own", auto), ("With marker", marker)], range(-40, 41, 10))
        + caption(
            "Difference in percentage points. Each of 2,000 draws keeps all six tests for a scenario together and balances small numbers against numbers with reserved endings."
        )
        + note(
            f"<strong>State transfer fell.</strong> III.2 gained {auto['gains']} tests and lost {auto['losses']}, with {auto['ties']} ties. We required 96 successes, a gain of ten points and two positive lower bounds. Both intervals fell below zero."
        )
    )


def addressing_page(p):
    old, new = (p[arm]["state"] for arm in ARMS)
    a, b = (arm["marker"]["all"] for arm in (old, new))
    require(a["n"] == b["n"] == 768 and a["blend/correct"] == a["final/correct"])
    labels = (
        ("raw", "Writer alone"),
        ("blend", "After original selector"),
        ("final", "After all adjustments"),
    )
    bars_data = [(label, a[k + "/correct"], b[k + "/correct"], 768) for k, label in labels]
    rows = []
    for kind, label in (
        ("original/revised", "Earlier, changed"),
        ("current/revised", "Current, changed"),
        ("original/unchanged", "Earlier, untouched"),
        ("current/unchanged", "Current, untouched"),
    ):
        x, y = old["direct"][kind], new["direct"][kind]
        c = p["candidate"]["confusions"]["state/" + kind]
        require(x["n"] == y["n"] == sum(c.values()) and y["clean"] == c.get("clean", 0))
        rows.append(
            (
                label,
                x["n"],
                x["clean"],
                y["clean"],
                c.get("wrong_version", 0),
                c.get("latest_unrelated", 0),
            )
        )
    return (
        header(
            "22 &nbsp; / &nbsp; Choosing numbers",
            "Where did the writer find its operands?",
            "We recorded the writer’s two choices before and after each learned adjustment. These choices come from the same call. A correct pair of positions can still accompany the wrong operation.",
        )
        + legend((SOFT, "III.1 control"), (TEAL, "III.2 Deliberation"))
        + bars(bars_data)
        + caption(
            "First instruction with a supplied marker. We accept either order for addition. The historical control ends at the original selector. It has no additional adjustment."
        )
        + stats(
            (str(b["final/repaired"]), "Wrong pairs corrected by the new component"),
            (str(b["final/harmed"]), "Correct pairs lost in the same step"),
            (str(b["final/same"]), "Final choices using one address twice"),
        )
        + "<h3>What if we just ask for a number?</h3>"
        + table(
            (
                "Which value?",
                "Tests",
                "III.1<br>clean",
                "III.2<br>clean",
                "Wrong<br>version",
                "Unrelated<br>revision",
            ),
            rows,
        )
        + caption(
            "For III.2 the error columns count the wrong version of the requested entry and the newest value of another entry. Other errors and unwanted calls also count against the clean total."
        )
        + note(
            "<strong>The operation matters too.</strong> On 384 differences, III.2 chose the right two positions in order 237 times. It chose subtraction 108 times and addition 276 times. Just 55 had both the right operation and positions, down from 221 for the control."
        )
    )


def timing_page(p):
    trials = p["sensitivity"]
    names = (
        ("short", "First · depth 2", "1", "1"),
        ("early", "First · depth 3", "1", "2"),
        ("primary", "Later · depth 3", "2", "1"),
    )

    def counts(mode):
        return trials["same_depth" if mode == "early" else "extra_before"]["pairs"]

    def outcome(mode):
        if mode == "primary":
            return p["registered"]["summary"]["candidate"]["cells"]
        return p["registered"]["frozen"][mode]["cells"]

    rows = []
    for mode, label, pre, post in names:
        m = outcome(mode)
        z = counts(mode)["state/marker"]
        k = "after" if mode == "primary" else "before"
        require(m["all/verified"]["n"] == m["all/marker"]["n"] == 1408 and z["n"] == 768)
        rows.append(
            (
                label,
                pre,
                post,
                z["final/correct/" + k],
                m["all/marker"]["strict"],
                m["all/verified"]["exact"],
            )
        )
    at = trials["same_depth"]["pairs"]
    auto = at["all/autonomous"]
    marker = at["all/marker"]
    require(
        auto["route_changes"] == 0
        and trials["extra_after"]["pairs"]["all/marker"]["changed_tape"] == 0
    )
    timing = []
    for k, task in (
        ("state", "Updated entries"),
        ("routing", "Routing questions"),
        ("chain", "Longer calculations"),
        ("all", "All required calls"),
    ):
        v = at[k + "/autonomous"]
        timing.append((task, v["n"], v["before"], v["after"], v["gained"], v["lost"]))
    return (
        header(
            "23 &nbsp; / &nbsp; A timing test on frozen weights",
            "What does one more pass buy?",
            "We moved the calculator call earlier in the same trained III.2 model. At depth three, writing later trades one pass with the result for one more pass to decide what to write.",
        )
        + table(
            (
                "Writer timing",
                "Before",
                "After",
                "Addresses<br>/ 768",
                "Programs<br>/ 1,408",
                "Reading<br>/ 1,408",
            ),
            rows,
        )
        + caption(
            "Before includes the pass that writes. After counts later shared passes. All versions have the final layers and reader. We check addresses on state questions, programs with a marker and reading with a verified number."
        )
        + "<h3>Independent answers at the same depth</h3>"
        + table(("Task", "Cases", "Early", "Later", "Gains", "Losses"), timing)
        + caption(
            "Both versions make their own calls at depth three. A success needs a proven program and an exact, finished answer. The depth-two intervention did not collect autonomous runs."
        )
        + stats(
            (number(marker["changed_tape"]), "Programs changed with a supplied marker"),
            (number(auto["route_changes"]), "Call decisions changed at depth three"),
            (number(marker["valid_same_features"]), "Pairs returned the very same valid features"),
        )
        + f"<p>Among identical returns, reading gained {marker['rescued_read']} answers and lost {marker['lost_read']}. Writing later corrected 18 address pairs and broke 15. Gains on state questions fell short of the loss on longer calculations.</p>"
        + note(
            "<strong>How to interpret this test.</strong> This is sensitivity to timing on one set of weights. Changing total depth also changes the model’s depth signals. Only a matched training comparison could isolate the effect of learning with a later commitment.",
            True,
        )
    )


def routing_page(p):
    r = p["registered"]["summary"]
    groups = [
        (size + "/" + act, caption)
        for size, label in (("binary", "Two values"), ("reduction", "Three values"))
        for act, caption in (("direct", label + " · look up"), ("required", label + " · calculate"))
    ]
    rows = []
    for k, task in groups:
        control, actual = (r[arm]["challenges"]["routing"][k] for arm in ARMS)
        neutral, cue = (p["candidate"]["routing"][k + "/" + s] for s in ("neutral", "cue"))
        require(
            control["n"] == actual["n"] == 32
            and actual["cue"] - actual["neutral"] == actual["new_calls"] - actual["lost_calls"]
            and (neutral["called"], cue["called"]) == (actual["neutral"], actual["cue"])
        )
        rows.append(
            (
                task,
                f"{control['neutral']} → {control['cue']}",
                f"{actual['neutral']} → {actual['cue']}",
                actual["new_calls"],
                actual["lost_calls"],
                f"{neutral['probability']:.2f} → {cue['probability']:.2f}",
            )
        )
    data = []
    for key, label, n in (
        ("routing/direct", "Clean lookups", 128),
        ("routing/required", "Complete calculations", 128),
        ("routing/marker", "Proven programs", 128),
        ("routing/verified", "Read a verified number", 128),
        ("routing/whole", "All four requests", 64),
    ):
        a = p["matched"][key]
        require(a["n"] == n)
        data.append((label, a["before"], a["after"], n))
    return (
        header(
            "24 &nbsp; / &nbsp; Call decisions",
            "Does a stray arithmetic word matter?",
            "Each scenario asks for a lookup and a calculation on the same facts. We replace a neutral label with an arithmetic word of matching token length. Both labels are explicitly irrelevant.",
        )
        + "<h3>Calls out of 32, from neutral label to arithmetic label</h3>"
        + table(("Task", "III.1", "III.2", "Added", "Lost", "III.2 mean<br>probability"), rows)
        + caption(
            "Added and lost count switches on the very same question in III.2. The last column shows how likely a call was before the model chose its first token."
        )
        + "<h3>Calling is only the first step</h3>"
        + legend((SOFT, "III.1 control"), (TEAL, "III.2 Deliberation"))
        + bars(data, pitch=42)
        + caption(
            "A complete calculation requires a correct autonomous program and answer. Rows three and four supply the marker or the number. The bottom row requires both lookups and both calculations without help."
        )
        + note(
            f"<strong>An unexpected failure.</strong> III.2 made {r['candidate']['challenges']['counts']['false_calls']} unwanted calls. Of these, 47 already occurred with a neutral label. Swapping the label triggered just one new call. The target was 48 complete scenarios with zero false calls."
        )
    )


def clock_page(p):
    a, b = (p[arm]["boundary"] for arm in ARMS)
    x = b["groups"]["elapsed/all"]
    y = b["groups"]["threshold/all"]
    require(x["complete"] == x["solved_tie_equal"] == 1 and x["margin_crossed"] == 0)
    offsets = ("far_below", "below", "equal", "above", "far_above")
    numbers = []
    for family, name in (("threshold", "Text"), ("elapsed", "Time")):
        for arm, model in ((a, "III.1"), (b, "III.2")):
            g = arm["groups"][family + "/all"]
            require(g["n"] == 128)
            numbers.append(
                (
                    f"{name} · {model}",
                    *[g[off] for off in offsets],
                    g.get("missing", "—"),
                    g["complete"],
                )
            )
    measures = [
        ("Right margin direction", "correct_direction"),
        ("Margin crosses zero", "margin_crossed"),
        ("Both answers correct", "crossed"),
        ("All six correct", "complete"),
    ]
    prior = a["groups"]["elapsed/all"]
    return (
        header(
            "25 &nbsp; / &nbsp; Thresholds and clocks",
            "When did the answer switch?",
            "A threshold is the point where a choice should change. Each test includes equality, both neighbors and two more distant values. The clock test also removes the time reading.",
        )
        + table(
            (
                "Test / 128",
                "Far<br>below",
                "One<br>below",
                "Equal",
                "One<br>above",
                "Far<br>above",
                "Time<br>absent",
                "All",
            ),
            numbers,
        )
        + caption(
            "In text the model selects a value from two branches. In the time test the wording stays fixed while the clock changes. All requires every answer in the set, with a normal stop and no tool call."
        )
        + "<h3>From a clock signal to an answer</h3>"
        + legend((SOFT, "III.1 control"), (TEAL, "III.2 Deliberation"))
        + bars([(name, prior[k], x[k], 128) for name, k in measures], pitch=43)
        + caption(
            "We compare the scores for yes and no in the direction required by the question. A positive shift helps, but the preferred token needs to change at the boundary. ‘Both’ counts correct answers just before the threshold and at equality."
        )
        + f"<p>III.2 solved one complete time set. Its yes and no scores tied at equality. In {x['constant']}/128 time sets and {y['constant']}/128 text sets it gave the same reply across all five values. Adding the date and time of day changed {b['flips']['utc_switches']}/384 replies.</p>"
        + note(
            f"<strong>A separate test of irrelevance.</strong> When the task asked for a fixed reading, III.2 answered correctly throughout {p['matched']['invariance']['after']}/32 scenarios, including the missing clock. The goal was 30."
        )
    )


def chains_page(p, d):
    a, b = (p[arm] for arm in ARMS)
    table_rows = []
    for n in (3, 4, 6, 8):
        key = "size/" + str(n)
        old, new = (w["chain"][key] for w in (a, b))
        require(old["n"] == new["n"] == 128)
        table_rows.append(
            (
                str(n),
                old["autonomous"],
                new["autonomous"],
                new["called"],
                new["proven"],
                new["all_reach_last"],
                new["verified"],
            )
        )
    end = b["chain"]["all"]
    require(end["n"] == 512 and all(p["matched"][f"chain/{n}"]["after"] == 0 for n in (3, 4, 6, 8)))
    m = d["models"]["candidate"]["paths"]
    rows = []
    for arm in ARMS:
        x = p["registered"]["summary"][arm]["cells"]
        label = "III.1" if arm == "control" else "III.2"
        for k, title in (("required", "alone"), ("marker", "marker")):
            data = x["chain/" + k]
            require(data["n"] == 512)
            rows.append(
                (
                    label + " · " + title,
                    data["computed"],
                    data["historical"],
                    data["strict"],
                    data.get("inequivalent", 0),
                )
            )
    return (
        header(
            "26 &nbsp; / &nbsp; Multi-step calculation",
            "Did every number reach the result?",
            "The task asks for a sum, minimum, maximum or sum after a separate charge. Every extra value needs another step. We follow intermediate results to see which numbers enter the last calculation.",
        )
        + table(
            (
                "Values",
                "III.1<br>alone",
                "III.2<br>alone",
                "III.2<br>calls",
                "Program<br>proven",
                "All inputs<br>reach end",
                "Verified<br>reading",
            ),
            table_rows,
        )
        + caption(
            "Each row has 128 questions. The last three columns test III.2 with a supplied marker or a supplied number. III.2 never solved all four operations on the same list. The target was 16 of 32 lists at each length."
        )
        + stats(
            (ratio(end["shorter"], 512), "Programs shorter than the reference"),
            (ratio(end["any_dependency"], 512), "Programs using a prior result"),
            (ratio(end["verified"], 512), "Correct answers given the right number"),
        )
        + "<h3>How a stronger program check changes the picture</h3>"
        + table(
            (
                "Out of 512",
                "Right<br>return",
                "Original<br>credit",
                "Proven<br>credit",
                "Disproved<br>programs",
            ),
            rows,
        )
        + caption(
            "‘Alone’ requires a correct final answer for credit. ‘Marker’ scores just the program. Disproved includes wrong results and programs that fail only on changed inputs. An omitted call earns no credit."
        )
        + note(
            f"<strong>Transfer was uneven.</strong> Of 236 apparent successes, 78 matched the reference and 69 were equivalent. A change of inputs disproved 89. On Standard, III.2 wrote one instruction for {m['reduction'].get('length/1', 0)} of 256 reductions with a supplied marker."
        )
    )


def language_research_page(d):
    m = d["models"]

    def evidence(arm, domain):
        return m[arm]["language"]["2"]["domains"][domain]

    rows = []
    for key, label in (
        ("dialogue", "Dialogue"),
        ("educational", "Educational"),
        ("encyclopedic", "Encyclopedic"),
        ("math", "Math"),
        ("python", "Python"),
        ("records", "Records"),
        ("science", "Science"),
        ("pooled", "All text"),
    ):
        a, b = (evidence(arm, key) for arm in ARMS)
        q = d["language"]["2"][key]
        require(a["groups"] == b["groups"] == q["n"] and a["bytes"] == b["bytes"])
        rows.append(
            (
                label,
                f"{a['bpb']:.4f}",
                f"{b['bpb']:.4f}",
                f"{signed(b['bpb'] / a['bpb'] - 1, 2)}%",
                ratio(q["better"], q["n"]),
            )
        )
    u, v = (m[arm]["practical"] for arm in ARMS)
    practical = []
    for key, label in (("pooled", "All"), ("python", "Python")):
        for name, source in (("III.1", u), ("III.2", v)):
            r = source["cuts"][key]["counts"]
            practical.append(
                (label + " · " + name, r["n"], r["first"], r["four"], r["full"], r["controls"])
            )
    q = d["language"]["2"]["pooled"]
    syntax = v["syntax"]
    prefix = d["contrasts"]["python"]["prefix"]
    return (
        header(
            "27 &nbsp; / &nbsp; Language and Python",
            "Better prediction can be hard to see",
            "Both models read the same 168 documents at depth two. Fewer bits per byte means better prediction. The last column gives each document one vote, regardless of length.",
        )
        + table(("Domain", "III.1", "III.2", "Change", "Better documents"), rows, "compact")
        + caption(
            f"Across equally weighted documents the change was {q['delta']:+.4f} bits per byte. The paired 95% interval ran from {q['interval'][0]:+.4f} to {q['interval'][1]:+.4f}. The all-text score in the table weights documents by their byte counts."
        )
        + "<h3>How well can it continue a passage without help?</h3>"
        + table(("Text", "Cuts", "First token", "First four", "All 16", "Controls"), practical)
        + caption(
            "From each cut we generated 16 tokens without showing the continuation. The three match columns count exact starts of increasing length. Controls count continuations with a special token. Many other continuations could make sense."
        )
        + note(
            f"<strong>Python continuations.</strong> The opening match shortened by {abs(prefix['delta']):.2f} tokens on average. The 95% interval for the change was {prefix['interval'][0]:+.2f} to {prefix['interval'][1]:+.2f} tokens across {prefix['n']} documents.<br><strong>Syntax.</strong> After replacing 16 tokens at the first cut, {u['syntax']['retained']} of {syntax['reference']} documents still parsed for III.1 and {syntax['retained']} for III.2. We never executed generated code."
        )
    )


def depth_results_page(d):
    candidate = d["models"]["candidate"]
    rows = []
    for name, arm in (("III.1", "control"), ("III.2", "candidate")):
        m = d["models"][arm]
        for depth in ("1", "2", "3"):
            results = m["depth"]["measured"]
            total, lookup, calc = (results[k + "/" + depth] for k in ("all", "direct", "required"))
            language = m["language"][depth]["domains"]
            require(
                lookup["n"] + calc["n"] == total["n"] == 288
                and lookup["success"] + calc["success"] == total["success"]
            )
            rows.append(
                (
                    name + " · " + depth,
                    ratio(lookup["success"], lookup["n"]),
                    ratio(calc["success"], calc["n"]),
                    total["success"],
                    f"{1000 * total['median_seconds']:.1f}",
                    f"{language['pooled']['bpb']:.4f}",
                    f"{language['python']['bpb']:.4f}",
                )
            )
    shifts = []
    for key in ("12", "23", "13"):
        v = candidate["depth"]["changes"]["all/" + key]
        shifts.append(
            (
                key[0] + " → " + key[1],
                v["gains"],
                v["losses"],
                v["switch_call"],
                v["support_change_on_call"],
                v["both_supported"],
            )
        )
    return (
        header(
            "28 &nbsp; / &nbsp; Recurrent depth",
            "How many passes are useful?",
            "We varied the number of passes through two shared layers on 288 questions from 72 Standard scenarios and on 168 documents.",
        )
        + table(("Model · passes", "Direct", "Required", "Total", "ms", "Text", "Python"), rows)
        + caption(
            "We count correct answers, median time per reply and bits per byte for all text and Python. These questions differ from the timing test on page 25."
        )
        + "<h3>What changed on the same III.2 requests?</h3>"
        + table(
            (
                "Passes",
                "Gained",
                "Lost",
                "Call<br>switched",
                "Support<br>switched",
                "Supported<br>at both",
            ),
            shifts,
        )
        + caption(
            "The last two columns compare programs when both versions called. Gains and losses cover all answers."
        )
        + forest(
            [
                (a + " to " + b + " passes", candidate["depth"]["paired"]["all/" + a + b])
                for a, b in ("12", "23", "13")
            ],
            range(-6, 7, 2),
        )
        + caption(
            "Change in percentage points. We resampled whole scenarios within nine task families."
        )
        + note(
            "<strong>At three passes</strong> III.2 predicted text better but lost eight answers overall and took longer. Each pass also changes the model’s depth signal."
        )
    )


def wording_page(d):
    a, b = (d["models"][k] for k in ARMS)
    bins = []
    for k, title in (
        ("ordinary", "Ordinary subtraction"),
        ("ordinary_renamed", "With new names"),
        ("deducted", "Deducted"),
        ("deducted_renamed", "Deducted, new names"),
        ("away", "Taken away"),
    ):
        x, y = (arm["roles"][k] for arm in (a, b))
        require(x["marker"]["counts"]["n"] == y["marker"]["counts"]["n"] == 384)
        bins.append((title, x["joint"], y["joint"], 384))
    entry = b["roles"]["deducted"]
    counts = entry["marker"]["counts"]
    v = b["paths"]["all"]
    require(v["autonomous_faithful_wrong"] == v["autonomous_wrong"] == 390 and counts["n"] == 384)
    return (
        header(
            "29 &nbsp; / &nbsp; What went wrong",
            "A familiar calculation in new words",
            "An ordinary subtraction request gives the starting value first. Other sentences mention the amount to take away first. The model has to interpret the wording to get the order right.",
        )
        + legend((SOFT, "III.1 control"), (TEAL, "III.2 Deliberation"))
        + bars(bins, pitch=45)
        + caption(
            "Supported, exact answers on the matched role test. Every row has 32 scenarios, each with 12 requests. These phrasings are diagnostic challenges."
        )
        + "<h3>What happened on the ‘deducted’ questions?</h3>"
        + stats(
            (str(entry["calls"]), "Unassisted calls in 384 requests"),
            (str(counts["operation"]), "Correct first operations when forced to write"),
            (str(counts["supported"]), "Supported programs when forced to write"),
        )
        + "<p>III.2 failed to call on most questions. Supplying the call marker exposed a second problem. Even with that help, the model usually chose an operation other than subtraction.</p>"
        + "<h3>When the calculator returns the wrong number</h3>"
        + f"<p>On a separate test, the Standard panel, III.2 read the wrong number faithfully in all {v['autonomous_wrong']} cases where its program returned a wrong value. The calculator ran the chosen program. The reader then reproduced the result and stopped normally.</p>"
        + note(
            "<strong>Why this matters.</strong> A fluent, well-formatted number can come from the wrong calculation. Check the choice of operation and operands before relying on the answer.",
            True,
        )
    )


def release_page(r, t, s):
    """Use charged durations from closed ledger rows instead of adding inner timers."""
    from datetime import datetime

    rows = r["ledger"]["items"]
    last = r["ledger"]["after"]
    all_costs = [a["ledger"]["seconds"] for a in rows]
    spent = sum(all_costs)
    elapsed = datetime.fromisoformat(rows[-1]["ledger"]["finish_utc"]).timestamp() - 1797550678
    mib = 2**20
    gib = 2**30
    available = s["usage"]["available_bytes"]
    allocated = s["totals"]["allocated"]
    require(
        [a["ledger"]["id"] for a in rows] == list(range(454, 466))
        and 0 < spent <= 79200
        and spent <= elapsed <= 108000
        and s["tail"] == last["tail"] == 465
        and s["ledger"] == last["digest"]
        and s["current"]["checkpoint"] == r["checkpoint"] == t["proof"]["checkpoint"]
        and s["current"]["pinned"]
        and not s["current"]["staging_entries"]
        and abs(sum(all_costs[3:6]) - t["charged"]) < 1e-6
        and s["usage"]["project_allocated_bytes"] == allocated
    )
    parts = [
        ("454–456", "Prepare data, test the source and migrate", 0, 3),
        ("457–459", "Qualify and train the successor", 3, 6),
        ("460", "Evaluate on Standard and transfer", 6, 7),
        ("461–462", "Measure the two models in detail", 7, 9),
        ("463–464", "Run the independent research questions", 9, 11),
        ("465", "Rebuild the inputs and verify the results", 11, 12),
    ]
    groups = []
    picture = ""
    pos = 1.0
    for j, (labels, title, left, right) in enumerate(parts):
        amount = sum(all_costs[left:right])
        groups.append((labels, title, f"{amount:,.1f}", f"{100 * amount / spent:.1f}%"))
        width = 698 * amount / spent
        picture += rect(pos, 5, width, 26, TEAL if j == 1 else INK if not j else SOFT)
        pos += width
    picture += txt(1, 53, "Preparation and source", INK, 13, "start", 600)
    picture += txt(350, 53, "Training", TEAL, 14, "middle", 600)
    picture += txt(699, 53, "Assessment and verification", SOFT, 13, "end", 600)
    initial = load("iii-binding-storage")
    require(initial["tail"] == 453 and initial["totals"]["allocated"] == 35437592576)
    extra = (allocated - initial["totals"]["allocated"]) / gib
    remaining = 944656384 - t["targets"]
    return (
        header(
            "30 &nbsp; / &nbsp; Time and storage",
            "The cost of the complete release",
            "One M3 Pro MacBook ran the full sequence. Charged time counts active jobs. Elapsed time starts at the operator’s instruction and also includes development, handoffs and checks.",
        )
        + stats(
            (f"{spent / 3600:.2f} h", "Charged to III.2"),
            (f"{elapsed / 3600:.2f} h", "Elapsed to verification"),
            (f"{t['charged_rate']:,.0f}", "Text targets per charged training second"),
        )
        + svg(59, picture, "How the release used its charged time")
        + table(("Ledger rows", "Work", "Seconds", "Share"), groups)
        + caption(
            "The prior Binding training has its own charges. The first 128 updates of III.2 count once, inside the training line. All assessments left the saved model and optimizer unchanged."
        )
        + "<h3>Storage on the same Mac</h3>"
        + f"<p>The campaign occupied {allocated / gib:.2f} GiB after verification, up {extra:.2f} GiB from the transition. Its {s['totals']['links']} additional file links shared {s['totals']['repeated_allocation'] / gib:.2f} GiB of allocation. We counted each underlying file once. The volume had {available / gib:.1f} GiB free.</p>"
        + f"<p>The final checkpoint and rollback copies remain available. The model and optimizer together need {718021092 / mib:,.1f} MiB of raw tensor storage per full save. Peak MLX allocation during training was {max(x['memory']['peak'] for x in t['attempts']) / gib:.2f} GiB.</p>"
        + note(
            f"<strong>What remains?</strong> Another {remaining:,} text targets would take about {remaining / t['charged_rate'] / 3600:.1f} charged hours at the observed rate, before further evaluations or changes in workload. This is a projection. The failed recovery checks prevent the next training stage."
        )
    )


def discussion_page(r):
    overall = r["decision"]["outcome"]
    general = r["research"]["registered"]
    old, new = (general["summary"][arm]["median_seconds"] * 1000 for arm in ARMS)
    require(
        not r["eligible"]
        and not overall["passed"]
        and len(overall["primary"]) == 2
        and len(overall["recovery"]) == 6
        and len(overall["preserved"]) == 12
    )
    checks = [
        ("Positive paired results", overall["primary"], "beats the equal-exposure model"),
        ("Recovery", overall["recovery"], "recovers the earlier strengths"),
        ("Preservation", overall["preserved"], "keeps other skills within limits"),
        ("New state and cost tests", general["checks"], "generalizes at acceptable cost"),
    ]
    rows = [(title, ratio(sum(v.values()), len(v)), meaning) for title, v, meaning in checks]
    return (
        header(
            "31 &nbsp; / &nbsp; Discussion",
            "Keep the earlier model as the fallback",
            "The experiment reached the fixed milestone and completed verification. III.2 missed the requirements for the next stage. Both 76,369 models remain available for research.",
        )
        + table(("Required checks", "Passed", "A complete pass means the model…"), rows, "left")
        + caption(
            "All mandatory checks must pass. The earlier companion test also failed on unnecessary calls. Exploratory challenges do not decide advancement."
        )
        + f"<p>On the independent questions, median time per reply rose from {old:.1f} to {new:.1f} milliseconds. That {100 * (new / old - 1):.1f}% increase exceeded the 10% limit. III.2 also called the calculator more often.</p>"
        + "<h3>Why not just train longer?</h3>"
        + "<p>The revised III.1 model at 40,783 answered 651 of 896 direct number questions and made no unwanted calls. After more text and new practice, III.2 answered 523 cleanly. The gains in text prediction came with weaker performance on important lookups. Neither is ready to use as a reliable record keeper.</p>"
        + "<h3>One test worth doing next</h3>"
        + "<p>Run one matched comparison from the saved migration point. Keep the architecture, text, training budget and task mix fixed. Separate the phrasing from the roles. Vary the operation, role order, position of incidental words and setting independently. Ask for old and current values of the same entry under alternate wordings.</p>"
        + "<p>Reserve new names and language before training. Compare with the frozen III.2 model on those same questions. Require gains on whole scenarios and retain the original tests for reading, routing, time, text and Python. Reject the change if the model only improves on familiar phrasing.</p>"
        + note(
            "<strong>Scope of the finding.</strong> We trained one successor. Results describe these models and questions. Changes to architecture and supervision occurred together. The proposed comparison has not been run."
        )
    )


def sources_page():
    docs = [
        ("History", "MODEL_CARD.md", "Model card and earlier generations"),
        (
            "Matched comparison",
            "docs/iii/RETENTION_RESULTS.md",
            "Training design and results through update 40,783",
        ),
        (
            "Longer training",
            "docs/iii/EXTENSION_REVIEW.md",
            "The 76,369 review, error analysis and paired changes",
        ),
        (
            "Training costs",
            "docs/iii/EXTENSION_TRAINING.md",
            "Update timings, device usage and checkpoint costs",
        ),
        ("Measurement", "docs/iii/PROGRAM_AUDIT.md", "Semantic verification with real WebAssembly"),
        ("Transition", "docs/iii/BINDING_TRAINING.md", "Binding training and its early conclusion"),
        (
            "Successor",
            "docs/iii/DELIBERATION_PROTOCOL.md",
            "Prospective criteria, migration and independent tests",
        ),
    ]
    docs.append(
        (
            "Measurement at 49,161",
            "docs/iii/DELIBERATION_BASELINE.md",
            "Incoming performance and stronger program checks",
        )
    )
    docs.extend(
        [
            (
                "Speed and storage",
                "docs/iii/DELIBERATION_TRAINING.md",
                "Training, checkpoint checks and costs at 30%",
            ),
            (
                "Native comparison",
                "docs/iii/DELIBERATION_REVIEW.md",
                "Scores, transfers and the new program audit",
            ),
        ]
    )
    docs.extend(
        [
            (
                "Matched tests",
                "docs/iii/DELIBERATION_DIAGNOSTICS.md",
                "Writer, reader, wording, gradients and depth",
            ),
            (
                "Outcome",
                "docs/iii/DELIBERATION_RESULTS.md",
                "Independent panel, decision and recommendation",
            ),
        ]
    )
    href = [(title, reference(path, label)) for title, path, label in docs]
    return (
        header(
            "32 &nbsp; / &nbsp; Methods and sources",
            "How to check the findings",
            "Use the links below to inspect the methods, data summaries and code.",
        )
        + table(("Evidence", "Open the project record"), href, "left")
        + "<h3>Reading the evidence</h3>"
        '<p class="fine">Standard measures development progress. Transfer changes inputs. We resample linked questions together. Repeated use of these tests can shape later research choices.</p>'
        '<p class="fine">We combined recurrent layers and a learned writer and reader in Apple MLX. Muon and AdamW updated the weights. '
        + reference("docs/training-plan.md", "Training plan and research references")
        + ".</p>"
        + "<h3>What these measurements can establish</h3>"
        + "<p>Two training histories share a common ancestor and the same later text. They differ in practice examples, calculation timing and learned components. A gain measures the combination. A loss can also have several causes.</p>"
        + note(
            "<strong>What stays private?</strong> We share code, counts, thresholds and checksums. Training text, weights, evaluation questions, individual answers and raw generations stay on the original computer. The protected final evaluation remains sealed."
        )
    )


def inputs_page():
    return (
        header(
            "33 &nbsp; / &nbsp; Research record",
            "Reproducing the evidence",
            "Each link opens the aggregate that supplied a figure or table. The code checks the full digital fingerprint of each file. The first 16 characters are shown here for comparison.",
        )
        + "<h3>Public inputs and identity prefixes</h3>"
        + '<div class="index">'
        + "".join(
            f'<a href="{REPO}/blob/main/docs/figures/{name}.json"><span>{name.removeprefix("iii-").replace("deliberation-", "III.2 · ")}</span><code>{v[:16]}</code></a>'
            for name, v in SOURCES.items()
        )
        + "</div>"
        + caption(
            "The builder checks each full digest. Repeating the experiments requires private data and model files."
        )
        + "<h3>How to read or rebuild the draft</h3>"
        + "<p>Use the public files and the paper source below to reproduce the tables and diagrams. The project records give the exact steps for replaying the aggregate checks. Independent reconstruction from the raw evidence requires the private files.</p>"
        + table(
            ("Resource", "Open on GitHub"),
            [
                (
                    "Paper",
                    reference(
                        "docs/figures/README.md#deliberation-research-draft",
                        "Rendering and verification instructions",
                    ),
                ),
                (
                    "Research",
                    reference(
                        "docs/iii/OPERATIONS.md#reproducing-deliberation-milestones",
                        "Replay the milestone summaries",
                    ),
                ),
                (
                    "Independent tests",
                    reference(
                        "docs/iii/GENERALIZATION.md", "Evaluation design and shortcut controls"
                    ),
                ),
                (
                    "Code",
                    reference(
                        "scripts/deliberation/spec.py", "Architecture and migration inventory"
                    ),
                ),
            ],
            "left",
        )
        + f'<p class="keyline"><a href="{REPO}">github.com/lukifer23/Cahokia-98M-MLX</a> &nbsp; · &nbsp; '
        + reference("scripts/iii_paper.py", "Paper source")
        + "</p>"
    )


def pages():
    p, r, t, e, a, b, m, z = read()
    data, base, move, q = transition_records(z)
    review = load("iii-deliberation-review")
    training = load("iii-deliberation-training")
    observations = endpoint_panels(base, training, review)
    final = load("iii-deliberation-result")
    disk = load("iii-deliberation-result-storage")
    panel, diagnostics = final["research"], final["diagnostics"]
    require(
        final["complete"]
        and not final["eligible"]
        and final["native"] == review["identity"]
        and final["training"] == training["identity"] == disk["training"]
        and final["checkpoint"] == disk["current"]["checkpoint"]
        and final["material"] == training["material"]
        and panel["observed"] == {k: v["checkpoint"] for k, v in diagnostics["models"].items()}
    )
    return [
        (
            "Working paper",
            cover(
                "18 December 2026",
                "Verified results at 30% exposure. See page 2 for the findings and page 33 for the decision.",
                review,
            ),
        ),
        ("Key findings", highlights_page(review, final)),
        ("Background", history()),
        ("Model and task", path_page(e)),
        ("Matched evidence", matched_page(p, r, m)),
        ("Longitudinal evidence", longer_page(p, e)),
        ("Counterfactuals", state_page(r, e, b)),
        ("Language quality", language_page(p, e, m)),
        ("Verification", audit_page(a, b)),
        ("Machine and cost", cost_page(t)),
        ("The transition", transition_page(z)),
        ("Baseline", baseline_page(base)),
        ("Error analysis", address_page(base)),
        ("Deliberation", architecture_page()),
        ("Weight transfer", migration_page(move, q)),
        ("Practice and text", curriculum_page(data)),
        ("III.2 training", training_page(load("iii-deliberation-training"))),
        (
            "30% milestone",
            completion_page(
                load("iii-deliberation-training"),
                load("iii-deliberation-segment"),
                load("iii-deliberation-quarter"),
            ),
        ),
        ("Evaluation design", method_page()),
        ("Matched results", endpoint_page(observations, review)),
        ("Program verification", programs_page(observations)),
        ("State and time", order_page(observations, review)),
        ("Independent evaluation", state_research_page(panel)),
        ("Operand choices", addressing_page(panel)),
        ("Writer timing", timing_page(panel)),
        ("Routing", routing_page(panel)),
        ("Conditional reasoning", clock_page(panel)),
        ("Program composition", chains_page(panel, diagnostics)),
        ("Practical language", language_research_page(diagnostics)),
        ("Inference", depth_results_page(diagnostics)),
        ("Learning from errors", wording_page(diagnostics)),
        ("Cost of the release", release_page(final, training, disk)),
        ("What comes next", discussion_page(final)),
        ("Notes and references", sources_page()),
        ("Evidence index", inputs_page()),
    ]


def manuscript():
    parts = pages()
    full = []
    for i, (title, body) in enumerate(parts, 1):
        full.append(
            f'<section id="page-{i}" class="{"cover" if i == 1 else ""}"><header><strong><i></i>Cahokia</strong>'
            f"<span>{title}</span><span>III.2 &nbsp;/&nbsp; Draft</span></header><main>{body}</main>"
            "<footer><span>Cahokia Research &nbsp; / &nbsp; Deliberation</span>"
            '<a href="#page-2">Key findings and contents</a>'
            f"<b>{i:02} &nbsp; / &nbsp; {len(parts):02}</b></footer></section>"
        )
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Cahokia III.2 — Deliberation | Research draft</title><style>{CSS}</style></head><body>'
        + "".join(full)
        + """
<script>
function checkLayout() {
  for (const s of document.querySelectorAll("section")) {
    const main=s.querySelector("main"), f=s.querySelector("footer").getBoundingClientRect();
    const edge=main.getBoundingClientRect(), extra=edge.bottom-f.top+8;
    const bad=Array.from(main.querySelectorAll("svg text,table,td,p")).some(el=>{
       const b=el.getBoundingClientRect();return b.right>edge.right+5 || b.left<edge.left-5;
    });
    s.dataset.spare=Math.floor(-extra);
    s.classList.toggle("bad-fit", extra>0 || bad);
  }
}
window.addEventListener("load",checkLayout);
window.addEventListener("beforeprint",checkLayout);
</script>
</body></html>"""
    )


def print_pdf(html, dest, browser):
    browser = (
        browser
        or which("chromium")
        or which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        source = root / "paper.html"
        source.write_text(html)
        output = root / "paper.pdf"
        subprocess.run(
            [
                str(browser),
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-extensions",
                "--no-first-run",
                "--no-default-browser-check",
                "--no-pdf-header-footer",
                f"--user-data-dir={root / 'profile'}",
                f"--print-to-pdf={output}",
                source.as_uri(),
            ],
            check=True,
            timeout=75,
        )
        proof = subprocess.check_output(["pdftotext", "-layout", str(output), "-"]).decode()
        data = output.read_bytes()
        require(proof.count("\f") == html.count("<section ") and "LAYOUT OVERFLOW" not in proof)
        require(data.startswith(b"%PDF-") and len(data) < 2_000_000)
        require(
            not any(w in data for w in (b"file://", b"/Users/", b"/JavaScript", b"/EmbeddedFiles"))
        )
        dest.write_bytes(data)
        print(dest.name, len(data), sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--summary-svg", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    if not any((args.html, args.pdf, args.summary_svg)):
        parser.error("choose --html, --pdf or --summary-svg")
    html = manuscript()
    if args.summary_svg:
        plot = outcome_chart(load("iii-deliberation-review"), load("iii-deliberation-result"))
        require(html.count(plot) == 1)
        args.summary_svg.write_text(plot + "\n")
    if args.html:
        args.html.write_text(html)
    if args.pdf:
        print_pdf(html, args.pdf, args.browser)


if __name__ == "__main__":
    main()
