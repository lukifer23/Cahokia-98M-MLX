#!/usr/bin/env python3
"""Render publication figures from Cahokia's sanitized CSV and JSON exports."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

INK, MUTED, GRID = "#182331", "#47586b", "#dde5ed"
DEPTH = {"Fast": "#1f6688", "Standard": "#a1432f", "Deep": "#547435"}
SOURCES = {"all": INK, "educational": "#1f6688", "encyclopedic": "#865189", "code": "#547435"}


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.spines.bottom": False, "axes.axisbelow": True, "grid.color": GRID,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def heading(fig, title, subtitle, note):
    fig.text(.11, .94, title, fontsize=19, fontweight="bold", va="top")
    fig.text(.11, .866, subtitle, fontsize=9.5, color=MUTED, va="top")
    fig.text(.11, .036, note, fontsize=8, color=MUTED, va="bottom")


def finish(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=200, metadata={"Software": "Cahokia research plots"})
    plt.close(fig)


def validation(source, output):
    rows = table(source)
    latest_update = max(int(row["update"]) for row in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["domain"]].append((int(row["applied_targets"]) / 1e6, float(row["bits_per_byte"])))
    fig, ax = plt.subplots(figsize=(8.4, 4.55))
    fig.subplots_adjust(left=.11, right=.96, top=.78, bottom=.18)
    for domain, shade in SOURCES.items():
        x, y = zip(*sorted(groups[domain]), strict=True)
        ax.plot(x, y, marker="o", ms=4 if domain == "all" else 3, lw=2.5 if domain == "all" else 1.4,
                color=shade, label={"all": "All sources", "encyclopedic": "Wikipedia"}.get(domain, domain.title()),
                zorder=4 if domain == "all" else 3)
    x, y = max(groups["all"])
    ax.annotate(f"{y:.3f}", (x, y), xytext=(8, 1), textcoords="offset points", color=INK, fontweight="bold")
    ax.set(xlabel="Applied training targets (millions)", ylabel="Bits per original UTF-8 byte")
    ax.set_xlim(-.35, x * 1.13)
    ax.grid(axis="y")
    ax.legend(ncols=2, loc="upper right")
    heading(fig, "Held-out prediction across training", "Standard depth · 72 documents · 1,024-token context",
            f"Fixed language validation logs through update {latest_update:,}. Lower loss is better.")
    finish(fig, output, "standard-validation")


def cost(source, output):
    rows = table(source)
    names = [row["depth"] for row in rows]
    colors = [DEPTH[name] for name in names]
    rates = [float(row["useful_targets_per_second"]) for row in rows]
    medians = [float(row["median_update_seconds"]) for row in rows]
    tails = [float(row["p95_update_seconds"]) for row in rows]
    fig, (speed, latency) = plt.subplots(1, 2, figsize=(8.4, 4.55), sharey=True, gridspec_kw={"wspace": .22})
    fig.subplots_adjust(left=.15, right=.95, top=.73, bottom=.18)
    positions = list(range(len(names)))
    speed.barh(positions, rates, height=.38, color=colors)
    for pos, rate in zip(positions, rates, strict=True):
        speed.text(rate + 45, pos, f"{rate:,.0f}", va="center", fontsize=9, color=INK)
    speed.set(xlim=(0, max(rates) * 1.26), xlabel="Useful targets per second", yticks=positions, yticklabels=names)
    speed.invert_yaxis()
    speed.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    speed.xaxis.set_major_locator(MaxNLocator(4))
    for pos, low, high, shade in zip(positions, medians, tails, colors, strict=True):
        latency.hlines(pos, low, high, color=shade, lw=2)
        latency.plot(low, pos, "o", color=shade, ms=5)
        latency.plot(high, pos, "|", color=shade, ms=9)
    latency.set(xlim=(1.12, 1.53), xlabel="Synchronized update time (seconds)")
    latency.xaxis.set_major_locator(MaxNLocator(4))
    latency.set_title("● Median    | p95", fontsize=9, color=MUTED, loc="left")
    for ax in (speed, latency):
        ax.grid(axis="x")
        ax.tick_params(axis="both", length=0)
    heading(fig, "Training cost by recurrent depth", "Apple M3 Pro · 10 complete depth cycles · 4,096 targets per update",
            "Source: broad updates 2,971–3,170. Throughput includes data assembly.")
    finish(fig, output, "broad-depth-cost")


def active_history(source, output):
    rows = table(source)
    series = defaultdict(list)
    for row in rows:
        series[row["kind"]].append((
            float(row["active_hours_start"]), float(row["active_hours_end"]), row["value"], row["label"],
        ))
    if not series["throughput"] or not series["validation"]:
        raise ValueError("active history requires completed throughput intervals and validation measurements")
    fig, (speed, loss) = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True,
                                      gridspec_kw={"height_ratios": (1, 1.25)})
    fig.subplots_adjust(left=.13, right=.96, top=.76, bottom=.18, hspace=.26)
    speed_color, loss_color = DEPTH["Fast"], DEPTH["Standard"]
    total_hours = series["throughput"][-1][1]
    for start, end, value, _ in series["throughput"]:
        rate = float(value)
        speed.hlines(rate, start, end, color=speed_color, lw=3)
        if end - start > .07 * total_hours:
            speed.annotate(f"{rate:,.0f}", ((start + end) / 2, rate), xytext=(0, 6),
                           textcoords="offset points", ha="center", color=speed_color, fontsize=9)
    rates = [float(value) for _, _, value, _ in series["throughput"]]
    speed.set_ylim(min(rates) - 120, max(rates) + 120)
    speed.set_ylabel("Useful targets/s")
    speed.yaxis.set_major_locator(MaxNLocator(4))
    for start, end, value, _ in series["validation"]:
        midpoint = (start + end) / 2
        loss.errorbar(midpoint, float(value), xerr=(end - start) / 2, fmt="o",
                      color=loss_color, capsize=3, markersize=4)
    loss.set(xlabel="Cumulative broad-worker active hours", ylabel="Held-out bits/byte")
    for start, _, _, label in series["event"]:
        for ax in (speed, loss):
            ax.axvline(start, color="#7d8896", lw=.8, linestyle="--", zorder=1)
        if len(series["event"]) <= 3:
            speed.text(start, 1.07, label, transform=speed.get_xaxis_transform(), fontsize=8,
                       color=MUTED, ha="left", va="bottom")
    for ax in (speed, loss):
        ax.grid(axis="y")
        ax.tick_params(length=0)
    heading(fig, "Throughput and loss over active training", "Completed broad-worker segments · Standard-depth language holdout",
            "Intervals show worker throughput averages and bounds on validation timing. Paused time is excluded.")
    finish(fig, output, "active-history")


def recovery_throughput(source, output):
    data = json.loads(source.read_text())
    fig, ax = plt.subplots(figsize=(8.4, 4.55))
    fig.subplots_adjust(left=.18, right=.96, top=.75, bottom=.18)
    positions = list(range(4))
    for window, offset, color, label in (("before_cycles", -.18, "#837d73", "Before shutdown"),
                                         ("after_cycles", .18, DEPTH["Fast"], "After restore")):
        rates = data[window]["by_depth"]
        bars = ax.barh([p + offset for p in positions],
                       [rates[k]["targets_per_sync_second"] for k in ("all", "1", "2", "3")],
                       height=.31, color=color, label=label)
        ax.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=9)
    ax.set(yticks=positions, yticklabels=["All depths", "Fast", "Standard", "Deep"],
           xlabel="Useful targets per synchronized second", xlim=(0, 3950))
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(loc="lower center", bbox_to_anchor=(.58, .99), ncols=2)
    heading(fig, "Broad training throughput across the restart",
            "Apple M3 Pro · 30 complete depth cycles per window · 4,096 targets per update",
            "Before: updates 85,651–86,250 on AC. After: updates 86,291–86,890 on battery.")
    finish(fig, output, "reboot-throughput")


def paired_checkpoints(source, panel, context):
    grouped = defaultdict(dict)
    for row in table(source):
        if (row["protocol"], row["panel"], row["domain"], row["context"]) != (
            "paired-language-v1", panel, "all", str(context),
        ):
            continue
        key = int(row["applied_targets"]), row["checkpoint_sha256"]
        depth = int(row["depth"])
        if depth in grouped[key]:
            raise ValueError("milestone file has duplicate observations for a depth")
        grouped[key][depth] = row
    if len(grouped) < 2:
        raise ValueError("paired figures require at least two scored checkpoints in one panel and context")
    for key, rows in grouped.items():
        if set(rows) != {1, 2, 3}:
            raise ValueError(f"incomplete depth comparison at {key[0]} targets")
        if len({(row["documents"], row["targets"], row["utf8_bytes"]) for row in rows.values()}) != 1:
            raise ValueError(f"inconsistent scored passages at {key[0]} targets")
    if len({rows[1]["targets"] for rows in grouped.values()}) != 1:
        raise ValueError("paired curve requires one fixed held-out target count")
    return sorted(grouped.items())


def paired_figures(points, output, panel, context):
    if len({key[0] for key, _ in points}) != len(points):
        raise ValueError("paired curve has multiple checkpoints at the same training exposure")
    x = [key[0] / 1e6 for key, _ in points]
    sample = points[0][1][1]["documents"]
    description = f"{sample} fixed documents · {context:,}-token context"
    if panel == "subset":
        description += " · exploratory"

    fig, ax = plt.subplots(figsize=(8.4, 4.55))
    fig.subplots_adjust(left=.11, right=.96, top=.78, bottom=.18)
    for depth, (label, shade) in enumerate(DEPTH.items(), 1):
        ax.plot(x, [float(rows[depth]["bits_per_original_byte"]) for _, rows in points],
                marker="o", color=shade, lw=1.7, label=label)
    ax.set(xlabel="Applied training targets (millions)", ylabel="Bits per original UTF-8 byte")
    ax.grid(axis="y")
    ax.legend(ncols=3, loc="best")
    heading(fig, "Held-out prediction by recurrent depth", description,
            "Fast, Standard, and Deep use identical weights and passages at each checkpoint.")
    finish(fig, output, f"paired-depth-{panel}-{context}")

    fig, ax = plt.subplots(figsize=(8.4, 4.55))
    fig.subplots_adjust(left=.14, right=.96, top=.78, bottom=.18)
    comparisons = ((2, "fast", "Standard − Fast", DEPTH["Standard"]),
                   (3, "standard", "Deep − Standard", DEPTH["Deep"]),
                   (3, "fast", "Deep − Fast", DEPTH["Fast"]))
    for depth, baseline, label, shade in comparisons:
        def values(field):
            result = [float(rows[depth][f"vs_{baseline}_{field}"]) for _, rows in points]
            if not all(math.isfinite(value) for value in result):
                raise ValueError(f"non-finite result for {label}")
            return result

        effect, lower, upper = (values(field) for field in ("bits_per_byte", "interval_low", "interval_high"))
        if any(lo > hi for lo, hi in zip(lower, upper, strict=True)):
            raise ValueError(f"reversed confidence bounds for {label}")
        ax.plot(x, effect, marker="o", lw=1.7, color=shade, label=label)
        ax.fill_between(x, lower, upper, color=shade, alpha=.10)
    ax.axhline(0, lw=1, linestyle="--", color=MUTED)
    ax.set(xlabel="Applied training targets (millions)", ylabel="Paired difference (bits/byte)")
    ax.grid(axis="y")
    ax.legend(ncols=3, loc="best", fontsize=8.5)
    heading(fig, "Prediction changes with extra passes", description,
            "Negative favors extra passes. Bands show 95% paired document-bootstrap intervals.")
    finish(fig, output, f"paired-effects-{panel}-{context}")


def training_dynamics(source, output):
    import statistics

    windows = [r for r in table(source / "dynamics.csv") if r["depth"] == "0"]
    validation_rows = table(source / "recency.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 5.1))
    fig.subplots_adjust(left=.1, right=.965, top=.74, bottom=.22, wspace=.30)
    y = list(range(len(windows)))
    for i, row in enumerate(windows):
        low, p5, median = (float(row["clip_scale_" + k]) for k in ("p0", "p5", "p50"))
        left.plot([low, p5], [i, i], color=MUTED, lw=1)
        left.plot([p5, median], [i, i], color=DEPTH["Fast"], lw=5, solid_capstyle="round")
        left.scatter(low, i, s=20, color=MUTED)
        left.text(.02, i, f'{int(row["clipped"]) / int(row["count"]):.0%}', va="center", fontsize=9)
    left.set_yticks(y, [f'{int(r["end"]):,}' for r in windows])
    left.set(xlim=(0, 1.06), ylim=(len(y) - .55, -.55), xlabel="Gradient multiplier", ylabel="Window end update")
    left.set_title("Clipped share and scale", fontsize=11)
    left.grid(axis="x")
    x = [100 * float(r["python_ewma"]) for r in validation_rows]
    loss = [float(r["code"]) for r in validation_rows]
    r = statistics.correlation(x, loss)
    right.scatter(x, loss, s=29, color=DEPTH["Deep"], alpha=.85, edgecolor="white", linewidth=.5)
    right.set_title(f"Python validation   ·   r = {r:.2f}", fontsize=11)
    right.set(xlabel="Recent Python targets (%)", ylabel="Python bits per byte")
    right.grid(axis="y")
    heading(fig, "Gradient clipping and recent training mix",
            f"Left, 600 updates per window. Right, {len(x)} periodic scores on the same 24 Python documents.",
            "Dots at left mark minima. Thick bars span p5 to median. Recent shares weight 100 updates by 0.95 to the power of lag.")
    finish(fig, output, "training-dynamics")


def checkpoint_effects(source, output):
    data = json.loads(source.read_text())
    checkpoints = sorted(map(int, data["checkpoints"]))
    labels = ["Pooled", "Equal domain", "Educational", "Wikipedia", "Python", "Python · 64 repos"]
    fig, axes = plt.subplots(1, len(checkpoints) - 1, figsize=(9, 4.6), sharey=True, sharex=True, squeeze=False)
    fig.subplots_adjust(left=.24, right=.97, top=.70, bottom=.22, wspace=.12)
    for ax, a, b in zip(axes[0], checkpoints[:-1], checkpoints[1:], strict=True):
        results = data["comparisons"][f"{b}_minus_{a}"]["2"]
        repo = results["confirmation"]
        values = [(v["bits_per_byte_delta"], *v["paired_bootstrap_95"])
                  for v in (results["full"][k] for k in
                            ("pooled", "equal_domain", "educational", "encyclopedic", "code"))]
        values.append((repo["pooled"], *repo["pooled_95"]))
        ax.axvline(0, color=MUTED, lw=.85)
        ax.axhline(3.5, color=GRID, lw=.8)
        for y, (point, lo, hi) in enumerate(reversed(values)):
            color = DEPTH["Fast"] if hi < 0 else DEPTH["Standard"] if lo > 0 else MUTED
            ax.hlines(y, lo, hi, color=color, lw=2)
            ax.plot(point, y, "o", color=color, ms=6)
        ax.set(yticks=range(len(labels)), yticklabels=labels[::-1], ylim=(-.6, 5.6))
        ax.set_title(f"Update {a:,} to {b:,}", fontsize=10.5, pad=11)
        ax.grid(axis="x")
    fig.text(.605, .098, "Change in bits per original byte", ha="center", fontsize=10)
    heading(fig, "Checkpoint gains differ by source", "Standard depth  ·  72 documents and a separate Python panel",
            "Lower is better. Lines show paired 95% bootstrap intervals. Checkpoints share a training history.")
    finish(fig, output, "checkpoint-effects")


def ii_figures(source, output):
    """Use the first complete language observation as the training cutoff."""
    info = json.loads((source / "ii-opening.json").read_text())
    reviews = info.get("reviews", [])
    panel = next((r for r in reviews if r["unchanged_verified"] and
                  any("language" in x for x in r["measurements"])), None)
    if not panel:
        return
    step = panel["update"]
    rows = [r for r in table(source / "ii-opening.csv") if int(r["update"]) <= step]
    text = [r for r in rows if r["stream"] == "text"]
    events = [r for r in rows if r["stream"] == "events"]
    if len(rows) != step or sum(int(r["useful_targets"]) for r in rows) != panel["targets"]:
        raise ValueError("II training series does not cover the reviewed checkpoint")
    labels = list(DEPTH)
    colors = list(DEPTH.values())
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7))
    fig.subplots_adjust(left=.09, right=.965, top=.765, bottom=.15, hspace=.56, wspace=.25)
    x, losses, multipliers = [], [], []
    targets = 0
    for row in text:
        targets += int(row["useful_targets"])
        x.append(targets / 1e6)
        losses.append(float(row["loss"]))
        multipliers.append(float(row["clip_scale"]))
    ax, cost, clip, speed = axes.flat
    ax.scatter(x, losses, s=6, color=colors[0], alpha=.25)
    ax.plot(x[15:], [sum(losses[i-15:i+1]) / 16 for i in range(15, len(x))], lw=2, color=INK)
    ax.set(title="Text loss  ·  nats per target", xlabel="Natural targets (millions)")
    clip.scatter(x, multipliers, s=6, color=colors[0], alpha=.4, label="Text")
    cumulative = 0
    offsets = []
    for row in rows:
        if row["stream"] == "text":
            cumulative += int(row["useful_targets"])
        elif row["stream"] == "events":
            offsets.append(cumulative / 1e6)
    clip.scatter(offsets, [float(r["clip_scale"]) for r in events], color=colors[1], s=20, label="New events")
    clip.set(title="Gradient multiplier after clipping", xlabel="Natural targets (millions)", ylim=(-.03, 1.06))
    clip.legend(ncol=2, loc="upper left", fontsize=8, bbox_to_anchor=(.0, 1.0))
    groups = [[r for r in text if int(r["depth"]) == depth][1:] for depth in (1, 2, 3)]
    left = [0., 0., 0.]
    for field, label, color in zip(("forward_backward_seconds", "gradient_norm_seconds", "optimizer_seconds"),
                                   ("Forward + backward", "Norm", "Optimizer"), (colors[0], "#cca052", colors[2]),
                                   strict=True):
        widths = [sum(float(r[field]) for r in g) / len(g) for g in groups]
        cost.barh(labels, widths, left=left, color=color, height=.54, label=label)
        left = [a+b for a, b in zip(left, widths, strict=True)]
    cost.invert_yaxis()
    cost.set(title="Mean seconds per text update", xlabel="Synchronized seconds")
    cost.legend(loc="upper center", bbox_to_anchor=(.5, 1.02), ncol=3, fontsize=8)
    cost.margins(y=.25)
    rates = [sum(int(r["useful_targets"]) for r in g) / sum(float(r["update_seconds"]) for r in g)
             for g in groups]
    bars = speed.barh(labels, rates, color=colors, height=.54)
    speed.bar_label(bars, labels=[f"{r:,.0f}" for r in rates], padding=5, fontsize=10)
    speed.set(title="Text targets per synchronized second", xlim=(0, 1.2*max(rates)), xlabel="Targets / s")
    speed.invert_yaxis()
    for a in (ax, clip):
        a.grid(axis="y")
        a.set_xlim(0, x[-1])
    for a in (cost, speed):
        a.grid(axis="x")
    heading(fig, "Cahokia II   /   Opening training dynamics",
            f"Update {step:,}   ·   {targets:,} natural targets   ·   Line shows a trailing mean of 16 text updates",
            "Right panels omit the first text update at each depth. Opening repetitions are excluded. Held-out results are separate.")
    finish(fig, output, "ii-training")

    records = panel["measurements"]
    scored = sorted((x for x in records if "language" in x), key=lambda x: x["depth"])
    trials = sorted((x for x in records if "events" in x), key=lambda x: x["depth"])
    if any([x["depth"] for x in group] != [1, 2, 3] for group in (scored, trials)):
        raise ValueError("all three depths are required for the review figure")
    fig, (impact, timing) = plt.subplots(1, 2, figsize=(10.8, 5.3))
    fig.subplots_adjust(left=.14, right=.96, top=.735, bottom=.28, wspace=.43)
    domains = ["all", "educational", "encyclopedic", "code"]
    names = ["Pooled", "Educational", "Wikipedia", "Python"]
    for i, key in enumerate(domains):
        values = [x["language"] if key == "all" else x["language"]["by_domain"][key] for x in scored]
        bpb = [v["bits_per_original_byte"] for v in values]
        for j, delta in enumerate((bpb[1]-bpb[0], bpb[2]-bpb[1])):
            impact.barh(i + (j-.5)*.35, 1e3*delta, height=.29, color=colors[j+1],
                        label=("Second pass", "Third pass")[j] if i == 0 else None)
    impact.set_yticks(range(4), labels=names)
    impact.invert_yaxis()
    impact.axvline(0, color=INK, lw=.9)
    impact.set(title="Change in language loss", xlabel="Thousandths of a bit per byte  ·  lower is better")
    impact.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, -.24), fontsize=8)
    totals = [x["events"]["all"] for x in trials]
    first = [1000*r["time_to_first"]/r["cases"] for r in totals]
    total = [1000*r["seconds"]/r["cases"] for r in totals]
    timing.barh(labels, first, height=.51, color=colors[0], label="To first token")
    timing.barh(labels, [a-b for a, b in zip(total, first, strict=True)], height=.51, left=first,
                color="#9bbdc9", label="Remaining generation")
    timing.set(title="Greedy event generation", xlabel="Mean milliseconds per request")
    timing.invert_yaxis()
    timing.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, -.24), fontsize=8)
    for a in (impact, timing):
        a.grid(axis="x")
    heading(fig, "Cahokia II   /   The first depth review",
            f"Update {step:,}   ·   {scored[0]['language']['documents']} fixed documents   ·   "
            f"{totals[0]['cases']} development requests per depth   ·   Single checkpoint",
            "Differences are descriptive. Timing includes prompt preparation and any generated call. Equal answer counts can hide different errors.")
    finish(fig, output, "ii-depth")

    fig, (memory, timing) = plt.subplots(1, 2, figsize=(10.8, 4.9))
    fig.subplots_adjust(left=.09, right=.96, top=.738, bottom=.20, wspace=.24)
    for review in reviews:
        lengths = [r for r in review["measurements"] if "length" in r]
        if not lengths or review["update"] != step:
            continue
        ok = review["unchanged_verified"]
        label = f"Session {review['ledger_row']}" + ("  ·  stopped" if not ok else "  ·  completed")
        widths = [r["length"]/1024 for r in lengths]
        memory.plot(widths, [r["peak_bytes"]/2**30 for r in lengths], marker="o", lw=2,
                    color=colors[0] if ok else colors[1], label=label)
        if ok:
            timing.plot(widths, [r["forward_backward_seconds"] for r in lengths], marker="o", lw=2, color=colors[0])
    memory.axhline(11, ls="--", color=MUTED, lw=1)
    memory.text(15.8, 11.3, "11 GiB limit", ha="right", color=MUTED, fontsize=9)
    memory.set_title("Peak MLX allocation  ·  GiB")
    memory.legend(loc="center right", fontsize=8, bbox_to_anchor=(1., .63))
    timing.set_title("Completed session  ·  seconds")
    for a in (memory, timing):
        a.set_xticks([1, 2, 4, 8, 12, 16])
        a.set_xlabel("Sequence length (× 1,024 tokens)")
        a.grid(axis="y")
        a.set_ylim(bottom=0)
    heading(fig, "Cahokia II   /   Long-document memory and time",
            f"Update {step:,}   ·   Standard depth   ·   One shared document prefix   ·   Forward, backward and gradient norm",
            "One observation per shape, including compilation. No optimizer step. The completed path carries the delta state between 1,024-token tiles.")
    finish(fig, output, "ii-context")


def ii_monitor(source, output, data):
    opening = json.loads((source / "ii-opening.json").read_text())
    weights = {}
    for path in sorted(source.glob("ii-weights-*.json")):
        receipt = json.loads(path.read_text())
        for row in (receipt["reference"], *receipt["rolling"]):
            if row["update"] in weights and weights[row["update"]] != row:
                raise ValueError("conflicting state summaries")
            weights[row["update"]] = row
    pin = next(r for r in opening["reviews"] if r["unchanged_verified"] and
               any("language" in x for x in r["measurements"]))
    standard = [r for r in pin["measurements"] if r["depth"] == 2]
    first = dict(language=next(r["language"] for r in standard if "language" in r),
                 development=next(r["events"]["all"] for r in standard if "events" in r),
                 text_targets=weights[pin["update"]]["next_source_cursor"], update=pin["update"])
    points = [first, *data["evaluations"]]
    fig, ((loss, calls), (training, gates)) = plt.subplots(2, 2, figsize=(11.5, 8.4))
    fig.subplots_adjust(left=.105, right=.96, top=.80, bottom=.13, wspace=.29, hspace=.54)
    heading(fig, "Cahokia II   /   Language, calls and recurrent messages",
            "One trajectory   ·   Standard on 72 documents and 32 development prompts   ·   Training through update "
            f"{data['through']:,}", "C   Up to 100 text or 5 same-source event steps per bin.     "
            "D   Dots mark means and lines span the 5th to 95th percentiles across 768 channels.")
    x = [p["text_targets"]/1e6 for p in points]
    for domain, label in zip(SOURCES, ("Pooled", "Education", "Wikipedia", "Python"), strict=True):
        support = [p["language"] if domain == "all" else p["language"]["by_domain"][domain] for p in points]
        loss.plot(x, [s["bits_per_original_byte"] for s in support], "o-", label=label,
                  color=SOURCES[domain], ms=4, lw=2 if domain == "all" else 1.3)
    loss.set(title="A    Held-out language", xlabel="Natural targets (millions)", ylabel="Bits per original byte")
    loss.legend(ncol=2, fontsize=8, loc="upper right")
    dev = [p["development"] for p in points]
    if any((r["required"], r["cases"]) != (16, 32) for r in dev):
        raise ValueError("incompatible development panel")
    for label, field, color, marker in (
        ("Required calls / 16", lambda r: r["calls"]-r["false_calls"], DEPTH["Fast"], "o"),
        ("False calls / 16", lambda r: r["false_calls"], DEPTH["Standard"], "s"),
        ("Correct values / 16", lambda r: r["correct_value"], DEPTH["Deep"], "^"),
        ("Exact answers / 32", lambda r: r["exact"], INK, ".")):
        calls.plot(x, [field(r) for r in dev], marker=marker, ms=4, lw=1.2, color=color, label=label)
    calls.set(title="B    Autonomous behavior", xlabel="Natural targets (millions)", ylabel="Count",
              ylim=(-.6, 21.5), yticks=range(0, 17, 4))
    calls.legend(ncol=2, fontsize=8, loc="upper left")
    switch = next((s["from_update"] for s in data["segments"] if s.get("curriculum")), data["through"])
    for k, color, label in (("text", INK, "Text NLL"), ("canonical", DEPTH["Fast"], "Canonical return"),
                            ("writer", DEPTH["Standard"], "Writer return")):
        rows = data["dynamics"]["streams"][k]["windows"]
        for new in (False, True):
            part = [r for r in rows if (r["last"] > switch) == new]
            training.plot([r["last"] for r in part], [r["loss"] for r in part], lw=1, color=color,
                          marker="o" if len(part) == 1 else None, label=None if new else label)
    if switch < data["through"]:
        training.axvline(switch, color=MUTED, lw=.7, ls="--")
        training.legend(fontsize=8, loc="upper center")
    else:
        training.legend(fontsize=8, loc="upper right")
    training.set(title="C    Separate training objectives", ylabel="Mean step loss", xlabel="Update")
    saved = sorted(k for k in weights if k <= data["through"] and k != 533)
    gates.vlines(saved, [weights[k]["gate_percentiles"][0] for k in saved],
                 [weights[k]["gate_percentiles"][2] for k in saved], color=DEPTH["Fast"], alpha=.6)
    gates.plot(saved, [weights[k]["mean_absolute_gate"] for k in saved], "o", ms=4, color=DEPTH["Fast"])
    gates.set(title="D    Learned message gate", ylabel="|tanh(parameter)|", xlabel="Saved update", ylim=(0, 1.02))
    for ax in (calls, loss, training, gates):
        ax.grid(axis="y")
        ax.title.set_fontweight("bold")
    finish(fig, output, "ii-monitor")


def compare_language(source, output, data):
    """Compare periodic Standard observations before and after the earlier publication."""
    # Freeze the right edge at II's 43rd periodic observation (update 59,068).
    low, split, high = 100_000_000, 150_000_000, 229_781_504
    if data["dynamics"]["streams"]["text"]["total"]["targets"] < split:
        return
    high = min(high, data["dynamics"]["streams"]["text"]["total"]["targets"])
    first, second = defaultdict(dict), {}
    for r in table(source / "standard-validation.csv"):
        x = int(r["applied_targets"])
        if r["evaluation_kind"] != "periodic" or not low <= x <= high:
            continue
        if (r["depth"], r["context"]) != ("Standard", "1024") or r["domain"] in first[x]:
            raise ValueError("incompatible or duplicate Cahokia I observation")
        first[x][r["domain"]] = float(r["bits_per_byte"])
    for r in data["evaluations"]:
        x = r["text_targets"]
        if r["kind"] == "periodic" and low <= x <= high:
            if x in second:
                raise ValueError("duplicate Cahokia II observation")
            second[x] = dict(all=r["bits_per_original_byte"], **r["domains"])
    fig, (curve, gaps) = plt.subplots(1, 2, figsize=(11.5, 5.3), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=.105, right=.96, top=.735, bottom=.22, wspace=.32)
    heading(fig, "Cahokia I and II   /   Language at similar text exposure",
            f"Standard depth   ·   Same 72 documents   ·   1,024-token context   ·   Periodic scores from 100M to {high/1e6:.1f}M natural targets",
            "One run per model. Observations share documents and training history within each run. Cahokia II also trains on events. Compute differs.")
    for rows, name, color in ((first, "Cahokia I", DEPTH["Fast"]), (second, "Cahokia II", DEPTH["Standard"])):
        xs = sorted(rows)
        curve.plot([x/1e6 for x in xs], [rows[x]["all"] for x in xs], "o-", ms=5, color=color,
                   label=f"{name}  ·  {len(rows)} scores")
    curve.set(title="Pooled loss   ·   Lower is better", xlabel="Natural targets (millions)", ylabel="Bits per original byte")
    curve.grid(axis="y")
    curve.axvline(split/1e6, color=MUTED, lw=1, ls=":")
    curve.legend(fontsize=8, loc="upper right")
    for later, color in ((False, MUTED), (True, DEPTH["Standard"])):
        a, b = ([r for x, r in rows.items() if (x > split) == later] for rows in (first, second))
        if not a or not b:
            continue
        label = f"150–{high/1e6:.1f}M" if later else "100–150M"
        for i, domain in enumerate(SOURCES):
            delta = statistics.mean(r[domain] for r in b) - statistics.mean(r[domain] for r in a)
            y = i + (.17 if later else -.17)
            gaps.barh(y, delta, height=.29, color=color, label=label if i == 0 else None)
            gaps.text(delta + (.001 if delta >= 0 else -.001), y, f"{delta:+.4f}",
                      ha="left" if delta >= 0 else "right", va="center", fontsize=8)
    gaps.set(title="Mean BPB difference   ·   II minus I", xlabel="Difference in bits per byte",
             yticks=range(4), yticklabels=["Pooled", "Education", "Wikipedia", "Python"], xlim=(-.018, .036))
    gaps.invert_yaxis()
    gaps.axvline(0, color=MUTED, lw=1)
    gaps.grid(axis="x")
    gaps.legend(fontsize=8, loc="lower right", borderaxespad=.1)
    finish(fig, output, "ii-comparison")


def program_support(data, output):
    """Separate canonical supervision from autonomous outcomes on repeated prompts."""
    audit = data["program_support"]
    cutoff = next((s["from_update"] for s in data["segments"] if s.get("curriculum")), data["through"])
    points = [r for r in data["evaluations"] if r["kind"] == "periodic" and r["update"] <= cutoff]
    families = ("arithmetic", "registers", "expired", "chain")
    fig, (seen, outcomes) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [3, 4]})
    fig.subplots_adjust(left=.14, right=.97, top=.64, bottom=.16, wspace=.09)
    heading(fig, "Cahokia II   /   Which programs has the writer seen?",
            f"{audit['distinct_indices']:,} training examples by index   ·   {audit['distinct_programs']} distinct reference programs"
            f"   ·   Standard depth   ·   {len(points)} periodic evaluations",
            "Left   Positive labels use the same slot and field.     Right   Each row repeats four prompts. A correct value and an exact answer can occur separately.")
    for ax, title, fields, ticks, shade in (
            (seen, "Reference program coverage", ("all_fields", "op_sequence", "any_family"),
             ("All labels", "Op order", "Full program"), DEPTH["Fast"]),
            (outcomes, "Autonomous outcomes", ("calls", "execution_ok", "correct_value", "exact"),
             ("Call", "Executed", "Right value", "Exact answer"), DEPTH["Standard"])):
        for i, name in enumerate(families):
            rows = [audit["original"][name]] if ax is seen else [p["families"][name] for p in points]
            n = sum(r["cases"] for r in rows)
            for j, field in enumerate(fields):
                count = sum(r[field] for r in rows)
                rate = count / n
                ax.barh(i, .98, left=j-.49, height=.95, color=shade, alpha=.06+.94*rate)
                ax.text(j, i, f"{count}/{n}", ha="center", va="center", weight="bold",
                        color="white" if rate >= .62 else INK)
        ax.set(xticks=range(len(fields)), xticklabels=ticks, ylim=(3.5, -.5), xlim=(-.5, len(fields)-.5))
        ax.set_title(title, pad=32, fontweight="bold")
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.set_yticks([])
    seen.set_yticks(range(4), ("Arithmetic", "Registers", "Expiry", "Chain"))
    finish(fig, output, "ii-programs")


def ii_procedures(source, output):
    audit = json.loads((source / "ii-procedures.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.2))
    fig.subplots_adjust(left=.095, right=.965, top=.74, bottom=.22, wspace=.26)
    heading(fig, "Cahokia II   /   How far can shortcuts get?",
            "Deterministic generator audit   ·   No model inference   ·   The candidate curriculum is inactive",
            "A   Fit on the first 4,096 events per split and score the next 4,096.     "
            "B   Original clock questions versus 48 matched classification scenarios.")
    for i, (name, label, color) in enumerate((("train", "Original train", DEPTH["Fast"]),
                                             ("development", "Original dev", DEPTH["Standard"]),
                                             ("candidate", "Candidate train", DEPTH["Deep"]))):
        group = audit[name]
        hits = [group[k+"_call_hits"] for k in ("majority", "family", "length", "literals")]
        left.bar([j+(i-1)*.23 for j in range(4)], [100*v/group["call_shortcut_test_n"] for v in hits],
                 width=.21, color=color, label=label)
    left.set_xticks(range(4), ["Majority", "Family", "Token\ncount", "Literal\ncount"])
    left.legend(ncol=3, fontsize=7.8, loc="upper center", bbox_to_anchor=(.5, -.16))
    left.set(title="A    Predicting the call requirement", ylabel="Correct decisions (%)")
    original = audit["development"]
    paired = audit["baselines"]["clock"]["threshold"]
    rates = [original["clock_availability_hits"]/4,
             original["clock_threshold_hits"]/original["families"]["clock"]["examples"],
             paired["core"][0], paired["matched"][0]]
    bars = right.bar(range(4), [100*y for y in rates], color=[MUTED, MUTED, DEPTH["Fast"], DEPTH["Fast"]], width=.64)
    right.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=2)
    right.set_xticks(range(4), ["Available?\n4 cases", "Threshold\n1,024 cases",
                               "Threshold\nTimed rows", "Threshold\nBoth correct"])
    right.set(title="B    Ignoring the elapsed value", ylabel="Accuracy (%)")
    right.axvline(1.5, color=GRID)
    for x, name in ((.25, "Original"), (.75, "Matched")):
        right.text(x, -.22, name, transform=right.transAxes, ha="center", color=MUTED, fontsize=8)
    for ax in (left, right):
        ax.set_ylim(0, 114)
        ax.grid(axis="y")
        ax.title.set_fontweight("bold")
    finish(fig, output, "ii-shortcuts")


def ii_paired_review(data, output):
    """Require paired receipts, the same evaluator and an unchanged state for each plotted pin."""
    pins = defaultdict(dict)
    for review in data.get("reviews", []):
        if review["unchanged_verified"]:
            key = (review["evaluation_source"], review["state"], review["update"])
            for row in review["measurements"]:
                if row.get("depth") == 2 and "transfer" in row:
                    pins[key]["transfer"] = row["transfer"]
                if "paired_depth" in row:
                    pins[key]["paired_depth"] = row["paired_depth"]
    for (revision, _, step), later in pins.items():
        if len(later) != 2:
            continue
        earlier = [(update, pin) for (rev, _, update), pin in pins.items()
                   if len(pin) == 2 and rev == revision and update < step]
        if not earlier:
            continue
        start, opening = max(earlier, key=lambda entry: entry[0])
        fig, (language, programs) = plt.subplots(1, 2, figsize=(12.3, 5.15), gridspec_kw={"width_ratios": [3, 5]})
        fig.subplots_adjust(left=.13, right=.97, top=.68, bottom=.20, wspace=.34)
        heading(fig, "Cahokia II   /   Extra passes and operation edits",
                f"Updates {start:,} and {step:,}   ·   Frozen development panels   ·   Same evaluator on both checkpoints",
                "Left   Positive values favor the extra pass. Lines show paired 95% bootstrap intervals.     "
                "Right   Standard, 28 scenarios per row. Both requires two correct values.")
        language.set_title("Language gain on 72 documents", pad=12, weight="bold", fontsize=11)
        language.axvline(0, lw=1, color=INK)
        for i, (step_id, results) in enumerate(((start, opening), (step, later))):
            color = (DEPTH["Fast"], DEPTH["Standard"])[i]
            for j, pair in enumerate(("2-1", "3-2")):
                value = results["paired_depth"][pair]["corpus"]
                lo, hi = value["paired_bootstrap_95"]
                y = j + .24*i
                language.hlines(y, -1000*hi, -1000*lo, color=color, lw=2)
                language.plot(-1000*value["bits_per_byte_delta"], y, "o", color=color,
                              label=f"{step_id:,}" if j == 0 else None)
            for j, key in enumerate(("registers", "expired", "chain")):
                group = results["transfer"][key]
                for col, metric in enumerate(("base_value", "edit_value", "paired_value", "base_exact", "edit_exact")):
                    rate = group[metric][0]
                    programs.barh(4*i+j, .98, left=col-.49, height=.95, color=color, alpha=.07+.92*rate)
                    programs.text(col, 4*i+j, str(round(rate*group["scenarios"])), weight="bold",
                                  color="white" if rate >= .62 else INK, ha="center", va="center")
        language.set(yticks=[.12, 1.12], yticklabels=["Second pass", "Third pass"], ylim=(1.94, -.45),
                     xlabel="Reduction in BPB × 1,000")
        language.legend(loc="lower right", ncol=2, fontsize=9)
        language.grid(axis="x")
        programs.set_title("Correct program values and exact answers", pad=30, fontsize=11, weight="bold")
        programs.set(yticks=[0, 1, 2, 4, 5, 6], yticklabels=["Registers", "Expiry", "Chain"]*2,
                     xticks=range(5), xticklabels=["Base", "Edit", "Both", "Exact base", "Exact edit"],
                     ylim=(6.5, -.5), xlim=(-.5, 4.5))
        programs.xaxis.tick_top()
        programs.tick_params(length=0, pad=6, labelsize=9)
        for y, step_id, color in ((1, start, DEPTH["Fast"]), (5, step, DEPTH["Standard"])):
            programs.text(-1.52, y, f"{step_id:,}", color=color, weight="bold", rotation=90, va="center")
        finish(fig, output, f"ii-paired-{step}")


def ii_checkpoint_diagnostics(data, output):
    """Render only complete three-depth sets with verified, unchanged checkpoint identity."""
    for review in data.get("reviews", []):
        if not review["unchanged_verified"]:
            continue
        observations = review["measurements"]
        def depths(key):
            return {r[key]["depth"]: r[key] for r in observations if key in r}
        decisions, recurrent = depths("decisions"), depths("recurrence")
        temporal = {r["depth"]: r["temporal"] for r in observations if "temporal" in r}
        if any(set(v) != {1, 2, 3} for v in (decisions, recurrent, temporal)):
            continue
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        fig.subplots_adjust(left=.09, right=.97, top=.79, bottom=.13, wspace=.34, hspace=.52)
        heading(fig, f"Cahokia II   /   Checkpoint {review['update']:,}",
                "Matched development prompts   ·   Greedy call selection, instruction fields and conditional decoding",
                "Operand accuracy uses active canonical fields after a supplied marker. "
                "Positive loss differences favor the correct return. Gate summaries average per-prompt medians.")
        marker, rank, operands, sensitivity, timing, memory = axes.flat
        for ax, title in zip(axes.flat, ("Marker probability", "Median marker rank", "Supplied marker operands",
                                        "Extra nats per answer", "Time pairs correct", "Delta gates, first pass"),
                             strict=True):
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xticks([1, 2, 3], list(DEPTH))
            ax.grid(axis="y")
        for i, key in enumerate(("required", "unnecessary")):
            color = (DEPTH["Fast"], DEPTH["Standard"])[i]
            def draw(ax, label, getter):
                ax.plot([1, 2, 3], [getter(d) for d in (1, 2, 3)], "o-", color=color, label=label,
                        markerfacecolor=color if i else "white", ms=4 if i else 8)
            draw(marker, key, lambda d: decisions[d][key]["marker_p"])
            draw(rank, key, lambda d: decisions[d][key]["median_rank"])
            def accuracy(d):
                tape = decisions[d]["supplied_marker"]
                return tape["matches"][i+1]/tape["fields"][i+1]
            draw(operands, ("Left", "Right")[i], accuracy)
            condition = ("unavailable", "flipped_0")[i]
            draw(sensitivity, ("Unavailable", "Bit 0 flipped")[i],
                 lambda d: decisions[d]["required_results"][condition]["mean_delta_nats"])
            family = ("clock", "records")[i]
            draw(timing, family, lambda d: temporal[d][family]["matched"][0])
            gate = ("retention", "write")[i]
            draw(memory, gate, lambda d: recurrent[d]["mean_profile"][f"pass_1_{gate}_p50"])
        for ax in (marker, operands, memory, timing):
            ax.set_ylim(-.06, 1.06)
        rank.set_yscale("log")
        rank.set_ylim(max(v[key]["median_rank"] for v in decisions.values()
                          for key in ("required", "unnecessary"))*1.5 + 1, .85)
        rank.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        rank.yaxis.set_minor_formatter(plt.NullFormatter())
        rank.set_yticks([1, 2] if rank.get_ylim()[0] < 5 else [1, 10, 100, 1000, 10000])
        for ax in axes.flat:
            ax.legend(fontsize=8)
        finish(fig, output, f"ii-review-{review['ledger_row']}")


def ii_exposure(source, output):
    observed = json.loads((source / "ii-exposure-65551.json").read_text())["actual"]
    prospect = json.loads((source / "ii-prospective.json").read_text())["prospective"]
    day = next(s for s in observed if s["checkpoint"]["update"] == 64622)["all"]
    mixed = observed[-1]["mixed"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.9))
    fig.subplots_adjust(left=.135, right=.96, wspace=.38, top=.72, bottom=.21)
    heading(fig, "How much program variety reaches the writer?",
            "Cahokia II   /   Reference programs weighted by training frequency. The generator audit looks ahead.",
            "Effective count = exp(Shannon entropy). The right panel excludes HALT. Late slots have few examples.")
    groups = [day, mixed, prospect["groups"]["retained"], prospect["groups"]["focused"], prospect["groups"]["paired"]]
    labels = ["Day one", "47 mixed steps", "Retained", "Focused", "Paired"]
    left.set_title("A    Concentration by source", loc="left", fontsize=11, pad=15)
    for i, group in enumerate(groups):
        y = 4-i
        a, b = group["effective_shannon"], group["programs"]
        left.plot([a, b], [y, y], color=GRID, lw=3)
        left.scatter(a, y, color=DEPTH["Fast"], zorder=3, label="Effective" if not i else None)
        left.scatter(b, y, color=DEPTH["Standard"], marker="D", s=23, zorder=3, label="Distinct" if not i else None)
    left.axhline(2.5, color=MUTED, lw=.7, ls="--")
    left.text(2900, 2.15, "Prospective", ha="right", color=MUTED, fontsize=8)
    left.set_xscale("log")
    left.set_xlim(8, 3400)
    left.set_ylim(-.5, 4.5)
    left.set_yticks(range(5), labels[::-1], fontsize=8)
    left.set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1k", "3k"])
    left.grid(axis="x")
    left.legend(loc="lower left", bbox_to_anchor=(0, -.31), ncol=2, fontsize=9)
    right.set_title("B    Share of instructions other than ADD", loc="left", fontsize=11, pad=15)
    for j, (group, name, color) in enumerate(((day, "Day one", DEPTH["Fast"]), (mixed, "47 mixed steps", DEPTH["Standard"]))):
        slots = [group["by_slot"][str(i)] for i in range(8)]
        counts = [sum(v.values())-v.get("halt", 0) for v in slots]
        pct = [100*(1-v.get("add", 0)/n) for v, n in zip(slots, counts, strict=True)]
        right.bar([i+.36*j-.18 for i in range(1, 9)], pct, width=.36, color=color, label=name)
    right.set_xticks(range(1, 9))
    right.set_yticks(range(0, 101, 25), [f"{k}%" for k in range(0, 101, 25)])
    right.set_xlabel("Instruction position")
    right.grid(axis="y")
    right.legend(fontsize=8, loc="upper right")
    finish(fig, output, "ii-exposure-65551")


def ii_reader(source, output):
    data = json.loads((source / "ii-mechanisms-69205.json").read_bytes())["geometry"]["snapshots"]
    fig, (features, pairs) = plt.subplots(1, 2, figsize=(11.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.105, right=.96, top=.69, bottom=.22, wspace=.34)
    heading(fig, "The return projection emphasizes sign",
            "Cahokia II   /   Checkpoint weights applied to the same day-one inputs. Distances are measured before residual addition.",
            "Left   The shaded bits equal the sign on all day-one canonical returns.     Right   179 observed ADD pairs per comparison.")
    features.set_title("A    Column norm by feature index", loc="left", weight="bold", fontsize=11, pad=16)
    features.axvspan(14.5, 31.5, color="#f6e9df")
    for start in (32, 40, 44):
        features.axvline(start-.5, ls=":", color=MUTED)
    keys = ("adjacent_positive", "adjacent_negative", "opposite")
    for i, (update, color) in enumerate(zip(("532", "64622", "69205"), DEPTH.values(), strict=True)):
        w = data[update]["reader"]
        features.plot(range(48), w["column_l2"], marker=".", ms=4, lw=1.4, color=color,
                      label=f"Update {int(update):,}")
        distances = [w["observed_add"][k]["median_l2"] for k in keys]
        pairs.scatter([j+.11*(i-1) for j in range(3)], distances, color=color, s=44)
    features.set_yscale("log")
    features.set_xticks([0, 7, 15, 23, 31, 36, 40, 44, 47])
    features.set_xlabel("Value bits 0–31    /    Opcode 32–39    /    Status 40–43    /    Length 44–47", fontsize=8)
    features.grid(axis="y")
    features.legend(ncol=3, bbox_to_anchor=(0, -.23), loc="upper left", fontsize=8, borderaxespad=0)
    pairs.set_title("B    Median BF16 projection distance", loc="left", weight="bold", fontsize=11, pad=16)
    pairs.set_yscale("log")
    pairs.set_ylim(.55, 3200)
    pairs.set_xlim(-.4, 2.45)
    pairs.set_xticks(range(3), ["Adjacent\nnonnegative", "Adjacent\nnegative", "Opposite sign\nequal magnitude"])
    pairs.tick_params(axis="x", labelsize=9)
    pairs.grid(axis="y")
    finish(fig, output, "ii-reader-69205")


def ii_windows(source, output, data):
    """Use separate series for each recipe. Leave the intervention interval unconnected."""
    early = json.loads((source / "ii-primary-71502.json").read_text())
    pin, = [r for r in early if r["update"] == 71502]
    language, = [r["language"] for r in pin["measurements"] if r.get("depth") == 2 and "language" in r]
    events, = [r["events"]["all"] for r in pin["measurements"] if r.get("depth") == 2 and "events" in r]
    old, *new = data["segments"]
    steady = dict(update=71502, development=events, bits_per_original_byte=language["bits_per_original_byte"],
                  domains={"code": language["by_domain"]["code"]["bits_per_original_byte"]})
    observations = [r for segment in new for r in segment["evaluations"]]
    fig, (loss, calls) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.subplots_adjust(left=.11, right=.95, top=.78, bottom=.15, hspace=.4)
    heading(fig, "Cahokia II.1   /   Language and tool selection",
            f"Standard depth    ·    72 documents and 32 repeated prompts    ·    Through update {data['through']:,}",
            "The dashed line marks the operator pause after update 71,502. Points use optimizer update, not elapsed time.")
    for ax in (loss, calls):
        ax.grid(axis="y")
        ax.axvline(71502, ls="--", c=MUTED, lw=1)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for i, series in enumerate((old["evaluations"]+[steady], observations)):
        x = [r["update"] for r in series]
        for ax, key, color, label in (
                (loss, lambda r: r["bits_per_original_byte"], INK, "Pooled"),
                (loss, lambda r: r["domains"]["code"], DEPTH["Deep"], "Python"),
                (calls, lambda r: r["calls"]-r["false_calls"], DEPTH["Fast"], "Required calls"),
                (calls, lambda r: r["false_calls"], DEPTH["Standard"], "False calls")):
            y = [key(r if ax is loss else r["development"]) for r in series]
            ax.plot(x, y, marker="os"[i], markersize=5, lw=1.6, color=color, label=label if not i else None)
    for ax, label in ((loss, "A    Bits per original UTF-8 byte"), (calls, "B    Calls in each class of 16")):
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold", pad=12)
        ax.legend(ncol=2, bbox_to_anchor=(1, 1.19), loc="upper right", fontsize=9)
    calls.set_yticks(range(0, 17, 4))
    calls.set_ylim(-.8, 16.8)
    calls.set_xlabel("Optimizer update     ·     circles show mixed II, squares show II.1", labelpad=9)
    finish(fig, output, f"ii-windows-{data['through']}")


def ii_results(source, output):
    """Render counts, preserving the distinction between execution and final answers."""
    pair = json.loads((source / "ii-pair-71502-76804.json").read_text())
    data = json.loads((source / "ii-assessment-76804.json").read_text())
    colors = ("#6c8192", "#126b66")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.08, right=.97, top=.73, bottom=.29, wspace=.29)
    heading(fig, "What changed after two hours of II.1?",
            "Standard depth    ·    One training history    ·    The reader, examples and return supervision changed together",
            "Left, both computations must be right in a matched scenario. Right, the model decides whether to call, then generates its answer.")
    for j, (label, field) in enumerate((("II at 71,502", "before"), ("II.1 at 76,804", "after"))):
        families = pair["depths"]["2"]["families"]
        original = data["observations"][j]["groups"]["original"]
        for ax, values in (
                (axes[0], [families[k]["autonomous"]["both_value"][field]
                           for k in ("registers", "expired", "chain")]),
                (axes[1], [original[k] for k in ("true_calls", "correct", "joint", "false_calls")])):
            bars = ax.bar([i+(j-.5)*.38 for i in range(len(values))], values, width=.34, color=colors[j], label=label)
            ax.bar_label(bars, padding=4, fontsize=10)
    for ax, title, labels, limit in (
            (axes[0], "A    Both values correct, out of 28", ["Registers", "Expiry", "Reduction"], 28),
            (axes[1], "B    Original call outcomes, out of 16",
             ["Required\ncalls made", "Correct\nvalues", "Value and\nanswer", "False\ncalls"], 16)):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=14)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(0, limit+1, 4))
        ax.set_ylim(0, limit+1)
        ax.grid(axis="y")
    axes[0].legend(ncol=2, loc="upper left", bbox_to_anchor=(-.03, -.23))
    fig.text(.564, .135, "False calls use the separate 16 direct-answer cases.", fontsize=9, color=MUTED)
    finish(fig, output, "ii-results-76804")


def ii_recency(source, output):
    data = json.loads((source / "ii-assessment-76804.json").read_text())
    sample = [r for r in data["recency"] if r["update"] >= 35000]
    fig, (gap, reader) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.09, right=.96, top=.73, bottom=.26, wspace=.30)
    heading(fig, "Two constraints on the interpretation",
            "Recent Python exposure varies across checkpoints. Digit exposure varies by decimal place within II.1.",
            "Each point is a repeated evaluation. Gaps count natural updates only. The right panel counts occupied digits in verified II.1 returns.")
    for k, name, color in ((False, "Earlier II", "#6c8192"), (True, "II.1", "#a1432f")):
        group = [r for r in sample if (r["update"] > 71502) == k]
        gap.scatter([r["since_code"] for r in group], [r["domains"]["code"] for r in group],
                    marker="s" if k else "o", label=name, s=36, color=color, alpha=.9)
    gap.set_title("A    Python bits per byte since update 35,000", loc="left", weight="bold", fontsize=11, pad=12)
    gap.grid(axis="y")
    gap.set_xlabel("Consecutive updates without Python")
    gap.legend(loc="upper left", ncol=2, bbox_to_anchor=(-.04, -.2))
    positions = data["exposure"]["consumed"]["positions"][:5]
    values = [[counts.get(str(i), 0) for i in range(10)] for counts in positions]
    reader.set_title("B    Digit counts by place", loc="left", weight="bold", fontsize=11, pad=12)
    reader.imshow(values, cmap="GnBu", aspect="auto", vmin=0)
    reader.set_xticks(range(10))
    reader.set_xlabel("Digit")
    reader.set_yticks(range(5), ["1", "10", "100", "1k", "10k"])
    for j, row in enumerate(values):
        for i, n in enumerate(row):
            reader.text(i, j, str(n), fontsize=8, ha="center", va="center",
                        color="white" if n > max(map(max, values))*.65 else INK)
    finish(fig, output, "ii-recency-76804")


def ii_readout(source, output):
    data = json.loads((source / "ii-readout-76804.json").read_text())
    panel, unseen = (data["groups"][name] for name in ("primary/2", "novel/2"))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.5))
    fig.subplots_adjust(left=.11, right=.96, top=.67, bottom=.23, wspace=.54)
    heading(fig, "A stronger numerical signal still produced no exact answers",
            "Cahokia II.1   /   76,804   /   Standard depth   /   32 roots, 96 primary presentations",
            "Left and middle use supplied markers. Right uses 32 novel targets. Visible copying exposes the number and bypasses the tool.")
    arms = ["A0", "A1", "A4"]
    colors = [MUTED, DEPTH["Fast"], DEPTH["Standard"]]
    for ax, title in zip(axes, ("Return / anchor RMS", "Correct target places", "Exact replies"), strict=True):
        ax.set_title(title, fontsize=11, loc="left", pad=14, fontweight="bold")
        ax.grid(axis="y")
        ax.tick_params(length=0)
    ratios = [100*panel[a+"/trace"]["result_ratio"] for a in arms]
    bars = axes[0].bar(arms, ratios, color=colors, width=.68)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    axes[0].set(ylim=(0,16), yticks=[0,5,10,15])
    places = [panel[a+"/true"]["places"] for a in arms]
    counts = [sum(p["right"] for p in row) for row in places]
    bars = axes[1].bar(arms, counts, color=colors, width=.68)
    axes[1].bar_label(bars, labels=[f"{k}/{sum(p['n'] for p in row)}" for k,row in zip(counts,places,strict=True)],
                      padding=4, fontsize=9)
    axes[1].set(ylim=(0,34), yticks=[0,10,20,30])
    for ax in axes[:2]:
        ax.set_xticks(range(3), ["0×", "1×", "4×"])
        ax.set_xlabel("Magnitude gain", labelpad=9)
    counts = [unseen[k]["exact"] for k in ("A1/true", "B/native", "B/copy")]
    bars = axes[2].bar(["Inputs", "Neutral", "Visible"], counts, color=[colors[1], colors[1], DEPTH["Deep"]], width=.68)
    axes[2].bar_label(bars, labels=[str(k)+"/32" for k in counts], padding=4, fontsize=9)
    axes[2].set(ylim=(0,17), yticks=[0,5,10,15])
    axes[2].set_xlabel("Prompt condition", labelpad=9)
    finish(fig, output, "ii-readout-76804")


def ii_serialization(data, output):
    """Paired observations share a solver. Dots show counts, ticks mark prospective gates."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    fig.subplots_adjust(top=.715, bottom=.19, left=.19, right=.91, wspace=.82)
    states = [data["before"],data["after"]]
    tests = [
        ("Supplied result", [
            ("Exact reply", 96, 4, lambda a: a["exact"]),
            ("Follows swap", 32, 2, lambda a: a["follow_roots"]),
            ("Fixed digits", 290, 55, lambda a: a["place_hits"]),
            ("Correct sign", 96, 60, lambda a: a["sign"]),
            ("Correct length", 96, 44, lambda a: a["length"]),
            ("End turn", 96, 91, lambda a: a["terminated"]),
        ], [s["numerical"]["primary"] for s in states]),
        ("Autonomous path", [
            ("Required calls", 16, 11, lambda a: a["original"]["recall"]),
            ("Correctly skipped", 16, 13, lambda a: 16-a["original"]["false"]),
            ("Register pairs", 28, 22, lambda a: a["transfer"]["registers"]["paired_value"]),
            ("Action pairs", 128, 4, lambda a: a["actions"]["pairs"]),
            ("Correct values", 16, None, lambda a: a["original"]["correct"]),
            ("Joint success", 16, 2, lambda a: a["original"]["joint"]),
        ],states)
    ]
    colors = (DEPTH["Fast"],DEPTH["Standard"])
    for axis,(title,tests,groups) in zip(axes,tests,strict=True):
        axis.set_title(title,loc="left",pad=10,fontsize=12,weight="bold")
        for i,(label,n,gate,value) in enumerate(tests):
            if gate is not None:
                axis.plot(100*gate/n,i,marker="|",ms=20,mew=2,color=MUTED,zorder=1)
            for j,group in enumerate(groups):
                y = i + (j-.5)*.31
                count = value(group)
                axis.scatter(100*count/n,y,color=colors[j],s=36,zorder=3,edgecolor="white",linewidth=.6)
                axis.text(105,y,f"{count}/{n}",color=colors[j],va="center",fontsize=8)
        axis.set(yticks=range(len(tests)),yticklabels=[t[0] for t in tests],ylim=(len(tests)-.45,-.6),
                 xlim=(-3,102),xticks=[0,25,50,75,100],xlabel="Correct (%)")
        axis.grid(axis="x")
        axis.tick_params(length=0,pad=6,labelsize=9)
    heading(fig,"Can the model use a verified number?",
            "Standard depth  ·  Same development inputs and 16-key delta solve  ·  Vertical ticks show selected engineering thresholds",
            "Swap counts independent roots. Register pairs require two correct computations. Joint success also requires an exact terminated answer.")
    for j,label in enumerate(("II.1 parent rescored", "II.2 at 77,604")):
        fig.text(.11+.22*j,.79,"●  "+label,color=colors[j],fontsize=10,weight="bold")
    finish(fig, output, "ii-serialization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder holding sanitized CSV and JSON snapshots")
    parser.add_argument("output", type=Path, help="destination for rendered PNG figures")
    parser.add_argument("--active-history", type=Path, help="completed broad-worker active-history export")
    parser.add_argument("--milestones", type=Path, help="completed milestone CSV for paired figures")
    parser.add_argument("--panel", choices=("subset", "full"), default="subset")
    parser.add_argument("--context", type=int, default=1024)
    args = parser.parse_args()
    points = paired_checkpoints(args.milestones, args.panel, args.context) if args.milestones else None
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    for path in sorted(args.source.glob("ii-windows-*.json")):
        ii_windows(args.source, args.output, json.loads(path.read_text()))
    if (args.source / "ii-serialization.json").exists():
        ii_serialization(json.loads((args.source / "ii-serialization.json").read_text()), args.output)
    if (args.source / "ii-readout-76804.json").exists():
        ii_readout(args.source, args.output)
    if (args.source / "ii-assessment-76804.json").exists():
        ii_results(args.source, args.output)
        ii_recency(args.source, args.output)
    if (args.source / "ii-mechanisms-69205.json").exists():
        ii_reader(args.source, args.output)
    if (args.source / "ii-exposure-65551.json").exists():
        ii_exposure(args.source, args.output)
    if (args.source / "ii-opening.json").exists():
        ii_figures(args.source, args.output)
    if (args.source / "ii-periodic.json").exists():
        data = json.loads((args.source / "ii-periodic.json").read_text())
        ii_monitor(args.source, args.output, data)
        compare_language(args.source, args.output, data)
        if "program_support" in data:
            program_support(data, args.output)
        ii_checkpoint_diagnostics(data, args.output)
        ii_paired_review(data, args.output)
    if (args.source / "ii-procedures.json").exists():
        ii_procedures(args.source, args.output)
    if (args.source / "checkpoint-comparison.json").exists():
        checkpoint_effects(args.source / "checkpoint-comparison.json", args.output)
    validation(args.source / "standard-validation.csv", args.output)
    cost(args.source / "broad-depth-cost.csv", args.output)
    if (args.source / "dynamics.csv").exists():
        training_dynamics(args.source, args.output)
    recovery = args.source / "reboot-recovery.json"
    if recovery.exists():
        recovery_throughput(recovery, args.output)
    if args.active_history is not None:
        active_history(args.active_history, args.output)
    if points is not None:
        paired_figures(points, args.output, args.panel, args.context)


if __name__ == "__main__":
    main()
