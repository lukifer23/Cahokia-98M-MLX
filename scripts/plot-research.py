#!/usr/bin/env python3
"""Render publication figures from Cahokia's sanitized CSV exports."""
import argparse
import csv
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
    groups = defaultdict(list)
    for row in table(source):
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
            "Source: fixed language validation logs through update 3,932. Lower loss is better.")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder holding the two sanitized CSV snapshots")
    parser.add_argument("output", type=Path, help="destination for rendered PNG figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    validation(args.source / "standard-validation.csv", args.output)
    cost(args.source / "broad-depth-cost.csv", args.output)


if __name__ == "__main__":
    main()
