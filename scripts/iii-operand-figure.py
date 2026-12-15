"""Release only counts, aggregates and identities. Never substitute missing receipts."""

import argparse
import json
from pathlib import Path
from statistics import median
from cahokia.iii.artifacts import check, sign
from cahokia.iii.protocol import intervals
from scripts.iii_probe.data import VERSION
from scripts.iii_probe.metrics import comparison

BASE = Path(__file__).resolve().parents[1] / "docs" / "figures" / "iii-operand"


def extract(syntax=False):
    from cahokia.iii.accounting import entries, exclusive
    from cahokia.iii.admission import run_path
    from scripts.iii_probe.study import history
    from scripts.iii_select.__main__ import JOBS

    jobs = JOBS
    if syntax:
        from scripts import iii_roles

        jobs = {k: v for k, v in iii_roles.JOBS.items() if k != "fit-role-check"}

    with exclusive(run_path() / "run.lock"):
        records = history([r for r in entries() if r["id"] <= 388 + len(jobs)], jobs)
        if len(records) != len(jobs):
            raise ValueError("missing investigation receipts")
    receipts = {
        p["job"]: dict(
            row=o["ledger"],
            seconds=o["seconds"],
            source=p["revision"],
            checkpoint=p["state"],
            decision=p["identity"],
            evidence=o["result"],
        )
        for o, p, _ in records
    }
    reports = {p["job"]: body for _, p, body in records}

    if syntax:
        return wording(reports, receipts)

    def numeric(t):
        return {
            k: t[k]
            for k in (
                "total",
                "roots",
                "width",
                "both",
                "left",
                "right",
                "duplicate",
                "complete",
                "hits",
                "order",
            )
        }

    frozen = {}
    for job in ("fit-parent", "fit-control", "fit-triple"):
        report = reports[job]
        tests = report["results"]
        frozen[job] = dict(
            timing={k: median(v) for k, v in report["cost"]["timing3"]["seconds"].items()},
            comparisons=report["decision"]["comparisons"],
            conditions={
                k: {
                    m: numeric(data[m])
                    for m in (
                        "native",
                        "linear_first",
                        "pointer",
                        "late",
                        "scrambled",
                        "shuffle_test",
                        "pointer_replica",
                        "oracle_alignment",
                    )
                }
                for k, data in tests.items()
                if k in ("test3", "test2", "names3", "wide3", "short2", "wording3")
            },
        )
    train = reports["fit-auxiliary"]
    learned = {
        name: {arm: numeric(r) for arm, r in task.items()}
        for name, task in train["results"].items()
    }
    integrated = reports["fit-integrated"]
    complete = {
        arm: {k: stats[k] for k in ("per_root", "size", "roots", "n", "pairs", "complete")}
        for arm, r in integrated["arms"].items()
        for stats in [r["tasks"]["base3"]]
    }
    return sign(
        dict(
            complete=complete,
            integrated=integrated["decisions"],
            protocol=VERSION,
            receipts=receipts,
            panel=reports["prepare-probe"]["digest"],
            auxiliary=reports["fit-seal"]["material"]["digest"],
            parameters=train["parameters"]["identity"],
            frozen=frozen,
            learned=learned,
            decisions=train["decisions"],
            learning={k: v["learning"] for k, v in train["arms"].items()},
        )
    )


def verify(data):
    """Recompute prospective intervals from released counts in their original root order."""
    check(data)
    if data["protocol"] != VERSION:
        raise ValueError("wrong released study")

    def validate(groups):
        for name, record in groups.items():
            for m in record.values():
                if (
                    len(m["hits"]) != m["roots"]
                    or sum(m["hits"]) != m["both"]
                    or (
                        m["width"] * m["roots"] != m["total"]
                        or any(type(i) != int or not 0 <= i <= m["width"] for i in m["hits"])
                        or m["hits"].count(m["width"]) != m["complete"]
                    )
                ):
                    raise ValueError("invalid root totals " + name)

    for frozen in data["frozen"].values():
        validate(frozen["conditions"])
        primary = frozen["conditions"]["test3"]
        for name, stats in frozen["comparisons"].items():
            if name == "position":
                counts = dict(primary["native"], hits=[6] * 64)
            else:
                counts = primary[name]
            if comparison(primary["pointer"], counts, ["pointer", name]) != stats:
                raise ValueError("frozen interval mismatch")
    validate(data["learned"])
    for arm, record in data["decisions"].items():
        for field, tag, label in (("primary", "base3", "aux"), ("names", "names3", "names")):
            for ref, v in record[field].items():
                task = data["learned"][tag]
                if comparison(task[arm], task[ref], [label, arm, ref]) != v:
                    raise ValueError("paired auxiliary interval mismatch")
    for arm, counts in data["complete"].items():
        hits = counts["per_root"]
        if (
            len(hits) != counts["roots"]
            or len(hits) != 64
            or counts["size"] != 36
            or counts["n"] != 2304
            or any(type(x) != int or not 0 <= x <= 36 for x in hits)
            or sum(hits) != counts["pairs"]
            or hits.count(36) != counts["complete"]
        ):
            raise ValueError("inconsistent complete pair counts")
        if arm in ("categorical", "native"):
            continue
        for ref in ("categorical", "native"):
            diffs = [
                (b - a) / 36 for b, a in zip(hits, data["complete"][ref]["per_root"], strict=True)
            ]
            expected = dict(
                intervals(diffs, ["iii-prefix-selector-v1", "paired", arm, ref]),
                better=sum(x > 0 for x in diffs),
                worse=sum(x < 0 for x in diffs),
            )
            if data["integrated"][arm]["intervals"][ref] != expected:
                raise ValueError("integrated interval mismatch")
    return data


def figure(data):
    """A shared 0–100 scale, with exact numerator counts visible in every cell."""
    title = "Operand choice and complete answers on the same frozen backbone"
    panels = [
        ("Familiar names", "base3"),
        ("Unseen names", "names3"),
        ("Wider inputs", "wide3"),
        ("Paraphrase", "wording3"),
        ("Reversed grammar", "reverse_syntax3"),
        ("Complete pairs", "complete"),
    ]
    output = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="560" viewBox="0 0 1040 560" role="img">',
        f"<title>{title}</title>",
        '<rect width="1040" height="560" fill="#faf9f6"/>',
        '<g font-family="system-ui,sans-serif" fill="#192d42">',
    ]

    def text(x, y, s, size=15, bold=False):
        output.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}">{s}</text>'
        )

    text(36, 46, title, 24, True)
    text(
        36,
        79,
        "64 independent three-record groups · 36 requests per group · 2,304 decisions per cell",
        16,
    )
    colors = ["#687889", "#93633b", "#3971ad", "#007e77"]
    arms = ["native", "categorical", "marker", "pool"]
    for i, name in enumerate(
        ("Native writer", "Trained rows", "Marker pointer", "Prefix attention")
    ):
        text(234 + 196 * i, 126, name, 16, True)
    for j, (name, key) in enumerate(panels):
        y = 154 + 52 * j + (20 if j == 5 else 0)
        if j == 5:
            output.append(f'<path d="M36 {y-20} H1000" stroke="#a4b4ba"/>')
        text(36, y + 15, name, 16, True)
        for i, arm in enumerate(arms):
            count = (
                data["complete"][arm]["pairs"]
                if key == "complete"
                else data["learned"][key][arm]["both"]
            )
            x = 234 + 196 * i
            output.append(f'<rect x="{x}" y="{y}" width="112" height="17" fill="#e0e6e7"/>')
            output.append(
                f'<rect x="{x}" y="{y}" width="{112*count/2304:.3f}" height="17" fill="{colors[i]}"/>'
            )
            text(x + 120, y + 15, f"{count:,}", 14, True)
    text(
        36,
        504,
        "Upper rows measure both ordered addresses. Reversing the grammar reverses the expected role order.",
        15,
    )
    text(
        36,
        531,
        "Last row uses familiar names and requires clean retrieval plus autonomous supported computation and exact termination.",
        14,
    )
    output.append("</g></svg>")
    return "\n".join(output) + "\n"


def wording(reports, receipts):
    from scripts import iii_roles as roles

    study = reports["fit-roles"]
    fields = (
        "roots",
        "width",
        "order",
        "hits",
        "total",
        "both",
        "left",
        "right",
        "complete",
        "duplicate",
        "forward",
        "reverse",
        "bidirectional",
        "equivariant",
        "accuracy",
    )
    counts = {
        name: {k: {field: s[field] for field in fields} for k, s in group.items()}
        for name, group in study["results"].items()
    }
    retention = {
        k: dict(total=r["total"], family={name: f["joint"] for name, f in r["family"].items()})
        for k, r in reports["fit-retention"]["retention"].items()
    }
    return sign(
        dict(
            protocol=roles.VERSION,
            panel=reports["fit-role-seal"]["panel"]["digest"],
            receipts={k: v for k, v in receipts.items() if v["row"] > 396},
            parameters=study["parameters"]["identity"],
            results=counts,
            decision=study["decision"],
            learning={k: v["learning"] for k, v in study["arms"].items()},
            attention=study["attention"],
            retention=retention,
            exploratory={
                tag: comparison(row["pool"], row["original_pool"], ["wording", tag])
                for tag, row in counts.items()
            },
        )
    )


def verify_wording(data):
    from scripts import iii_roles as roles

    check(data)
    groups = data["results"]
    tags = {k + s for k in roles.TESTS for s in ("", "_names")} | {"short"}
    if data["protocol"] != roles.VERSION or set(groups) != tags:
        raise ValueError("wrong wording panel")
    for name, group in groups.items():
        if set(group) != {
            "pool",
            "native",
            "categorical",
            "original_pool",
            "original_categorical",
            "shuffled",
        }:
            raise ValueError("missing comparison")
        for v in group.values():
            width = 4 if name == "short" else 36
            if (
                v["roots"] != 64
                or v["width"] != width
                or v["total"] != 64 * width
                or len(v["hits"]) != 64
                or any(type(i) != int or not 0 <= i <= width for i in v["hits"])
                or sum(v["hits"]) != v["both"]
                or v["complete"] != v["hits"].count(width)
                or v["accuracy"] != v["both"] / v["total"]
                or v["forward"] + v["reverse"] != v["both"]
                or not v["both"]
                <= min(v["left"], v["right"])
                <= max(v["left"], v["right"])
                <= v["total"]
                or v["duplicate"] + v["both"] > v["total"]
                or v["order"] != groups["short" if width == 4 else "ordinary"]["native"]["order"]
            ):
                raise ValueError("invalid ordered counts")
        delta = comparison(group["pool"], group["original_pool"], ["wording", name])
        if data["exploratory"][name] != delta:
            raise ValueError("invalid wording comparison")
    if roles.decision(groups) != data["decision"]:
        raise ValueError("wording decision mismatch")
    for r in data["retention"].values():
        if sum(r["family"].values()) != r["total"]["joint"] or r["total"]["required"] != 1408:
            raise ValueError("retention denominator mismatch")
    return data


def wording_chart(data):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="550" viewBox="0 0 980 550" role="img">',
        "<title>Which operand fails when phrasing changes?</title>",
        '<rect width="980" height="550" fill="#faf9f6"/>',
        '<g font-family="system-ui,sans-serif" fill="#192d42">',
    ]

    def label(x, y, text, size=15, bold=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}">{text}</text>'
        )

    label(30, 42, "Binding after practice in both word orders", 24, True)
    label(
        30,
        72,
        "Ordered subtraction addresses · 64 fact groups × 36 requests · each column counts decisions out of 2,304",
    )
    fields = [
        ("left", "Left correct", "#3971ad"),
        ("right", "Right correct", "#007e77"),
        ("both", "Both correct", "#27455f"),
        ("duplicate", "Duplicates", "#b24927"),
    ]
    for i, (_, title, _) in enumerate(fields):
        label(245 + i * 179, 115, title, 15, True)
    for offset, suffix in enumerate(("", "_names")):
        y = 147 + 185 * offset
        label(30, y, "New names" if offset else "Familiar names", 16, True)
        for j, (k, title) in enumerate(
            (
                ("ordinary", "Taught order"),
                ("subtract", "Taught reverse"),
                ("decreased", "New wording"),
                ("deducted", "New reverse"),
            )
        ):
            row = data["results"][k + suffix]["pool"]
            cy = y + 32 + 35 * j
            label(30, cy, title)
            for i, (field, _, color) in enumerate(fields):
                x = 245 + i * 179
                value = row[field]
                out.append(f'<rect x="{x}" y="{cy-13}" width="99" height="14" fill="#dfe5e8"/>')
                out.append(
                    f'<rect x="{x}" y="{cy-13}" width="{99*value/row["total"]:.3f}" height="14" fill="{color}"/>'
                )
                label(x + 105, cy, f"{value:,}", 14, True)
    label(
        30,
        516,
        "Reverse forms mention the right operand first. Each row reuses the same facts and displays.",
    )
    label(
        30,
        538,
        "All target addresses are distinct. This test measures the isolated selector before execution and generation.",
        14,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-private", action="store_true")
    cli.add_argument("--release", action="store_true")
    cli.add_argument("--roles", action="store_true")
    args = cli.parse_args()
    base = BASE.with_name("iii-roles") if args.roles else BASE
    validate, draw = (verify_wording, wording_chart) if args.roles else (verify, figure)
    path = base.with_suffix(".json")
    svg = base.with_suffix(".svg")
    if args.release:
        data = validate(extract(args.roles))
        xml = draw(data)
        with path.open("x") as stream:
            json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        with svg.open("x") as stream:
            stream.write(xml)
    data = validate(json.loads(path.read_text()))
    if svg.read_text() != draw(data):
        raise ValueError("chart diverges from evidence")
    if args.verify_private and data != extract(args.roles):
        raise ValueError("mismatched private receipt")
    print(data["identity"])


if __name__ == "__main__":
    main()
