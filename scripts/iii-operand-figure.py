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


def extract():
    from cahokia.iii.accounting import entries, exclusive
    from cahokia.iii.admission import run_path
    from scripts.iii_probe.study import history
    from scripts.iii_select.__main__ import JOBS

    with exclusive(run_path() / "run.lock"):
        records = history([r for r in entries() if r["id"] <= 388 + len(JOBS)], JOBS)
        if len(records) != len(JOBS):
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-private", action="store_true")
    cli.add_argument("--release", action="store_true")
    args = cli.parse_args()
    path = BASE.with_suffix(".json")
    svg = BASE.with_suffix(".svg")
    if args.release:
        data = verify(extract())
        xml = figure(data)
        with path.open("x") as stream:
            json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        with svg.open("x") as stream:
            stream.write(xml)
    data = verify(json.loads(path.read_text()))
    if svg.read_text() != figure(data):
        raise ValueError("chart diverges from evidence")
    if args.verify_private and data != extract():
        raise ValueError("mismatched private receipt")
    print(data["identity"])


if __name__ == "__main__":
    main()
