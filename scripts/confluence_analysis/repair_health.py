"""Read tiny immutable observations after the next application has signed their digests."""

import argparse
import json
from collections import defaultdict
from cahokia.iii.artifacts import read_json, check
from cahokia.iii.manager import receipts
from cahokia.iii.protocol import validate
from scripts.confluence import release
from scripts.confluence_next import admit
from scripts.iii_confluence_report import health_sample
from . import managed, report

VERSION = "confluence-repair-health-v1"


def observations():
    base = check(read_json(release.branch() / "periodic" / "407-25351.json"))["review"]
    validate(base)
    results = []
    root = admit.folder()
    events = defaultdict(dict)
    for path in sorted((root / "periodic").glob("*.json")):
        d = check(read_json(path))
        i = d["ledger"]
        if path.name != f"{i}-{d['update']}.json":
            raise ValueError("changed periodic identity")
        events[i][d["update"]] = d
    for i in sorted(events):
        plan = managed.ticket(i)
        if plan["job"] not in admit.TRAIN:
            raise ValueError("unexpected health owner")
        for row in receipts(root / "steps" / f"{i}.jsonl", incomplete=True):
            if row["health"] is None:
                continue
            d = events[i][row["update"] - 1]
            review = d["review"]
            validate(review)
            if (
                any(
                    review[k] != base[k]
                    for k in ("panel", "documents_id", "settings", "tier")
                )
                or review["binding"]
                != dict(
                    ledger=i,
                    decision=plan["identity"],
                    update=d["update"],
                    chain=d["chain"],
                    run=plan["run"],
                )
                or d["decision"] != plan["identity"]
                or row["health"] != d["identity"]
                or row["previous"] != d["chain"]
                or row["decision"] != plan["identity"]
                or row["ledger"] != i
            ):
                raise ValueError("not the original health inputs or chain")
            results.append(
                dict(
                    ledger=i,
                    receipt=d["identity"],
                    review=review["identity"],
                    next_application=row["identity"],
                    sample=health_sample(review, base),
                )
            )
    return dict(
        version=VERSION,
        panel=base["panel"],
        documents=base["documents_id"],
        observations=results,
    )


def verify(x):
    known = read_json(report.FIGURES / "iii-confluence-health.json")
    if (
        x["version"] != VERSION
        or not x["observations"]
        or any(known[k] != x[k] for k in ("panel", "documents"))
    ):
        raise ValueError("different health scope")
    last = 25175
    seen = set()
    for r in x["observations"]:
        s = r["sample"]
        c = s["counts"]
        if (
            not last < s["update"] <= 28247
            or r["review"] in seen
            or c["required"] != 23
            or c["direct"] != 18
            or c["called"] + c["declined_wrong"] + c["declined_exact"] != 23
            or c["clean"] + c["miss"] + c["false"] != 18
            or c["valid"]
            != c["supported"] + c["accidental"] + c["untested"] + c["wrong_value"]
            or not 0 <= c["joint"] <= c["supported"] <= c["valid"] <= c["called"] <= 23
            or not 0 <= s["temporal_false"] <= min(4, c["false"])
            or not 0 <= s["verified"]["exact"] <= s["verified"]["total"] == 24
            or s["language"]["python"]["groups"] != 2
            or s["language"]["pooled"]["groups"] != 14
        ):
            raise ValueError("changed health numerators or support")
        last = s["update"]
        seen.add(r["review"])


def figure(data):
    from . import figures, health

    verify(data)
    earlier = read_json(health.PATH)
    health.verify(earlier)
    reference = read_json(health.PATH.with_name("iii-confluence.json"))["health"][0]
    left = earlier["samples"]
    right = [r["sample"] for r in data["observations"]]
    if len(left) != len(right) or len(right) != 2:
        raise ValueError("expected two observed checks per recipe")
    series = [("III", reference["parent"]), ("A", reference["control"])]
    for a, b in zip(left, right, strict=True):
        series.extend([("III.1", a), ("Correction", b)])
    colors = figures.COLORS[:4]
    return figures.chart(
        "Two observations on the same 41 requests",
        "One scenario per family. III and A use the identical subset of their endpoint reviews. Each row gives the update.",
        [
            (f'{name}  {v["update"]:,}', v["counts"], v["verified"])
            for name, v in series
        ],
        "Clocks and variants repeat the same facts. Eligibility depends on the complete Standard and companion reviews.",
        colors=colors + colors[2:],
        category="HEALTH",
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--observed", action="store_true")
    cli.add_argument("--write-figure", action="store_true")
    args = cli.parse_args()
    if args.observed and args.write_figure:
        cli.error("render from the checked public counts only")
    data = (
        observations()
        if args.observed
        else read_json(report.FIGURES / "iii-confluence-repair-health.json")
    )
    verify(data)
    if not args.observed:
        path = report.FIGURES / "iii-confluence-repair-health.svg"
        svg = figure(data)
        if args.write_figure:
            path.write_text(svg)
        if path.read_text() != svg:
            raise ValueError("different health figure")
    print(
        json.dumps(
            (
                data
                if args.observed
                else [z["sample"]["update"] for z in data["observations"]]
            ),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
