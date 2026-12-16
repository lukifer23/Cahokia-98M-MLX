"""Publish count-only diagnostics. Authenticate each arm and retain its original denominator."""

import argparse
import json

from cahokia.iii.artifacts import check, read_json, sign, SHA
from cahokia.iii.protocol import verify_scope
from scripts.confluence_analysis import (
    completion,
    patterns,
    retention,
    retention_report,
    standard,
    supplement,
    transfer,
)
from scripts.confluence_analysis.repair_result import aggregate, compare, check_pair
from scripts.confluence_analysis.report import select, verify_denominators
from . import admission, book, custody as c, development as dev, judgment, progress, report
from .development import publication
from .material import END

ARMS = ("candidate", "elementary")
PANELS = ("probe", "transfer")


def name(panel, arm):
    return "iii-retention-" + panel + "-" + arm


def job(panel, arm):
    # 'control' in historical transfer reports is original control A at 28,247.
    return panel + "-" + ("control" if arm == "elementary" else arm)


def anchors(data, arm):
    if arm == "elementary":
        return (
            publication(report.NAME)["inputs"]["elementary"],
            aggregate("elementary-result")["standard"],
        )
    native = data["standard"]
    return (
        dict(
            update=END,
            checkpoint=native["checkpoint"],
            review=native["identity"],
            lineage=publication(report.NAME)["lineage"],
            tensors=data["tensors"],
            chain=data["exposure"]["chain"],
        ),
        native,
    )


def probe(plan, i, d, record):
    signed = check(read_json(c.home() / "receipts" / f"{i}.json"))
    restored = check(read_json(c.home() / "restored" / f"{i}.json"), d["restore"])
    result = supplement.aggregate(d, d["source"], plan, i, signed, restored, "integrated")
    if transfer.depth_effects(d["depth"], d["roles"]["summary"]) != d["depth_effects"]:
        raise ValueError("inconsistent depth effects")
    return dict(
        summary=result,
        routing=retention_report.validate_routes(record, d),
        state={k: judgment.state_counts(v) for k, v in d["state"].items()},
        **select(d, "corrected", "clock", "numerical", "depth_effects", "local"),
    )


def held(plan, i, d, record):
    panel = check(read_json(c.folder() / "transfer" / (d["transfer"] + ".json")), d["transfer"])
    verify_scope(panel, plan["evaluation"]["transfer"])
    if (
        panel["binding"]["decision"] != plan["identity"]
        or panel["binding"]["ledger"] != i
        or panel["binding"]["checkpoint"] != record["binding"]["checkpoint"]
        or d["standard"] != standard.transfer(panel)
        or d["patterns"] != patterns.summarize(panel)
        or d["completion"]["summary"]
        != completion.summarize(d["completion"]["rows"], plan["evaluation"]["completion"])
        or {g["scenario"] for g in record["roots"]} & {g["scenario"] for g in panel["roots"]}
    ):
        raise ValueError("unpaired transfer")
    analyses = {}
    for depth, measured in d["depths"].items():
        docs = measured["documents"]
        analysis = retention.document_changes(record["documents"], docs, identical=depth == "2")
        if dict(analysis, documents=docs) != measured:
            raise ValueError("changed depth comparison")
        analyses[depth] = analysis
    return dict(
        layout=dev.layout(panel, "transfer"),
        **select(d, "standard", "patterns", "paired", "repetition"),
        depths=analyses,
        completion=d["completion"]["summary"],
    )


def collect(i, panel, arm, development):
    p, d, proof = dev.closed(i, job(panel, arm), progress.verify(publication(progress.NAME)))
    source, native = anchors(development, arm)
    record = (
        admission.inputs().control.review
        if arm == "elementary"
        else check(
            read_json(c.folder() / "reviews" / (source["review"] + ".json")), source["review"]
        )
    )
    if (
        d["source"] != source
        or native != standard.summarize(record)
        or p["evaluation"] != book.ticket(development["receipt"]["ledger"])["evaluation"]
    ):
        raise ValueError("different review or assessment plan")
    data = (probe if panel == "probe" else held)(p, i, d, record)
    return sign(
        c.wire(
            dict(
                version=name(panel, arm),
                receipt=proof,
                development=development["identity"],
                source=source,
                scope=select(
                    p["evaluation"],
                    *(("crossed", "state") if panel == "probe" else ("transfer", "completion")),
                ),
                **data,
            )
        )
    )


def verify_probe(x, native):
    m = x["summary"]
    base = aggregate("repair-probes")
    if (
        any(
            m[k] != x["receipt"][k]
            for k in ("decision", "ledger", "restore", "receipt", "seconds", "revision", "device")
        )
        or m["memory"]["peak"] != x["receipt"]["peak"]
        or x["scope"]["crossed"] != base["study"]["crossed"]
        or m["source"] != x["source"]
        or set(x["state"]) != {"development", "transfer"}
        or set(x["scope"]["state"]) != set(x["state"])
    ):
        raise ValueError("different probe scope")
    origin = base["arm"]
    supplement.verify_arm(
        m, native["conditions"], [v["matched"] for v in origin["derivatives"]], 79968063
    )
    supplement.verify_change(x["corrected"], origin, m)
    retention_report.routes(x["routing"], native["counts"]["family"])
    retention_report.verify_numerical(x["numerical"], m["arithmetic"]["counts"])
    depths = m["depth"]
    if set(x["depth_effects"]) != {k for k in depths if not k.endswith("/2")}:
        raise ValueError("incomplete depth comparisons")
    for k, v in x["depth_effects"].items():
        check_pair(v, (depths[k]["joint"] - depths[k[:-1] + "2"]["joint"]) / 96, 8)
    local = x["local"]
    if len(local) != 12 or any(
        r["arm"] != ("control" if j % 2 == 0 else "candidate") for j, r in enumerate(local)
    ):
        raise ValueError("changed derivative panel")
    for offset in (0, 1):
        supplement.verify_derivatives(local[offset::2], None)
    for a, b in zip(local[::2], local[1::2], strict=True):
        if (
            any(a[k] != b[k] for k in ("event", "depth", "text_norm"))
            or a["matched"] == b["matched"]
            or any(not 0 < r[k] < float("inf") for r in (a, b) for k in ("event_norm", "text_norm"))
        ):
            raise ValueError("unpaired elementary gradients")
    if set(x["clock"]) != {"features", "1", "2"}:
        raise ValueError("incomplete clock paths")
    for v in x["clock"].values():
        if set(v) != {"boundary", "above", "missing"}:
            raise ValueError("incomplete clock contrasts")
        for row in v.values():
            if (
                row["n"] != 64
                or not 0 <= row["aliased"] <= 64
                or (row["minimum"] == 0) != (row["aliased"] > 0)
                or not 0 <= row["minimum"] <= row["median"] <= row["maximum"] < float("inf")
            ):
                raise ValueError("impossible clock distances")
    for cell in x["state"].values():
        if (
            cell["n"] != 256
            or not 0
            <= cell["all_four"]
            <= cell["both_current"]
            <= min(cell["current_changed"], cell["current_other"])
            or not 0 <= cell["calls"] <= 256
            or not 0 <= cell["newest"] <= 256
            or any(
                not 0 <= cell[p + "_" + q] <= 64
                for p in ("original", "current")
                for q in ("changed", "other")
            )
        ):
            raise ValueError("inconsistent state questions")


def continuations(before, after, paired):
    if set(paired) != set(before) or set(before) != set(after):
        raise ValueError("unpaired continuation domains")
    for domain, scores in paired.items():
        x, y = before[domain], after[domain]
        n = x["groups"]
        k = x["counts"]["n"]
        if (
            n != y["groups"]
            or k != y["counts"]["n"]
            or set(scores) != {"prefix", "first", "four", "full", "controls"}
        ):
            raise ValueError("changed continuation support")
        for metric, d in scores.items():
            cap = 16 if metric == "prefix" else 1
            a, b = d["interval"]
            if not -cap <= a <= b <= cap or not -cap <= d["delta"] <= cap:
                raise ValueError("invalid generation effect")
            # With variable cuts per group the paired mean weights whole documents.
            delta = (y["counts"][metric] - x["counts"][metric]) / k if k == 4 * n else d["delta"]
            check_pair(d, delta, n)


def verify_held(x, native):
    old = aggregate("transfer")
    current = x["standard"]
    scopes = x["scope"]
    if (
        any(scopes[k] != old["study"][k] for k in ("completion", "transfer"))
        or "official" in current
        or current["identity"] == native["identity"]
        or current["checkpoint"] != native["checkpoint"]
        or current["update"] != END
        or current["language"] != native["language"]
        or set(x["paired"]) != set(transfer.ARMS)
        or set(x["depths"]) != {"1", "2", "3"}
        or x["depths"]["2"]["language"] != native["language"]
    ):
        raise ValueError("changed transfer coverage")
    verify_denominators(current, 5696)
    patterns.verify(x["patterns"], current)
    dev.verify_layout(x["layout"], current)
    completion.verify(x["completion"], scopes["completion"])
    for ref, before in old["arms"].items():
        compare(before["standard"], current, x["paired"][ref]["results"])
        continuations(before["completion"], x["completion"], x["paired"][ref]["generation"])
    for depth, measured in x["depths"].items():
        for domain, v in native["language"].items():
            u = measured["language"][domain]
            if any(u[k] != v[k] for k in ("groups", "bytes", "labels")) or not 0 < u["bpb"] < float(
                "inf"
            ):
                raise ValueError("changed depth support")
        for domain, n in (("pooled", 168), ("python", 24)):
            a = measured["paired"][domain]
            if a["group_mean"]["n"] != n or not 0 <= a["better"] + a["worse"] <= (
                0 if depth == "2" else n
            ):
                raise ValueError("changed language denominator")
    reps = x["repetition"]
    for stream in ("generated", "reference"):
        pooled = reps["pooled/" + stream]
        by_domain = []
        for domain, y in x["completion"].items():
            cell = reps[domain + "/" + stream]
            if (
                cell["n"] != y["groups"]
                or not cell["turn"] <= cell["controls"]
                or any(not 0 <= v <= cell["n"] for v in cell.values())
            ):
                raise ValueError("unmatched continuation count")
            if domain != "pooled":
                by_domain.append(cell)
        if any(sum(r[k] for r in by_domain) != v for k, v in pooled.items()):
            raise ValueError("unmatched first-cut totals")


def verify(record, panel, arm, development):
    x = check(record)
    source, native = anchors(development, arm)
    r = x["receipt"]
    if (
        x["version"] != name(panel, arm)
        or x["development"] != development["identity"]
        or r["job"] != job(panel, arm)
        or r["endpoint"] != source["checkpoint"]
        or x["source"] != source
        or r["ledger"] <= development["receipt"]["ledger"]
        or not 0 < r["seconds"] <= book.JOBS[r["job"]].cap
        or not 0 < r["peak"] <= 11 * 2**30
        or any(not SHA.fullmatch(r[k]) for k in ("decision", "restore", "receipt", "evidence"))
    ):
        raise ValueError("incompatible measurement")
    (verify_probe if panel == "probe" else verify_held)(x, native)
    return x


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--ledger", type=int)
    args = cli.parse_args()
    development = dev.verify(publication(dev.NAME))
    key = args.panel, args.arm
    record = collect(args.ledger, *key, development) if args.ledger else publication(name(*key))
    print(json.dumps(verify(record, *key, development), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
