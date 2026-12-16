"""Summarize closed Confluence work without loading a model or emitting individual inputs."""

from collections import Counter, defaultdict
import json
from statistics import median

from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.manager import receipts
from cahokia.iii.protocol import validate
from cahokia.iii.scoring import language_summary
from cahokia.iii.snapshots import head
from cahokia.campaign import artifact_home
from scripts.iii_analysis.scales import metrics
from scripts.iii_refine.audit import population, baselines
from scripts.confluence import release as rel, spec


def summarize(rows, seconds):
    streams = {s: [r for r in rows if r["stream"] == s] for s in ("text", "event")}
    if sum(map(len, streams.values())) != len(rows) or min(map(len, streams.values())) < 2:
        raise ValueError("incomplete training streams")
    totals = Counter()
    moves = defaultdict(list)
    for r in rows:
        totals.update(r["exposure"])
        for name, (change, norm) in r.get("movement", {}).items():
            if norm > 0:
                moves[name].append(change / norm)
    stats = {k: metrics(v) for k, v in streams.items()}
    for stream, labels in (
        ("text", ("natural",)),
        ("event", ("assistant", "fields", "places", "routing")),
    ):
        if any(stats[stream]["losses"][key]["count"] != totals[key] for key in labels):
            raise ValueError("inconsistent supervision")
    if totals["routing"] + totals["returns"] - totals["calls"] != totals["rows"]:
        raise ValueError("inconsistent event counts")
    synced = sum(r["synchronized_seconds"] for r in rows)
    widths = [totals[f"length/{i}"] for i in range(1, 7)]
    signs = {k: totals["sign/" + k] for k in ("negative", "positive", "zero")}
    if sum(widths) != totals["returns"] or sum(signs.values()) != totals["returns"]:
        raise ValueError("unreported numerical stratum")
    return dict(
        updates=len(rows),
        seconds=seconds,
        charged_rate=totals["natural"] / seconds,
        synchronized_rate=totals["natural"] / synced,
        synchronized_seconds=synced,
        counts={
            k: totals[k]
            for k in (
                "natural",
                "rows",
                "assistant",
                "calls",
                "routing",
                "fields",
                "places",
                "returns",
            )
        },
        widths=widths,
        signs=signs,
        streams=stats,
        relative_event_movement={k: dict(n=len(v), median=median(v)) for k, v in moves.items()},
    )


def health_sample(source, target):
    """Restrict historical evidence to the very same requests and language documents."""
    if source["settings"] != dict(target["settings"], roots=source["settings"]["roots"]):
        raise ValueError("different inference conditions")
    lookup = {r["scenario"]: r for r in source["roots"]}
    roots = [lookup[r["scenario"]] for r in target["roots"]]
    for x, y in zip(roots, target["roots"], strict=True):
        if any(x[k] != y[k] for k in ("family", "index", "requests")):
            raise ValueError("unmatched health requests")

    def key(d):
        return tuple(d[k] for k in ("domain", "group", "document", "bytes", "labels"))

    docs = {key(d): d for d in source["documents"]}
    language = language_summary([docs[key(d)] for d in target["documents"]])
    stats = population(roots)
    verified = [r for g in roots for r in g["rows"] if r["condition"] == "verified"]
    return dict(
        update=source["binding"]["update"],
        counts=stats["total"],
        temporal_false=stats["family"]["time"]["false"],
        verified=dict(exact=sum(r["exact"] for r in verified), total=len(verified)),
        language={d: {k: language[d][k] for k in ("groups", "bpb")} for d in ("pooled", "python")},
    )


def verify(report):
    """Check the released totals without any campaign files."""
    streams = report["streams"]
    counts = report["counts"]
    total = sum(s["steps"] for s in streams.values())
    targets = counts["natural"]
    seconds = sum(a["seconds"] for a in report["attempts"].values())
    synchronized = sum(s["times"]["synchronized_seconds"] for s in streams.values())
    cfg = spec.config().training
    if (
        report["version"] != spec.VERSION
        or report["updates"] != total
        or report["update"] != spec.BASE + total
        or report["update"] > spec.END
        or report["complete"] != (report["update"] == spec.END)
        or streams["text"]["steps"] * cfg.text_targets != targets
        or streams["event"]["steps"] * cfg.event_rows != counts["rows"]
        or counts["rows"] != counts["routing"] + counts["returns"] - counts["calls"]
        or sum(report["widths"]) != counts["returns"]
        or sum(report["signs"].values()) != counts["returns"]
        or any(not 0 <= s["clipped"] <= s["steps"] for s in streams.values())
        or seconds != report["seconds"]
        or abs(synchronized - report["synchronized_seconds"]) > 1e-6
        or abs(targets / seconds - report["charged_rate"]) > 1e-6
        or abs(targets / synchronized - report["synchronized_rate"]) > 1e-6
    ):
        raise ValueError("unreconciled aggregate")
    updates = [s["candidate"]["update"] for s in report["health"]]
    if (
        not updates
        or updates != sorted(set(updates))
        or not spec.BASE < updates[0] <= updates[-1] <= report["update"]
    ):
        raise ValueError("missing or repeated health observations")
    for sample in report["health"]:
        for arm in ("parent", "control", "candidate"):
            c = sample[arm]["counts"]
            if (
                (c["direct"], c["required"]) != (18, 23)
                or c["clean"] + c["miss"] + c["false"] != c["direct"]
                or c["called"] + c["declined_exact"] + c["declined_wrong"] != c["required"]
                or not 0 <= c["joint"] <= c["supported"] <= c["valid"] <= c["called"]
                or not 0 <= sample[arm]["temporal_false"] <= min(c["false"], 4)
                or not 0
                <= sample[arm]["verified"]["exact"]
                <= sample[arm]["verified"]["total"]
                == 24
            ):
                raise ValueError("unreconciled autonomous outcomes")


def report(*, through_review=False):
    window = check(read_json(rel.home() / "window.json"), rel.WINDOW)
    ledger = entries()
    if through_review:
        from scripts.confluence_analysis.endpoint import original_history

        _, _, done = original_history(ledger)
    else:
        done = rel.history(ledger, window)
    material = rel.evidence("seal")
    root = rel.branch()
    state = check(read_json(head(root / "checkpoints") / "state.json"))
    run = check(read_json(root / "lineage.json"), state["lineage"])
    parent = check(
        read_json(run_path() / "pins" / "foundation-band" / "state.json"), window["parent"]
    )
    if (
        run["experiment"]["seal"] != material["identity"]
        or run["experiment"]["parent"] != parent["identity"]
    ):
        raise ValueError("unpaired release")
    chain = parent["chain"]
    checkpoint = parent["identity"]
    rows, attempts = [], {}
    for job in ("qualify", "train", "resume"):
        if job not in done:
            continue
        data = rel.evidence(job)
        i = data["ledger"]
        plan = rel.ticket(i)
        if (
            plan["run"] != run["identity"]
            or plan["state"] != checkpoint
            or plan["start"] != spec.BASE + len(rows)
        ):
            raise ValueError("discontinuous training decision")
        for r in receipts(root / "steps" / f"{i}.jsonl"):
            if (
                r["previous"] != chain
                or r["decision"] != plan["identity"]
                or r["ledger"] != i
                or r["update"] != spec.BASE + len(rows) + 1
                or r["update"] > plan["end"]
                or r["work"] != material["work"][len(rows)]
            ):
                raise ValueError("unmatched training receipt")
            rows.append(r)
            chain = r["identity"]
        if data["applied"] != spec.BASE + len(rows) or data["applied"] <= plan["start"]:
            raise ValueError("incorrect attempt endpoint")
        checkpoint = data["checkpoint"]
        attempts[i] = dict(
            seconds=next(r["seconds"] for r in ledger if r["id"] == i),
            peak=data["memory"]["peak"],
            restore_seconds=data["restore_seconds"],
            save_seconds=sum(v for _, v in data["saves"]),
            saves=len(data["saves"]),
        )
    if (
        checkpoint != state["identity"]
        or chain != state["chain"]
        or state["update"] != spec.BASE + len(rows)
        or {int(p.stem) for p in (root / "steps").glob("*.jsonl")} != set(attempts)
    ):
        raise ValueError("uncovered work")
    health = []
    base, control = baselines()
    if any(ref["binding"][k] != run[k] for ref in (base, control) for k in ("data", "tokenizer")):
        raise ValueError("different data")
    for path in sorted((root / "periodic").glob("*.json")):
        rec = check(read_json(path))
        review = rec["review"]
        validate(review)
        j = rec["update"] - spec.BASE - 1
        if (
            not 0 <= j < len(rows)
            or rec["ledger"] != rows[j]["ledger"]
            or review["tier"] != "health"
            or review["binding"]
            != dict(
                run=run["identity"],
                update=rec["update"],
                ledger=rows[j]["ledger"],
                chain=rows[j]["identity"],
            )
        ):
            raise ValueError("unmatched health review")
        health.append(
            dict(
                parent=health_sample(base, review),
                control=health_sample(control, review),
                candidate=health_sample(review, review),
            )
        )
    return dict(
        version=spec.VERSION,
        checkpoint=checkpoint,
        update=state["update"],
        complete=state["update"] == spec.END,
        attempts=attempts,
        health=health,
        **summarize(rows, sum(a["seconds"] for a in attempts.values())),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--through-review", action="store_true",
        help="authenticate and replay the original experiment through its closed review",
    )
    args = parser.parse_args()
    with exclusive(run_path() / "run.lock"):
        if locked(artifact_home() / "compute.lock"):
            raise RuntimeError("check after compute closes")
        result = report(through_review=args.through_review)
        verify(result)
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
