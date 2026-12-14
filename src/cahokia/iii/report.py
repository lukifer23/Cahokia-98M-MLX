"""CPU-only progress reports. Distinguish attempted, durable and replayed exposure."""

from collections import defaultdict, deque
import statistics

from .accounting import entries
from .admission import active_state, run_path
from .artifacts import read_json, root, space
from .corpus import Corpus
from .manager import show, receipts, verify_chain, history
from .provenance import validate_run
from .snapshots import head, inspect, GENERATION


def inventory(config):
    path = run_path()
    status = show()
    if status["worker_lock_held"] or status["compute_lock_held"]:
        raise RuntimeError("full inspection requires released compute")
    run = validate_run(config, read_json(path / "lineage.json"))
    data = Corpus(root("data", run["data_name"]), run["data"])
    latest = head(path / "checkpoints")
    reports = {}
    for folder in ("checkpoints", "pins"):
        directory = path / folder
        if directory.exists():
            for member in sorted(directory.iterdir()):
                if not member.is_dir() or member.name.startswith("."):
                    continue
                if folder == "checkpoints" and not GENERATION.fullmatch(member.name):
                    raise ValueError("unexpected generation")
                state = inspect(member, config, run)
                verify_chain(path, state, run)
                reports[f"{folder}/{member.name}"] = dict(
                    identity=state["identity"],
                    tensors=state["tensors"],
                    update=state["update"],
                    rates=state["rates"],
                    natural=data.exposure(state["progress"]["exposure"].get("natural", 0)),
                )
    return dict(
        run=run["identity"],
        data=run["data"],
        verified=reports,
        latest=latest.name if latest else None,
        storage=space(),
    )


def report(config):
    path = run_path()
    status = show()
    if not (path / "lineage.json").exists():
        return dict(status=status)
    run = validate_run(config, read_json(path / "lineage.json"))
    state = active_state(config, run)
    steps, committed, attempted, count = history(path, state, run)
    recent = defaultdict(lambda: deque(maxlen=100))
    seconds = defaultdict(float)
    opening = state["progress"]["opening"] if state else 0
    for p in steps:
        for row in receipts(p, incomplete=True):
            if row["identity"] not in committed:
                continue
            stream = "opening" if row["update"] <= opening else row["stream"]
            seconds[stream] += row["synchronized_seconds"]
            recent[stream].append(row)
    metrics = {}
    for stream, values in recent.items():
        metrics[stream] = dict(
            last_n=len(values),
            loss_mean=statistics.fmean(r["loss"] for r in values),
            norm_median=statistics.median(r["gradient_norm"] for r in values),
            clipped=sum(r["clip_multiplier"] < 1 for r in values),
            multiplier_median=statistics.median(r["clip_multiplier"] for r in values),
            seconds=seconds[stream],
            median_seconds={
                k: statistics.median(r[k] for r in values)
                for k in (
                    "preparation_seconds",
                    "forward_backward_seconds",
                    "reduction_seconds",
                    "optimizer_seconds",
                    "synchronized_seconds",
                )
            },
            losses={
                key: dict(
                    total_nll=sum(r["losses"][key]["nll"] for r in values),
                    labels=sum(r["losses"][key]["count"] for r in values),
                )
                for key in values[-1]["losses"]
            },
            median_gradient_by_component={
                key: statistics.median(r["gradient_groups"][key] for r in values)
                for key in values[-1]["gradient_groups"]
            },
        )
    charged = sum(
        (r["seconds"] or 0.0) for r in entries() if r["phase"] in ("iii-qualify", "iii-train")
    )
    surviving = state["progress"]["exposure"] if state else {}
    natural = surviving.get("natural", 0)
    return dict(
        status=status,
        durable=surviving,
        attempted_total_rows_including_opening=attempted["rows"],
        attempted_natural=attempted["natural"],
        attempted_exposure=dict(attempted),
        uncovered_or_repeated_rows=attempted["rows"]
        - surviving.get("rows", 0)
        - surviving.get("opening/rows", 0),
        uncovered_or_repeated_updates=count - len(committed),
        uncovered_or_repeated_natural=attempted["natural"] - natural,
        natural_remaining=run["targets"] - natural,
        recent=metrics,
        release_checks=release_costs(path, recent.get("opening", ())),
        charged_seconds=charged,
        assessments=evaluation_costs(path, committed),
        charged_targets_per_second=natural / charged if charged else None,
        synchronized_text_targets_per_second=natural / seconds["text"] if seconds["text"] else None,
    )


def results(run, record):
    """Actual charge of a committed review, separate from synchronized decoder timing."""
    from .accounting import require_completed
    from .admission import stored_review
    from .protocol import gates

    context = record["binding"]
    ledger = require_completed(
        context["ledger"], "iii-final" if record["tier"] == "protected" else "iii-review"
    )
    cost = ledger["seconds"]
    summary = record["summary"]
    check = None
    if record["gate_protocol"]:
        previous = stored_review(run, context["previous"]) if context["previous"] else None
        check = gates(record, context["stage"], previous)
    return dict(
        report=record["identity"],
        settings=record["settings"],
        tier=record["tier"],
        checkpoint=context["checkpoint"],
        update=context["update"],
        summary=summary,
        scientific_predicates=check,
        rehearsal=record["rehearsal"],
        charged_seconds=cost,
        charged_per_presentation_including_language=cost / summary["presentations"],
    )


def evaluation_costs(path, committed):
    from .artifacts import check
    from .protocol import validate

    rows = [r for r in entries() if r["phase"] in ("iii-review", "iii-final")]
    health = []
    for file in (path / "periodic").glob("*.json"):
        rec = check(read_json(file))
        evidence = rec["review"]
        values = validate(evidence)
        if evidence["tier"] != "health" or evidence["gate_protocol"]:
            raise ValueError("unexpected periodic claim")
        if evidence["binding"]["chain"] in committed:
            health.append(
                (
                    rec["update"],
                    dict(
                        stage=rec["stage"],
                        update=rec["update"],
                        seconds=rec["seconds"],
                        language=values["language"],
                        actions=values["primary"]["actions"],
                        routing=values["by_condition"]["all/autonomous"]["call_recall"],
                        false_calls=values["by_condition"]["all/autonomous"]["false_calls"],
                        writer=values["by_condition"]["all/marker"]["writer"]["all"],
                    ),
                )
            )
    return dict(
        review_attempts=len(rows),
        charged_seconds=sum(r["seconds"] or 0 for r in rows),
        unsuccessful_or_open=sum(r["outcome"] != "completed" for r in rows),
        periodic_seconds_inside_training=sum(x[1]["seconds"] for x in health),
        periodic=[x[1] for x in sorted(health, key=lambda t: t[0])[-8:]],
    )


def release_costs(path, opening):
    """Summarize isolated probes and durable publication latency without prompts or tensors."""
    from .artifacts import check

    tests = []
    for file in sorted((path / "initial").glob("*.json")):
        rec = check(read_json(file))
        data = rec["proof"]
        tests.append(
            dict(
                ledger=rec["ledger"],
                groups=data["transforms"],
                dispatch=data["dispatch"],
                global_attention=data["global_attention"],
                rehearsal={d: row["rehearsal"] for d, row in data["calibration"].items()},
                kernels={
                    d: {stream: row[stream]["microbatches"] for stream in ("text", "event")}
                    for d, row in data["calibration"].items()
                },
            )
        )
    saves = [check(read_json(p))["seconds"] for p in (path / "publications").glob("*.json")]
    restores = [check(read_json(p))["seconds"] for p in path.glob("restore-*/*.json")]
    return dict(
        preflight=tests,
        median_save_seconds=statistics.median(saves) if saves else None,
        median_restore_seconds=statistics.median(restores) if restores else None,
        first_post_update_finite_seconds=next(
            (r["post_update_finite_seconds"] for r in opening if r["update"] == 1), None
        ),
    )
