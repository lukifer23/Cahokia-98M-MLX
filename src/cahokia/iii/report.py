"""CPU-only progress reports. Distinguish attempted, durable and replayed exposure."""

from collections import defaultdict, deque
import statistics

from .accounting import entries, budget
from .admission import active_state, calibration, has_lineage, run_path
from .artifacts import read_json, root, space
from .corpus import Corpus
from .manager import show, receipts, verify_chain, history
from .provenance import validate_run
from .snapshots import head, inspect, GENERATION


def capacity(config, additional_input=0, build_peak=0, evidence=0):
    """Read-only sizing before a first lineage. No reservation, download or approval."""
    from .snapshots import rotation_growth
    from .state import OPENING_LIMIT

    path = run_path()
    if has_lineage(path):
        raise ValueError("this lineage already exists, inspect its rolls instead")
    if any(type(n) is not int or n < 0 for n in (additional_input, build_peak, evidence)):
        raise ValueError("nonnegative additional byte counts required")
    info = space()
    available = (
        min(
            info["project_cap_bytes"] - info["project_allocated_bytes"],
            info["available_bytes"] - info["free_space_floor_bytes"],
        )
        - info["additional_peak_bytes"]
    )
    rolls = rotation_growth(config, path / "checkpoints", new_pin=True)
    opening = rolls + OPENING_LIMIT * 8192
    after = available - opening - additional_input - build_peak - evidence
    return dict(
        storage=info,
        available_after_reserves=available,
        model_and_optimizer=config.model.summary()["state_bytes"],
        two_rolls_and_retained_opening=rolls,
        opening_journal=opening - rolls,
        additional_input=additional_input,
        build_peak=build_peak,
        subsequent_evidence=evidence,
        unallocated_after_projection=after,
        fits=after >= 0,
    )


def inventory(config):
    path = run_path()
    status = show()
    if status["worker_lock_held"] or status["compute_lock_held"]:
        raise RuntimeError("full inspection requires released compute")
    if not has_lineage(path):
        return dict(run=None, data=None, verified={}, latest=None, storage=space())
    run = validate_run(config, read_json(path / "lineage.json"))
    data = Corpus(root("data", run["data_name"]), run["data"])
    latest = head(path / "checkpoints")
    if latest is None:
        active_state(config, run)  # Reject lost history even before the first surviving roll.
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
                calibration(config, run, state)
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
    if not has_lineage(path):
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
    ledger = entries()
    charged = sum(
        (r["seconds"] or 0.0) for r in ledger if r["phase"] in ("iii-qualify", "iii-train")
    )
    assessments = evaluation_costs(path, committed, run, ledger)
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
        assessments=assessments,
        projection=projection(
            run["targets"],
            natural,
            state["progress"]["cursor"]["stage"] if state else 0,
            ledger,
            assessments["closed_by_protocol"],
        ),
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


def projection(total, natural, stage, ledger, protocols):
    """One full qualifying review per remaining stage. Never scale up a health check."""
    from .protocol import Review

    limits = budget(ledger)
    remaining = total - natural
    if not 0 <= natural <= total or stage not in range(4):
        raise ValueError("invalid review projection inputs")
    active = sum(row["seconds"] or 0 for row in ledger if row["phase"] == "iii-train")
    # Training time includes in-loop health, recovery, pauses and failed windows.
    rate = natural / active if natural and active else None
    cost = protocols.get(Review().identity)
    reviews = 4 - stage
    training = remaining / rate if rate else None
    if not remaining:
        training = 0.0
    science = reviews * cost["median_seconds"] if cost else None
    combined = training + science if training is not None and science is not None else None
    return dict(
        active_training_seconds=active,
        durable_targets_per_train_second=rate,
        remaining_targets=remaining,
        train_seconds=training,
        standard_science_reviews=reviews,
        science_seconds=science,
        total_seconds=combined,
        remaining_broad_after_projection=(
            limits["broad_remaining_seconds"] - training if training is not None else None
        ),
        remaining_other_after_reviews=(
            limits["other_remaining_seconds"] - science if science is not None else None
        ),
        remaining_campaign_after_projection=(
            limits["remaining_seconds"] - combined if combined is not None else None
        ),
    )


def closed_reviews(path, run, rows):
    """Only a committed review with an exact completed ledger row can price that protocol."""
    from .admission import stored_review
    from .artifacts import check

    successful = {
        r["id"]: r for r in rows if r["outcome"] == "completed" and r["finish_utc"] is not None
    }
    accepted = set()
    charges = defaultdict(list)
    settings = {}
    for file in (path / "outcomes").glob("*.json"):
        decision = check(read_json(file))
        i = decision["ledger"]
        if i not in successful or decision["status"] != "complete":
            continue
        record = stored_review(run, decision["result"])
        if (
            i in accepted
            or record["binding"]["ledger"] != i
            or decision["decision"] != file.stem
            or file.stem != record["binding"]["decision"]
        ):
            raise ValueError("reused or mismatched review ledger row")
        accepted.add(i)
        protocol = record["protocol"]
        charges[protocol].append(successful[i]["seconds"])
        settings[protocol] = record["settings"]
    by_protocol = {
        k: dict(
            settings=settings[k],
            completed=len(v),
            median_seconds=statistics.median(v),
            min_seconds=min(v),
            max_seconds=max(v),
        )
        for k, v in charges.items()
    }
    return by_protocol, len(rows) - len(accepted)


def evaluation_costs(path, committed, run, ledger):
    from .artifacts import check
    from .protocol import validate

    rows = [r for r in ledger if r["phase"] in ("iii-review", "iii-final")]
    costs, uncommitted = closed_reviews(path, run, rows)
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
        unsuccessful_or_open=uncommitted,
        closed_by_protocol=costs,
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
