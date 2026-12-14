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
        charged_seconds=charged,
        charged_targets_per_second=natural / charged if charged else None,
        synchronized_text_targets_per_second=natural / seconds["text"] if seconds["text"] else None,
    )
