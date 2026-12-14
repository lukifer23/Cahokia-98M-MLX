"""Content-addressed, single-use windows. Planning never creates a model or runs MLX."""

from dataclasses import asdict

from .accounting import admit_time, locked, require_completed
from .artifacts import root, read_json, write_json, check, sign, space, SHA
from .config import Config
from .corpus import Corpus, preparation
from .provenance import lineage, validate_run, binding, clean_revision
from .protocol import Review, gates, validate, scope, verify_scope
from .snapshots import head
from .state import RUN, OPENING_LIMIT, verify_boundary

ACTIONS = ("qualify", "train", "review", "export")


def run_path():
    return root("runs", RUN)


def item(folder, digest):
    if not isinstance(digest, str) or not SHA.fullmatch(digest):
        raise ValueError("expected a SHA-256 receipt identity")
    return folder / (digest + ".json")


def active_state(config, run):
    path = head(run_path() / "checkpoints")
    if path is None:
        return None
    state = read_json(path / "state.json")
    verify_boundary(config, run, state)
    return state


def stored_review(run, digest):
    record = check(read_json(item(root("reports", RUN), digest)), digest)
    validate(record)
    if record["binding"]["run"] != run["identity"]:
        raise ValueError("review belongs to another run")
    row = require_completed(record["binding"]["ledger"], "iii-review")
    terminal = check(read_json(item(run_path() / "outcomes", record["binding"]["decision"])))
    plan = read_plan(record["binding"]["decision"])
    if (
        terminal["ledger"] != row["id"]
        or terminal["result"] != digest
        or terminal["status"] != "complete"
        or terminal["decision"] != plan["identity"]
        or plan["request"]["action"] != "review"
        or plan["run"] != run
        or plan["parent"] != record["binding"]["checkpoint"]
        or plan["request"]["review"] != record["settings"]
    ):
        raise ValueError("uncommitted evaluation evidence")
    verify_scope(record, plan["scope"])
    return record


def advance(config, run, state, digest):
    progress = verify_boundary(config, run, state)
    record = stored_review(run, digest)
    if any(record["binding"][k] != v for k, v in binding(run, state).items()):
        raise ValueError("review is not of the current parent")
    previous = stored_review(run, progress.advances[-1]["review"]) if progress.advances else None
    decision = gates(record, progress.cursor.stage, previous)
    if not decision["eligible"]:
        raise PermissionError("scientific stage predicates failed")
    return progress.advance(config, run["targets"], digest)


def qualification_receipt(run):
    receipt = check(read_json(run_path() / "qualified.json"))
    if receipt["run"] != run["identity"] or not receipt["passed"]:
        raise ValueError("no successful III qualification")
    require_completed(receipt["ledger"], "iii-qualify")
    result = check(read_json(item(run_path() / "outcomes", receipt["decision"])))
    if (
        result["status"] != "complete"
        or result["result"] != receipt["identity"]
        or result["ledger"] != receipt["ledger"]
        or result["decision"] != receipt["decision"]
    ):
        raise ValueError("incomplete qualification receipt")
    plan = read_plan(receipt["decision"])
    settings = Config.parse(plan["config"])
    retained = read_json(run_path() / "pins" / "opening" / "state.json")
    progress = verify_boundary(settings, run, retained)
    restore = check(
        read_json(item(run_path() / f'restore-{receipt["leg"]}', receipt["decision"])),
        receipt["restore"],
    )
    if (
        not progress.qualified
        or progress.update != progress.opening
        or retained["identity"] != receipt["state"]
        or retained["decision"] != receipt["decision"]
        or plan["request"]["action"] != "qualify"
        or plan["run"] != run
        or progress.initial_loss != receipt["initial"]
        or receipt["initial"] <= 0
        or receipt["opening"] != progress.opening
        or progress.opening < 4
        or not 0 <= receipt["final"] <= min(1.0, 0.2 * receipt["initial"])
        or restore["ledger"] != receipt["ledger"]
        or not 1 <= restore["update"] < progress.opening
    ):
        raise ValueError("unsubstantiated qualification claim")
    return receipt


def authorize_shape(action, seconds, updates, *, opening=0):
    if (
        action not in ACTIONS
        or type(seconds) is not int
        or seconds <= 0
        or type(updates) is not int
    ):
        raise ValueError("unknown action or unbounded window")
    if action == "qualify":
        if (
            type(opening) is not int
            or opening < 0
            or not (max(1, 2 - opening) <= updates <= OPENING_LIMIT - opening)
        ):
            raise ValueError("qualification needs a restore leg within the opening limit")
    elif action == "train":
        if updates < 1:
            raise ValueError("training requires an update limit")
    elif updates != 0:
        raise ValueError("read-only operations forbid updates")


def proposal(
    config,
    action,
    seconds,
    updates=0,
    *,
    data=None,
    targets=None,
    review=None,
    promotion=None,
    export=None,
    recover=False,
):
    path = run_path()
    spec = path / "lineage.json"
    if not spec.exists():
        if action != "qualify" or not data or targets is None:
            raise ValueError("a new III lineage starts only by explicit qualification")
        if (path / "checkpoints").exists():
            raise ValueError("orphaned history")
        corpus = Corpus(root("data", data))
        run = lineage(config, data, corpus, targets)
        state = None
    else:
        if data is not None or targets is not None:
            raise ValueError("the registered dataset and target budget are immutable")
        run = validate_run(config, read_json(spec))
        state = active_state(config, run)
        if state is None and (action != "qualify" or not recover):
            raise ValueError("prior admission without a generation needs explicit investigation")

    last = read_json(path / "status.json") if (path / "status.json").exists() else None
    unclean = bool(last and last["state"] not in ("complete", "paused", "limited"))
    if unclean and not recover:
        raise ValueError("acknowledge the interrupted attempt and any lost work")
    if type(recover) is not bool:
        raise ValueError("invalid recovery decision")
    progress = verify_boundary(config, run, state) if state else None
    authorize_shape(action, seconds, updates, opening=progress.opening if progress else 0)
    if action == "qualify":
        if (progress and progress.qualified) or (path / "qualified.json").exists():
            raise PermissionError("cannot repeat a completed qualification")
    elif not progress:
        raise ValueError("missing checkpoint parent")
    if action == "train":
        if not progress.qualified:
            raise PermissionError("trained recovery has not qualified")
        qualification_receipt(run)
        if promotion is not None:
            progress = advance(config, run, state, promotion)
        if progress.scheduled(config, run["targets"]) is None:
            raise PermissionError(
                "stage exhausted, a passing review and a new decision are required"
            )
    elif promotion is not None:
        raise ValueError("only training can bind a promotion")
    if action == "review":
        review = asdict(Review(**(review or {})))
    elif review is not None:
        raise ValueError("unexpected evaluation settings")
    if action == "export":
        if not progress.qualified or not export or root("exports", export).exists():
            raise PermissionError("need an unused export name and qualified recovery")
        qualification_receipt(run)
    elif export is not None:
        raise ValueError("unexpected export name")
    budget = admit_time(action, seconds, recover=recover)
    if spec.exists():
        corpus = Corpus(root("data", run["data_name"]), run["data"])
    approval = preparation(run["data_name"], corpus)
    unit = config.model.summary()["state_bytes"] + 2**20
    # Keep both rolls and a first milestone, even after subsequent rotation.
    if action in ("train", "qualify"):
        additional = (max(0, 2 - len(list((path / "checkpoints").glob("u*-*")))) + 1) * unit
        additional += updates * 8192
    elif action == "export":
        additional = config.model.summary()["parameters"] * 4 + 16 * 1024**2
    else:
        additional = 64 * 1024**2
    space(additional)
    args = dict(
        action=action,
        seconds=seconds,
        updates=updates,
        data=data,
        targets=targets,
        review=review,
        promotion=promotion,
        export=export,
        recover=recover,
    )
    return sign(
        dict(
            version="iii-window-v1",
            preparation=approval,
            scope=(
                scope(config, corpus, Review(**review), parent=(path, state, run))
                if action == "review"
                else None
            ),
            request=args,
            run=run,
            revision=clean_revision(),
            config=asdict(config),
            budget=budget,
            growth=additional,
            parent=state["identity"] if state else None,
            start_update=progress.update if progress else 0,
            prior=last["decision"] if last else None,
            prior_applied=last.get("applied") if last else None,
        )
    )


def register(config, *args, **kwargs):
    if locked(run_path() / "run.lock"):
        raise RuntimeError("worker still active")
    plan = proposal(config, *args, **kwargs)
    dest = item(root("decisions", RUN), plan["identity"])
    if dest.exists():
        check(read_json(dest), plan["identity"])
    else:
        write_json(dest, plan)
    return dict(
        approval_required=plan["identity"],
        request=plan["request"],
        lineage=plan["run"]["identity"],
        source=plan["revision"],
        budget=plan["budget"],
        growth=plan["growth"],
        scope=plan["scope"],
        parent=plan["parent"],
        durable_update=plan["start_update"],
        last_applied=plan["prior_applied"],
    )


def read_plan(digest):
    return check(read_json(item(root("decisions", RUN), digest)), digest)


def revalidate(plan):
    check(plan)
    config = Config.parse(plan["config"])
    current = proposal(config, **plan["request"])
    if current["identity"] != plan["identity"]:
        raise ValueError("stale approval, changed ledger, checkpoint, config or source")
    return config
