"""Content-addressed, single-use windows. Planning never creates a model or runs MLX."""

from dataclasses import asdict

from .accounting import admit_time, entries, locked, require_completed
from .artifacts import root, read_json, write_json, check, sign, space, SHA
from .config import Config
from .corpus import Corpus, preparation
from .provenance import lineage, validate_run, binding, clean_revision
from .protocol import Review, gates, validate, scope, verify_scope
from .snapshots import head, rotation_growth
from .state import RUN, OPENING_LIMIT, verify_boundary

ACTIONS = ("qualify", "train", "review", "export", "final", "confirm")


def run_path():
    return root("runs", RUN)


def has_lineage(path):
    if (path / "lineage.json").exists():
        return True
    # A data build can create the shared lock before first admission.
    if any(p.name != "run.lock" for p in path.glob("*")):
        raise ValueError("orphaned III history without lineage")
    return False


def item(folder, digest):
    if not isinstance(digest, str) or not SHA.fullmatch(digest):
        raise ValueError("expected a SHA-256 receipt identity")
    return folder / (digest + ".json")


def check_preflight(proof, config):
    """Eager CPU measurements cannot stand in for the compiled Metal calibration."""
    from .config import DEPTHS

    if (
        proof["backend"] != "metal"
        or proof["compiled"] is not True
        or proof["bf16"] is not True
        or proof["configuration"] != config.identity
        or set(proof["calibration"]) != {str(d) for d in DEPTHS}
        or set(proof["tensors"]) != {"model", "optimizer"}
        or not all(SHA.fullmatch(v) for v in proof["tensors"].values())
    ):
        raise ValueError("missing compiled Metal preflight evidence")
    t = config.training
    for metrics in proof["calibration"].values():
        for stream, rows, n, length in (
            ("text", 1, t.text_targets // t.context, t.context),
            ("event", t.event_microbatch, t.event_rows // t.event_microbatch, t.event_length),
        ):
            profile = metrics[stream]["microbatches"]
            if (
                profile["compiled"] is not True
                or profile["stream"] != stream
                or [(b["rows"], b["length"]) for b in profile["times"]] != [(rows, length)] * n
            ):
                raise ValueError("nonproduction preflight geometry")


def calibration(config, run, state):
    """Every managed generation refers to one immutable, charged initial calibration."""
    digest = state["progress"]["calibration"]
    rec = check(read_json(item(run_path() / "initial", digest)), digest)
    proof = rec["proof"]
    check_preflight(proof, config)
    source = read_plan(rec["decision"])
    row = next((r for r in entries() if r["id"] == rec["ledger"]), None)
    if (
        not row
        or row["phase"] != "iii-qualify"
        or source["request"]["action"] != "qualify"
        or source["parent"] is not None
        or source["run"] != run
        or rec["ledger"] != source["budget"]["tail"] + 1
        or rec["ledger"] > state["ledger"]
        or rec["loss"] != state["progress"]["initial_loss"]
        or (state["update"] == 0 and state["tensors"] != proof["tensors"])
    ):
        raise ValueError("checkpoint and initial calibration disagree")
    return rec


def active_state(config, run):
    home = run_path()
    path = head(home / "checkpoints")
    if path is None:
        if any((home / "publications").glob("*.json")) or any(
            p.stat().st_size for p in (home / "steps").glob("*.jsonl")
        ):
            raise ValueError("missing recovery rolls for existing III work")
        return None
    state = read_json(path / "state.json")
    verify_boundary(config, run, state)
    calibration(config, run, state)
    return state


def stored_review(run, digest):
    record = check(read_json(item(root("reports", RUN), digest)), digest)
    validate(record)
    if record["binding"]["run"] != run["identity"]:
        raise ValueError("review belongs to another run")
    final = record["tier"] == "protected"
    kind = "final" if final else "review"
    row = require_completed(record["binding"]["ledger"], "iii-" + kind)
    terminal = check(read_json(item(run_path() / "outcomes", record["binding"]["decision"])))
    plan = read_plan(record["binding"]["decision"])
    if (
        terminal["ledger"] != row["id"]
        or terminal["result"] != digest
        or terminal["status"] != "complete"
        or terminal["decision"] != plan["identity"]
        or plan["request"]["action"] != kind
        or plan["run"] != run
        or plan["parent"] != record["binding"]["checkpoint"]
        or plan["request"]["review"] != record["settings"]
    ):
        raise ValueError("uncommitted evaluation evidence")
    if final:
        from .custody import verify_use, verify_final

        verify_use(run_path(), plan)
        verify_final(record, plan["scope"])
    else:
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


def opening_evidence(run, state):
    """Authenticate the measured opening test and the restore which preceded it."""
    source = read_plan(state["decision"])
    config = Config.parse(source["config"])
    progress = verify_boundary(config, run, state)
    calibration(config, run, state)
    if (
        source["run"] != run
        or source["request"]["action"] != "qualify"
        or state["reason"] != "qualified"
    ):
        raise ValueError("not a measured qualification boundary")
    proof = state["witness"]
    leg = proof["leg"]
    restore = check(
        read_json(item(run_path() / f"restore-{leg}", state["decision"])), proof["restore"]
    )
    if (
        state["ledger"] != source["budget"]["tail"] + 1 + leg
        or restore["ledger"] != state["ledger"]
        or restore["update"] != source["start_update"] + leg
        or not 1 <= restore["update"] < progress.opening
        or (not leg and restore["state"] != source["parent"])
        or progress.opening > source["start_update"] + source["request"]["updates"]
    ):
        raise ValueError("missing fresh-process opening evidence")
    if leg:
        require_completed(state["ledger"] - 1, "iii-qualify")
    return progress


def qualification_receipt(run, receipt=None):
    path = run_path()
    if receipt is None:
        receipt = read_json(path / "qualified.json")
    check(receipt)
    plan = read_plan(receipt["decision"])
    kind = plan["request"]["action"]
    if (
        plan["run"] != run
        or receipt["run"] != run["identity"]
        or receipt["passed"] is not True
        or kind not in ("qualify", "confirm")
    ):
        raise ValueError("no successful III qualification")
    require_completed(receipt["ledger"], "iii-" + kind)
    result = check(read_json(item(path / "outcomes", receipt["decision"])))
    if (
        result["status"] != "complete"
        or result["result"] != receipt["identity"]
        or result["ledger"] != receipt["ledger"]
        or result["decision"] != receipt["decision"]
        or result["applied"] != receipt["opening"]
    ):
        raise ValueError("incomplete qualification receipt")
    retained = read_json(path / "pins" / "opening" / "state.json")
    progress = opening_evidence(run, retained)
    restore = check(
        read_json(item(path / f'restore-{receipt["leg"]}', receipt["decision"])),
        receipt["restore"],
    )
    if (
        retained["identity"] != receipt["state"]
        or retained["witness"]["final"] != receipt["final"]
        or progress.initial_loss != receipt["initial"]
        or receipt["opening"] != progress.opening
        or restore["ledger"] != receipt["ledger"]
    ):
        raise ValueError("unsubstantiated qualification claim")
    if kind == "confirm":
        if (
            plan["parent"] != retained["identity"]
            or not plan["request"]["recover"]
            or plan["request"]["updates"] != 0
            or receipt["leg"] != 0
            or restore["state"] != plan["parent"]
            or restore["update"] != progress.opening
            or restore["tensors"] != retained["tensors"]
            or restore["probe"] != retained["next"]
        ):
            raise ValueError("confirmation changed the opening generation")
    elif (
        retained["decision"] != receipt["decision"]
        or retained["witness"]["restore"] != receipt["restore"]
    ):
        raise ValueError("original opening restore differs")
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
    reference=None,
    recover=False,
):
    path = run_path()
    from .custody import USE, commitment

    if (path / USE).exists() and action != "export":
        raise PermissionError("final decision already spent, this run is closed")
    if action != "final" and reference is not None:
        raise ValueError("unexpected protected reference")
    registered = has_lineage(path)
    if not registered:
        if action != "qualify" or not data or targets is None:
            raise ValueError("a new III lineage starts only by explicit qualification")
        corpus = Corpus(root("data", data))
        run = lineage(config, data, corpus, targets)
        state = None
    else:
        if data is not None or targets is not None:
            raise ValueError("the registered dataset and target budget are immutable")
        run = validate_run(config, read_json(path / "lineage.json"))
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
    if action == "confirm":
        if not recover or (path / "qualified.json").exists():
            raise PermissionError("only an interrupted opening publication can be confirmed")
        opening_evidence(run, state)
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
        if review["split"] == "protected":
            raise PermissionError("protected material requires a separate final decision")
    elif action == "final":
        qualification_receipt(run)
        if (
            not progress.qualified
            or progress.cursor.stage != 3
            or not progress.cursor.in_band(config, run["targets"])
            or not reference
            or review is not None
            and review != asdict(Review(split="protected"))
        ):
            raise PermissionError("protected release requires the completed final stage")
        current = stored_review(run, reference)
        prior = stored_review(run, progress.advances[-1]["review"])
        if (
            any(current["binding"][k] != v for k, v in binding(run, state).items())
            or not gates(current, 3, prior)["passed"]
        ):
            raise PermissionError("no passing science review of the final checkpoint")
        review = asdict(Review(split="protected"))
    elif review is not None:
        raise ValueError("unexpected evaluation settings")
    if action == "export":
        if not progress.qualified or not export or root("exports", export).exists():
            raise PermissionError("need an unused export name and qualified recovery")
        qualification_receipt(run)
    elif export is not None:
        raise ValueError("unexpected export name")
    budget = admit_time(action, seconds, recover=recover)
    if registered:
        corpus = Corpus(root("data", run["data_name"]), run["data"])
    approval = preparation(run["data_name"], corpus)
    if action in ("train", "qualify", "confirm"):
        additional = (
            rotation_growth(
                config,
                path / "checkpoints",
                new_pin=action == "qualify",
                pin_head=action == "confirm",
            )
            + updates * 8192
        )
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
        reference=reference,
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
                else commitment(corpus.spec, reference) if action == "final" else None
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
