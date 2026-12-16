"""One-use successor decisions on the existing ledger and exclusive compute lock."""

import argparse
import json
from pathlib import Path
from time import time, monotonic
from cahokia.campaign import artifact_home, compute_session
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import entries, budget, admit_time, exclusive, locked, require_completed
from cahokia.iii.artifacts import read_json, check, sign, write_json, sha, space, root
from cahokia.iii.admission import item, run_path
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.provenance import clean_revision, lineage
from cahokia.iii.snapshots import head, inspect, rotation_growth
from cahokia.iii.limits import Limits
from scripts.iii_pair import window
from scripts.iii_refine import study as prior
from . import spec

WINDOW = "5b6bb2f780c8cc5848292cff925882e1362142eeb2fe296bd7d68b679d9b81ff"
PHASES = {
    "seal": "iii-audit",
    "qualify": "iii-qualify",
    "train": "iii-train",
    "resume": "iii-train",
    "review": "iii-confluence-review",
    "verify": "iii-confluence-verify",
}
CAPS = {"seal": 420, "qualify": 600, "train": 5100, "resume": 3300, "review": 2100, "verify": 480}


def home():
    path = artifact_home() / "iii" / spec.VERSION
    if path.resolve() != path:
        raise ValueError("redirected release")
    return path


def branch():
    return home() / "candidate"


def sources():
    return {
        **prior.sources(),
        **{"confluence/" + f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
    }


def measure(w, rows, now, request=0, reserve=0):
    if budget([r for r in rows if r["id"] <= w["tail"]])["digest"] != w["budget"]:
        raise ValueError("changed historical ledger")
    actual = budget(rows)
    release = [r for r in rows if r["id"] > w["tail"]]
    used = sum(r["seconds"] or 0.0 for r in release)
    pending = [r["id"] for r in release if r["finish_utc"] is None]
    if request and pending:
        raise PermissionError("unfinished release computation")
    if request and (
        request + used > min(w["charged"], 28800)
        or now < w["start"]
        or now + request + reserve >= w["deadline"]
        or request > actual["remaining_seconds"]
    ):
        raise TimeoutError("release allowance")
    return dict(
        campaign=actual,
        active=used,
        open_rows=pending,
        remaining=w["charged"] - used,
        elapsed_left=w["deadline"] - now,
    )


def status(w):
    # A saved training observation can outlive the process and subsequent reviews.
    result = measure(w, entries(), time())
    result["worker_lock_held"] = locked(run_path() / "run.lock")
    result["compute_lock_held"] = locked(artifact_home() / "compute.lock")
    if (home() / "status.json").exists():
        result["worker"] = check(read_json(home() / "status.json"))
    current = head(branch() / "checkpoints")
    if current:
        state = check(read_json(current / "state.json"))
        result["published"] = {k: state[k] for k in ("identity", "update", "ledger", "reason")}
    return result


def ticket(i):
    t = check(read_json(home() / "tickets" / f"{i}.json"))
    p = check(read_json(item(home() / "plans", t["decision"])), t["decision"])
    if (
        t["ledger"] != i
        or p["budget"]["tail"] != i - 1
        or p["window"] != WINDOW
        or p["parent"] != prior.PARENT
    ):
        raise ValueError("unmatched ticket")
    return p


def evidence(job):
    rec = check(read_json(home() / "completed" / (job + ".json")))
    i = rec["ledger"]
    plan = ticket(i)
    row = require_completed(i, PHASES[job])
    d = check(read_json(item(home() / "evidence", rec["result"])), rec["result"])
    if (
        plan["job"] != job
        or plan["identity"] != rec["decision"]
        or row["seconds"] != rec["seconds"]
        or d["decision"] != plan["identity"]
        or d["ledger"] != i
        or rec["seconds"] > plan["seconds"]
    ):
        raise ValueError("mismatched evidence")
    return d


def history(rows, w):
    done = {}
    for r in rows:
        i = r["id"]
        if i <= w["tail"]:
            continue
        p = ticket(i)
        if (
            p["prior"] != done
            or p["budget"] != budget([x for x in rows if x["id"] < i])
            or p["phase"] != r["phase"]
        ):
            raise ValueError("misordered history")
        if r["outcome"] != "completed":
            raise PermissionError("interrupted attempt requires reconciliation")
        d = evidence(p["job"])
        if d["ledger"] != i or p["job"] in done:
            raise ValueError("duplicate outcome")
        done[p["job"]] = d["identity"]
    return done


def production():
    return window.production(
        Config.load(), check(read_json(window.directory() / "window.json"), window.WINDOW)
    )


def roll(run):
    location = head(branch() / "checkpoints")
    if location is None:
        return None
    return inspect(location, spec.config(), run)


PAUSED = "b8ff51c9892a9e92689c34dae0c8d666c36494c900b1a85e3b66b46caa4e4ff4"


def resume_boundary(state, record, boundary):
    if (
        boundary != 407
        or record["ledger"] != 407
        or not record["paused"]
        or record["checkpoint"] != PAUSED
        or record["applied"] != 26344
        or state["identity"] != PAUSED
        or state["update"] != 26344
        or state["ledger"] != 407
        or state["reason"] != "bounded-stop"
        or state["next"]["schedule"] != ["text", 24134, 3]
    ):
        raise PermissionError("expected the reconciled 407 pause")


def lineage_sources(current):
    # Authenticate the original lineage independently from the new ticket's actual
    # supervisor source. The worker delta admits the resume verb only.
    old = ticket(407)
    if old["identity"] != "4a065163eb6a86e9299612fbfe4268e2ed433327846891fa8ea76cf1a10f5391":
        raise ValueError("unexpected training authority")
    expected = dict(old["scripts"])
    expected["confluence/worker.py"] = (
        "0384bcd8f27067450ecdf6b7e6057c621bfd76b47be8eb81a07df36672b4433e"
    )
    expected["confluence/release.py"] = sha(Path(__file__))
    if current != expected:
        raise ValueError("unexpected continuation source change")
    return old["scripts"]


def propose(job):
    w = check(read_json(home() / "window.json"), WINDOW)
    rows = entries()
    done = history(rows, w)
    if job in done or (job != "seal" and "seal" not in done):
        raise PermissionError("spent or missing release")
    seconds = CAPS[job]
    room = measure(w, rows, time(), seconds, 3000 if job in ("train", "qualify", "resume") else 90)
    phase = PHASES[job]
    if admit_time(phase.removeprefix("iii-"), seconds) != room["campaign"]:
        raise RuntimeError("campaign changed")
    prod, parent = production()
    cfg = spec.config()
    corpus = Corpus(root("data", prod["data_name"]), prod["data"])
    if lineage(Config.load(), prod["data_name"], corpus, prod["targets"]) != prod:
        raise ValueError("corpus or source drift")
    if prior.history([r for r in rows if r["id"] <= 404])[1] != w["prior"]:
        raise ValueError("old evidence changed")
    archive = prior.prior()["fit-auxiliary"]["parameters"]
    scripts = sources()
    revision = clean_revision()
    run = None
    state = parent
    end = spec.BASE
    if job != "seal":
        data = evidence("seal")
        fields = dict(prod)
        origin = fields.pop("identity")
        fields.update(
            config=cfg.identity,
            experiment=dict(
                version=spec.VERSION,
                origin=origin,
                parent=w["parent"],
                selector=archive["identity"],
                seal=data["identity"],
                scripts=lineage_sources(scripts) if "train" in done else scripts,
                window=WINDOW,
            ),
        )
        run = sign(fields)
        if (branch() / "lineage.json").exists():
            check(read_json(branch() / "lineage.json"), run["identity"])
        state = roll(run) or parent
        if job == "qualify":
            if state != parent:
                raise ValueError("no qualification rewind")
            end = spec.BASE + 64
        elif job == "train":
            if (
                "qualify" not in done
                or state["identity"] != evidence("qualify")["checkpoint"]
                or state["update"] != spec.BASE + 64
            ):
                raise PermissionError("unqualified or changed model")
            end = spec.END
        elif job == "resume":
            from scripts.iii_pair.worker import verify_rolls
            from .worker import replay

            resume_boundary(state, evidence("train"), room["campaign"]["tail"])
            verify_rolls(branch(), cfg, run, state)
            replay(prod, parent, run, state, data)
            end = spec.END
        elif job in ("review", "verify"):
            if (
                "resume" not in done
                or state["identity"] != evidence("resume")["checkpoint"]
                or state["update"] != spec.END
            ):
                raise PermissionError("missing endpoint")
            end = spec.END
        else:
            raise ValueError("undefined phase")
    reserve = (
        rotation_growth(Config.load(), run_path() / "checkpoints", new_pin=True)
        + rotation_growth(
            cfg, branch() / "checkpoints", new_pin=not (branch() / "pins" / "endpoint").exists()
        )
        + (96 << 20)
    )
    space(reserve)
    from cahokia.iii.protocol import Review, scope

    review = scope(cfg, corpus, Review()) if job == "review" else None
    plan = sign(
        dict(
            review=review,
            window=WINDOW,
            job=job,
            revision=revision,
            scripts=scripts,
            parent=w["parent"],
            selector=archive["identity"],
            budget=room["campaign"],
            prior=done,
            phase=phase,
            seconds=seconds,
            deadline=w["deadline"],
            reserve=reserve,
            config=cfg.identity,
            run=run["identity"] if run else None,
            state=state["identity"],
            tensors=state["tensors"],
            start=state["update"],
            end=end,
            updates=end - state["update"],
            destination=spec.VERSION + "/candidate",
            data=prod["data"],
            tokenizer=prod["tokenizer"],
        )
    )
    return plan, corpus, prod, parent, run, state, archive


def execute(identity):
    proposed = check(read_json(item(home() / "plans", identity)), identity)
    job = proposed["job"]
    plan, corpus, prod, parent, run, state, archive = propose(job)
    if plan != proposed:
        raise ValueError("stale decision")
    handle = {}
    with compute_session(plan["phase"], receipt=handle) as available:
        i = handle["ledger_row_id"]
        if i != plan["budget"]["tail"] + 1 or available < plan["seconds"]:
            raise RuntimeError("unexpected ledger")
        write_json(home() / "tickets" / f"{i}.json", sign(dict(decision=identity, ledger=i)))
        limits = Limits(monotonic() + plan["seconds"])

        def guard(margin=20):
            if time() + margin >= plan["deadline"]:
                raise TimeoutError("elapsed deadline")
            if job == "seal":
                return limits.check(margin=margin)
            from cahokia.iii.device import check_memory

            return check_memory(limits, margin)

        try:
            engine = DecimalEngine()
            if job == "seal":
                from .seal import build

                data = build(corpus, engine, guard)
            else:
                from .worker import perform

                data = perform(
                    plan, i, corpus, engine, prod, parent, run, state, archive, limits, guard
                )
            if (
                sources() != plan["scripts"]
                or clean_revision() != plan["revision"]
                or production() != (prod, parent)
            ):
                raise ValueError("bound source or production changed")
            result = sign(dict(data, decision=identity, ledger=i, resources=limits.last_reading))
            write_json(item(home() / "evidence", result["identity"]), result)
            guard(2)
        except BaseException as exc:
            write_json(
                home() / "failed" / f"{i}.json",
                sign(dict(decision=identity, error=type(exc).__name__, detail=str(exc))),
            )
            raise
    entry = require_completed(i, plan["phase"])
    receipt = sign(
        dict(
            decision=identity,
            ledger=i,
            result=result["identity"],
            seconds=entry["seconds"],
            finished=entry["finish_utc"],
        )
    )
    write_json(home() / "completed" / (job + ".json"), receipt)
    evidence(job)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("propose").add_argument("job", choices=CAPS)
    commands.add_parser("run").add_argument("--approve", required=True)
    commands.add_parser("status")
    args = parser.parse_args()
    if args.action == "status":
        result = status(check(read_json(home() / "window.json"), WINDOW))
    else:
        with exclusive(run_path() / "run.lock"):
            if args.action == "propose":
                result = propose(args.job)[0]
                path = item(home() / "plans", result["identity"])
                if not path.exists():
                    write_json(path, result)
                check(read_json(path), result["identity"])
            else:
                result = execute(args.approve)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
