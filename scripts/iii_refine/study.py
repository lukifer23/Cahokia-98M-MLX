"""One-use extension of the paired managed runner. No production write path."""

import argparse
import json
import sys
from pathlib import Path
from time import time

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import admit_time, budget, entries, exclusive, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, write_json, sha, root, space, sign
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.provenance import binding, clean_revision, lineage
from cahokia.iii.snapshots import rotation_growth
from scripts import iii_roles
from scripts.iii_pair import window
from scripts.iii_pair.__main__ import run
from scripts.iii_probe import study as previous
from scripts.iii_route.study import PARENT

VERSION = "iii-refine-v1"
FAILED = {
    402: "82a6a2327a277abb784f863d4c5dc9f27c57c6137474807d001d30d1f0927928",
    400: "3f2f7367c63490a44aacf93b908e53cecfe5d991ecde691cecad6a5f99c9f32c",
}
WINDOW = "506d0195eedefb6f1bcfdecb49c05202241dff40d2177dba5219d9897489cd66"
PHASE = {
    "diagnostic": previous.DIAG,
    "train": previous.TRAIN,
    "evaluate": previous.FINAL,
    "verify": previous.FINAL,
}
JOBS = {
    "fit-audit": ("diagnostic", 300, ()),
    "fit-replay": ("diagnostic", 1050, ("fit-audit",)),
    "fit-grammar": ("diagnostic", 300, ("fit-replay",)),
    "fit-context": ("train", 900, ("fit-grammar",)),
}


def home():
    p = artifact_home() / "iii" / VERSION
    if p.resolve() != p:
        raise ValueError("redirected study")
    return p


def endpoint_path(arm):
    if arm is not None:
        raise PermissionError("foundation only")
    return run_path()


def allocated():
    files = list(home().rglob("*"))
    if any(p.is_symlink() for p in files):
        raise ValueError("alias in study")
    return sum(p.stat().st_blocks * 512 for p in files)


def sources():
    return {
        **iii_roles.sources(),
        **{"iii_refine/" + f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
    }


def prior():
    rows = [r for r in entries() if r["id"] <= 398]
    sequence = previous.history(rows, iii_roles.JOBS)
    if len(sequence) != 10:
        raise ValueError("missing predecessor")
    for i in (5, 9):
        record, plan, data = sequence[i]
        meta = check(data["parameters"])
        path = previous.home() / "parameters" / plan["identity"]
        check(read_json(path / "manifest.json"), meta["identity"])
        if (
            meta["binding"] != data["binding"]
            or plan["state"] != PARENT
            or sha(path / "readouts.safetensors") != meta["sha"]
        ):
            raise ValueError("changed original fit")
    return {p["job"]: v for _, p, v in sequence}


def load(job):
    o = check(read_json(home() / "completed" / (job + ".json")))
    t = check(read_json(home() / "tickets" / f'{o["ledger"]}.json'))
    p = check(read_json(item(home() / "plans", t["decision"])), t["decision"])
    data = check(read_json(item(home() / "evidence", o["result"])), o["result"])
    row = require_completed(o["ledger"], p["phase"])
    w = check(read_json(home() / "restored" / f'{o["ledger"]}.json'))
    phase, seconds, deps = JOBS[job]
    if (
        p["study"] != VERSION
        or p["window"] != WINDOW
        or p["state"] != PARENT
        or p["updates"] != 0
        or p["job"] != job
        or p["destination"] != VERSION + "/" + job
        or p["binding"]["checkpoint"] != PARENT
        or p["phase"] != PHASE[phase]
        or p["category"] != phase
        or p["seconds"] != seconds
        or p["identity"] != o["decision"]
        or o["ledger"] != t["ledger"]
        or row["finish_utc"] != o["finished"]
        or row["seconds"] != o["seconds"]
        or not 0 <= o["seconds"] <= seconds
        or data["scope"] != p["scope"]
        or data["binding"] != dict(p["binding"], ledger=o["ledger"], decision=p["identity"])
        or w["state"] != PARENT
        or w["tensors"] != p["tensors"]
        or w["decision"] != o["decision"]
        or w["ledger"] != o["ledger"]
        or fingerprint(w["probe"]) != o["restore"]
        or o["restore"] != p["probe"]
    ):
        raise ValueError("unbound result")
    return o, p, data


def result(job):
    return load(job)[2]


def limits(w, spent, allocated_bytes, *, request=None, now=None):
    paid = dict(spent)
    if request:
        kind, seconds = request
        if seconds <= 0 or now + seconds + 30 >= w["deadline"]:
            raise TimeoutError("original window")
        paid[kind] += seconds
    if (
        allocated_bytes > 512 << 20
        or sum(paid.values()) > 18000
        or any(not 0 <= v <= w["caps"][k] for k, v in paid.items())
    ):
        raise PermissionError("refinement ceiling")
    return paid


def history(rows):
    w = check(read_json(home() / "window.json"), WINDOW)
    if budget([r for r in rows if r["id"] <= 398])["digest"] != w["budget"]:
        raise ValueError("changed base ledger")
    done = {}
    spent = {k: 0 for k in PHASE}
    for row in rows:
        if row["id"] <= 398:
            continue
        i = row["id"]
        ticket = check(read_json(home() / "tickets" / f"{i}.json"))
        plan = check(read_json(item(home() / "plans", ticket["decision"])), ticket["decision"])
        job = plan["job"]
        if row["outcome"] == "failed":
            # Only a reviewed, diagnostic-only failure may enter the new predecessor chain.
            witness = check(read_json(home() / "failed" / f"{i}.json"), FAILED[i])
            restored = check(read_json(home() / "restored" / f"{i}.json"))
            if (
                ticket["ledger"] != i
                or witness["decision"] != plan["identity"]
                or plan["prior"] != done
                or plan["category"] != "diagnostic"
                or row["phase"] != plan["phase"]
                or plan["budget"] != budget([r for r in rows if r["id"] < i])
                or plan["updates"]
                or plan["scope"]["training"]
                or plan["state"] != PARENT
                or restored["state"] != PARENT
                or restored["decision"] != plan["identity"]
                or restored["ledger"] != i
                or fingerprint(restored["probe"]) != plan["probe"]
                or restored["tensors"] != plan["tensors"]
                or row["finish_utc"] is None
                or not 0 < row["seconds"] <= plan["seconds"]
            ):
                raise ValueError("unreviewed experimental interruption")
            spent[plan["category"]] += row["seconds"]
            done[f"failed-{i}"] = witness["identity"]
            continue
        o, p, data = load(job)
        if (
            job in done
            or p != plan
            or o["ledger"] != i
            or p["budget"] != budget([r for r in rows if r["id"] < i])
            or p["prior"] != done
            or not set(JOBS[job][2]) <= done.keys()
        ):
            raise ValueError("duplicate or misordered job")
        spent[p["category"]] += o["seconds"]
        done[job] = o["identity"]
    limits(w, spent, allocated())
    return w, done, spent


def register(job, old):
    if job == "fit-audit":
        return dict(protocol="iii-autonomous-v2", training=0, reconstruct=2096)
    if job == "fit-replay":
        return dict(
            protocol="iii-autonomous-v2",
            training=0,
            reference=old["fit-auxiliary"]["parameters"]["identity"],
            roots=64,
            primary=2304,
            reviews=["native", "marker", "pool"],
            standard="development",
        )
    if job in ("fit-grammar", "fit-context"):
        from .panels import VERSION as protocol

        scope = dict(
            protocol=protocol,
            training=0,
            parent_material=old["fit-role-seal"]["panel"]["digest"],
            order=old["fit-seal"]["material"]["order"],
            inventory=result("fit-audit")["inventory"]["digest"],
            groups=[32, 64],
        )
        if job == "fit-context":
            _, p, d = load("fit-grammar")
            if p["revision"] != clean_revision() or p["scripts"] != sources():
                raise ValueError("unmatched release")
            scope.update(
                training=512,
                arms=["categorical", "normalized", "pool", "reach"],
                batch=96,
                seed=14927,
                labels=98304,
                panel=d["digest"],
                lr=0.002,
            )
        return scope
    raise ValueError("no registered scope")


def proposal(job):
    category, seconds, deps = JOBS[job]
    rows = entries()
    w, done, spent = history(rows)
    if job in done or not set(deps) <= done.keys():
        raise PermissionError("spent or missing dependency")
    rev = clean_revision()
    code = sources()
    cfg = Config.load()
    prod, parent = window.production(
        cfg, check(read_json(window.directory() / "window.json"), window.WINDOW)
    )
    if parent["identity"] != PARENT:
        raise ValueError("unexpected parent")
    corpus = Corpus(root("data", prod["data_name"]), prod["data"])
    if lineage(cfg, prod["data_name"], corpus, prod["targets"]) != prod:
        raise ValueError("changed data")
    old = prior()
    scope = register(job, old)
    reserve = rotation_growth(cfg, run_path() / "checkpoints", new_pin=True) + (512 << 20)
    space(reserve)
    phase = PHASE[category]
    current = admit_time(phase.removeprefix("iii-"), seconds)
    if current != budget(rows):
        raise ValueError("ledger moved")
    limits(w, spent, allocated() + (48 << 20), request=(category, seconds), now=time())
    p = sign(
        dict(
            job=job,
            window=WINDOW,
            deadline=w["deadline"],
            study=VERSION,
            revision=rev,
            scripts=code,
            state=PARENT,
            tensors=parent["tensors"],
            binding=binding(prod, parent),
            probe=fingerprint(parent["next"]),
            scope=scope,
            archive=fingerprint({k: v["identity"] for k, v in old.items()}),
            budget=current,
            phase=phase,
            category=category,
            seconds=seconds,
            updates=0,
            prior=done,
            reserve=reserve,
            destination=VERSION + "/" + job,
        )
    )
    return p, cfg, corpus, prod, parent, prod, parent, {}


def evaluate_choice(plan, model, corpus, engine, context, guard):
    old = prior()
    job = plan["job"]
    if job == "fit-audit":
        from .audit import audit

        data = audit(model.config, corpus.tokenizer, engine, old, guard)
    elif job == "fit-replay":
        from .replay import replay

        data = replay(model, corpus, engine, old, guard)
    elif job == "fit-grammar":
        from .panels import seal

        data = seal(
            model.config,
            corpus.tokenizer,
            engine,
            old["fit-seal"]["material"],
            result("fit-audit")["inventory"],
            guard,
        )
    elif job == "fit-context":
        from .context import run as fit_context

        data = fit_context(
            model,
            corpus.tokenizer,
            old["fit-seal"]["material"],
            result("fit-grammar"),
            plan["scope"],
            context,
            guard,
        )
    else:
        raise PermissionError("unregistered")
    guard()
    return sign(dict(data, scope=plan["scope"], binding=context))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    subs.add_parser("propose").add_argument("job", choices=JOBS)
    subs.add_parser("run").add_argument("--approve", required=True)
    subs.add_parser("results")
    a = cli.parse_args()
    with exclusive(run_path() / "run.lock"):
        if a.action == "propose":
            obj = proposal(a.job)[0]
            path = item(home() / "plans", obj["identity"])
            if not path.exists():
                write_json(path, obj)
            check(read_json(path), obj["identity"])
        elif a.action == "run":
            ticket = check(read_json(item(home() / "plans", a.approve)), a.approve)
            obj = run(a.approve, *proposal(ticket["job"]), study=sys.modules[__name__])
            load(ticket["job"])
        else:
            w, done, spent = history(entries())
            obj = dict(records=done, spent=spent, allocation=allocated(), budget=budget(entries()))
        print(json.dumps(obj, sort_keys=True, allow_nan=False))
