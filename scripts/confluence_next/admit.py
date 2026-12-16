"""One new matched fork. Bind every job to the eligible physical and applied boundary."""

from pathlib import Path
from cahokia.iii.accounting import entries
from cahokia.iii.artifacts import check, read_json, sha, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, scope
from cahokia.iii.provenance import validate_run
from cahokia.iii.snapshots import head
from scripts.confluence import release, spec
from scripts.confluence_analysis import managed, reserves
from . import recovery, rehearsal, visible

VERSION = "confluence-repair-v2"
TRAIN = ("qualify-repair", "train-repair")
READ = ("review-repair", "verify-repair")
QUALIFIED = spec.BASE + 64
RESERVE = {
    "seal-repair": 8700,
    "qualify-repair": 8100,
    "train-repair": 3000,
    "review-repair": 780,
    "verify-repair": 90,
}


def folder():
    path = managed.home() / VERSION
    if path.resolve() != path:
        raise ValueError("redirected corrected candidate")
    return path


def policy():
    return sha(Path(__file__).resolve().parents[2] / "docs/iii/REPAIR.md")


def allocation(cfg):
    path = folder()
    return reserves.reserve(
        cfg,
        path / "checkpoints",
        new_pin=not (path / "pins" / "endpoint").exists(),
        allow_contingency=True,
    )


def scientific_sources(scripts):
    base = release.sources()
    chosen = {
        k: v
        for k, v in scripts.items()
        if k in base
        or k
        in {
            "confluence_next/" + f + ".py"
            for f in (
                "__init__",
                "identifiers",
                "material",
                "recipe",
                "rehearsal",
                "visible",
                "worker",
            )
        }
        or k
        in (
            "confluence_analysis/training.py",
            "confluence_analysis/material.py",
            "confluence_analysis/retention.py",
        )
    }
    if any(chosen.get(k) != v for k, v in base.items()):
        raise ValueError("changed original implementation")
    return chosen


def initialization(src):
    """Pin the two logical tensor trees of the original fork before any updates."""
    record = release.evidence("qualify")
    row = record["ledger"]
    proof = check(
        read_json(release.home() / "restored" / f"{row}.json"),
        "0bd0367b4b42e0210e08f1b76edfc4f8dd07cbc9d368b7bb9538b47634787caf",
    )
    if (
        proof["decision"] != record["decision"]
        or proof["checkpoint"] != src.state["identity"]
        or proof["migration"] != record["migration"]
        or proof["proof"] != src.state["next"]
    ):
        raise ValueError("changed original initialization")
    return dict(restore=proof["identity"], tensors=proof["tensors"])


def lineage(cfg, src, archive, seal):
    prior = managed.ticket(seal["ledger"])
    fixed = scientific_sources(prior["scripts"])
    if (
        prior["job"] != "seal-repair"
        or prior["config"] != cfg.identity
        or prior["references"]["parent"] != src.describe()
        or prior["selector"] != archive["identity"]
        or prior["protocol"] != policy()
        or prior["initialization"] != initialization(src)
        or fixed != scientific_sources(managed.sources())
        or seal["data"]["version"] != rehearsal.VERSION
        or seal["data"]["visible_version"] != visible.VERSION
    ):
        raise ValueError("changed sealed intervention")
    d = dict(src.run)
    origin = d.pop("identity")
    exp = dict(
        version=VERSION,
        origin=origin,
        parent=src.state["identity"],
        selector=archive["identity"],
        seal=seal["identity"],
        protocol=prior["protocol"],
        initialization=prior["initialization"],
        scripts=fixed,
        window=release.WINDOW,
    )
    run = sign(dict(d, config=cfg.identity, experiment=exp))
    return validate_run(cfg, run)


def attempts_after(seal, *, through=None):
    plans = {}
    allowed = set()
    for row in entries():
        i = row["id"]
        if i <= seal or (through is not None and i > through):
            continue
        plan = managed.ticket(i)
        if plan["job"] not in TRAIN:
            continue
        plans[i] = plan
        if row["outcome"] in (None, "interrupted", "failed"):
            allowed.add(i)
    return plans, allowed


def load_boundary(cfg, source, archive, done, *, through=None):
    seal = managed.evidence(done["seal-repair"])
    run = lineage(cfg, source, archive, seal)
    data = seal["data"]
    plans, allowed = attempts_after(seal["ledger"], through=through)
    trail = recovery.replay(
        folder(), cfg, run, source, data["work"], plans, allow_partial=allowed
    )
    return run, trail, data


def check_endpoint(trail, run, cfg, source, done):
    state = trail.state
    rec = managed.evidence(done["train-repair"])["data"]
    if (
        trail.pending
        or state["update"] != spec.END
        or state["identity"] != rec["checkpoint"]
        or rec["paused"]
        or state["chain"] != rec["chain"]
        or not (folder() / "pins" / "endpoint").is_dir()
        or state["parent"] == source.state["identity"]
        or run["identity"] != managed.ticket(done["train-repair"])["run"]
        or cfg.identity != run["config"]
    ):
        raise ValueError("unverified matched endpoint")


def parameters(name, src, corpus, archive, done):
    from .recipe import config

    if name not in RESERVE:
        raise ValueError("unregistered repair job")
    cfg = config()
    if (
        release.evidence("review")["decision_result"]["passed"]
        or "inspect-retention" not in done
    ):
        raise PermissionError("missing evidence for a correction")
    extra = dict(
        protocol=policy(),
        initialization=initialization(src),
        config=cfg.identity,
        parent=src.state["identity"],
        fork=VERSION,
        natural=release.evidence("seal")["natural"],
        schedule=[spec.BASE, QUALIFIED, spec.END],
        rates=[cfg.training.muon_lr, cfg.training.adam_lr],
        review_reserve=RESERVE[name],
    )
    if name == "seal-repair":
        if folder().exists():
            raise ValueError("new seal would replace an existing candidate")
        return extra, allocation(cfg)
    run, trail, data = load_boundary(cfg, src, archive, done)
    start = trail.progress.update
    if name == "qualify-repair":
        if not spec.BASE <= start <= QUALIFIED:
            raise PermissionError("changed qualification boundary")
        end = QUALIFIED
    else:
        q = managed.evidence(done["qualify-repair"])["data"]
        if (
            not QUALIFIED <= start <= spec.END
            or q["paused"]
            or q["applied"] != QUALIFIED
            or q["chain"] != trail.rows[63]["identity"]
            or not q["checks"]
            or not q["gradients"]
            or (
                start == QUALIFIED
                and not trail.pending
                and trail.state["identity"] != q["checkpoint"]
            )
        ):
            raise PermissionError("missing integrated qualification")
        end = spec.END
    if name in READ:
        check_endpoint(trail, run, cfg, src, done)
    if name == "train-repair":
        for i, p in attempts_after(done["seal-repair"])[0].items():
            if (
                p["job"] == name
                and (managed.home() / "receipts" / f"{i}.json").exists()
            ):
                if managed.evidence(i)["data"].get("reason") == "throughput-stop":
                    raise PermissionError(
                        "throughput stop needs an investigated transition"
                    )
    if data["natural"] != extra["natural"]:
        raise ValueError("new natural order")
    extra.update(
        run=run["identity"],
        boundary=trail.describe(),
        start=start,
        end=end,
        updates=end - start,
        material=run["experiment"]["seal"],
        schedule_digest=fingerprint(data["work"][start - spec.BASE : end - spec.BASE]),
        review=scope(cfg, corpus, Review()) if name in READ else None,
    )
    return extra, allocation(cfg)


def perform(plan, refs, corpus, engine, archive, done, i, limits, guard):
    from .recipe import config

    cfg = config()
    if (
        plan["protocol"] != policy()
        or cfg.identity != plan["config"]
        or plan["scripts"] != managed.sources()
    ):
        raise ValueError("changed repair recipe")
    if plan["job"] == "seal-repair":
        from .material import build

        return build(
            cfg,
            refs["parent"],
            corpus,
            engine,
            managed.evidence(done["audit"])["data"],
            managed.evidence(done["inspect-retention"])["data"],
            guard,
        )
    from .worker import perform as execute

    run, trail, material = load_boundary(
        cfg, refs["parent"], archive, done, through=i - 1
    )
    if plan["run"] != run["identity"] or trail.describe() != plan["boundary"]:
        raise ValueError("candidate changed after admission")
    return execute(
        plan,
        i,
        refs,
        corpus,
        engine,
        run,
        trail,
        material,
        archive,
        limits,
        guard,
        done,
        cfg,
    )


def status():
    progress = None
    path = folder()
    last = head(path / "checkpoints")
    if (path / "status.json").exists():
        progress = check(read_json(path / "status.json"))
        if managed.ticket(progress["ledger"])["identity"] != progress["decision"]:
            raise ValueError("unmatched repair status")
    published = None
    if last:
        state = check(read_json(last / "state.json"))
        published = {
            k: state[k] for k in ("identity", "update", "ledger", "reason", "chain")
        }
    return dict(worker=progress, published=published)
