"""Read-only public replay and private reconstruction of Deliberation milestones."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from datetime import datetime
from itertools import product
import json
from math import isfinite
from statistics import median

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, SHA, sign
from cahokia.iii.config import fingerprint
from scripts.deliberation import custody as c, release, spec
from scripts import iii_deliberation_training as train
from scripts import iii_deliberation_review as review, iii_deliberation_migration as move

FIGURES = c.ROOT / "docs/figures"
WINDOW = "e5f13c1f2626eef2acaf8a6656dfa01b26a3b18c269768f933d07463e2000aee"
REVISION = "298bbff278a5c3d46d45ad2fb93d0d6529102e16"
SOURCE = "6bcda72d72419c0dcbe02d5f67992792c0db23b93eb02dae48b9cbc104b852e5"
MATERIAL = "80724b88c850d585042931f8e33371a5c3c5b94950b18516d181a2012e323c8d"
PANEL = "0e86537d5bc66dd6bf41120dce8b242bbe99f8cfeca1b07615d01539d56f477f"
BASELINE = "37a4e16de9d0ff2f0f5270227dc1e9cc75d929ba471ef4edd2cde422c1872b59"
PREPARATION = "266597601e82a2bcec7f48ee9fbb97051eb545b815cfa94a882954694004944e"
DOMAINS = set("educational encyclopedic science math python records dialogue".split())
TELEMETRY = "on_ac battery_percent cpu_speed_limit free_disk_gib memory_free_percent swap_used_mib thermal_warning"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def fields(t, names):
    return {k: t[k] for k in names.split()}


def numeric(t):
    """Only finite numeric counts and measurements from aggregate tables."""
    if isinstance(t, dict):
        return {k: numeric(v) for k, v in t.items()}
    require(type(t) in (int, float) and isfinite(t) and t >= 0, "invalid measurement")
    return t


def prior():
    record = check(read_json(FIGURES / "iii-binding-training.json"), BASELINE)
    require(
        record["checkpoint"] == spec.TRANSITION
        and record["lineage"] == spec.LINEAGE
        and record["budget"]["digest"] == spec.PREFIX
        and not record["fixed_endpoint_reached"]
        and record["disposition"] == "operator-transition",
        "wrong transition",
    )
    return record


@contextmanager
def idle():
    """Never take an observation or open a new scientific ticket."""
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        complete = entries()
        require(complete and all(r["finish_utc"] for r in complete), "unsettled account")
        # Later campaigns share the account. Deliberation ended on its verified row.
        rows = [r for r in complete if r["id"] <= 465]
        w = check(release.read_window(pinned=False), WINDOW)
        x = release.context(rows, w)
        require(not x.intent and not x.trail.pending and not x.trail.partial, "unresolved work")
        yield rows, w, x
        require(entries() == complete and release.read_window(pinned=False) == w, "changed evidence")


def closed(rows, i):
    """Reconcile the measurement, restore, approval, ledger and resources."""
    p = release.ticket(i)
    obj = release.evidence(i, p)
    rec = check(read_json(c.folder() / "receipts" / f"{i}.json"))
    row = next(r for r in rows if r["id"] == i)
    close = budget([r for r in rows if r["id"] <= i])
    require(
        p["budget"] == budget([r for r in rows if r["id"] < i])
        and p["window"] == WINDOW
        and row["outcome"] == "completed"
        and row["phase"] == p["phase"]
        and rec["result"] == obj["identity"]
        and rec["seconds"] == row["seconds"],
        "broken ledger",
    )
    summary = ticket_summary(p, obj, rec, row, close)
    if p["job"] in release.POST:
        restore = check(read_json(c.folder() / "restored" / f"{i}.json"), summary["restore"])
        summary["restore_seconds"] = restore["seconds"]
    return summary


def ticket_summary(p, obj, rec, row, close):
    i = row["id"]
    data = obj["data"]
    return dict(
        ledger=i,
        approval=p["identity"],
        source=p["revision"],
        code=p["source"],
        receipt=rec["identity"],
        result=obj["identity"],
        restore=data["restore"],
        before=p["budget"]["digest"],
        after=close["digest"],
        start=row["start_utc"],
        finish=row["finish_utc"],
        charged=rec["seconds"],
        storage=p["storage"]["reserved_ceiling"],
        job=p["job"],
        seconds=p["seconds"],
        reserve=p["reserve"],
        run=p["run"],
        origin=p["origin"],
        incoming=p["boundary"]["checkpoint"],
        schedule=p["schedule"],
        material=p["material"],
        research=p["research"],
        from_update=p["start"],
        to_update=p["end"],
        applied=data["applied"],
        durable=data["durable"],
        chain=data["chain"],
        checkpoint=data["checkpoint"],
        memory=numeric(fields(data["memory"], "active peak cache")),
        resources=fields(obj["resources"], TELEMETRY),
        device=fields(data["device"], "device mlx"),
    )


def verify_attempt(a, job, ledger):
    spec_job = release.JOBS[job]
    start, finish = [datetime.fromisoformat(a[k]).timestamp() for k in ("start", "finish")]
    mem = numeric(a["memory"])
    resources = a["resources"]
    require(
        a["job"] == job
        and a["ledger"] == ledger
        and a["source"] == REVISION
        and a["code"] == SOURCE
        and sign(
            dict(
                ledger=ledger,
                decision=a["approval"],
                result=a["result"],
                seconds=a["charged"],
                finished=a["finish"],
            )
        )["identity"]
        == a["receipt"]
        and 0 < a["charged"] <= a["seconds"] <= spec_job.cap
        and a["reserve"] == spec_job.reserve
        and spec.RECEIVED < start < finish <= spec.DEADLINE
        and start + a["seconds"] + a["reserve"] + 90 < spec.DEADLINE
        and a["from_update"] <= a["applied"] == a["durable"] <= a["to_update"]
        and all(
            SHA.fullmatch(a[k])
            for k in "approval receipt result restore before after run origin incoming chain checkpoint".split()
        )
        and a["device"] == {"device": "Apple M3 Pro", "mlx": "0.32.5"}
        and resources["on_ac"]
        and not resources["thermal_warning"]
        and resources["free_disk_gib"] >= 15
        and 0 < mem["peak"] <= 11 * 2**30
        and 41843545600 <= a["storage"] <= 52580963840,
        "invalid ticket",
    )
    if job in release.PRE:
        require(
            a["origin"] == a["incoming"] == a["checkpoint"] == spec.TRANSITION
            and a["chain"] == prior()["chain"]
            and a["run"] == spec.LINEAGE
            and a["from_update"] == a["to_update"] == spec.BASE,
            "transition moved",
        )
    if job in release.POST:
        train = public("training")
        end = train["proof"]
        verify_restore(a, end)
        require(
            a["from_update"] == a["applied"] == a["to_update"] == spec.END
            and a["run"] == train["run"]
            and a["origin"] == train["origin"]
            and a["incoming"] == a["checkpoint"]
            and a["chain"] == end["continuity"]
            and a["schedule"] == fingerprint([]),
            "unbound endpoint receipt",
        )
    if job == "prepare":
        require(
            a["material"] is None and a["research"] is None and a["schedule"] is None,
            "circular preparation",
        )
    else:
        require(
            a["material"] == MATERIAL and a["research"] == PANEL and SHA.fullmatch(a["schedule"]),
            "wrong work",
        )


def verify_restore(ticket, state):
    require(
        ticket["incoming"] == state["checkpoint"]
        and 0 < ticket["restore_seconds"] < ticket["charged"]
        and ticket["restore"]
        == sign(
            dict(
                ledger=ticket["ledger"],
                decision=ticket["approval"],
                run=ticket["run"],
                checkpoint=state["checkpoint"],
                tensors=state["tensors"],
                proof=state["next"],
                seconds=ticket["restore_seconds"],
            )
        )["identity"],
        "restore does not bind the exact previous tensors and next work",
    )


def material_record(window, prepared, attempt):
    w = check(window, WINDOW)
    s = prepared["summary"]
    corpus = s["corpus"]
    panel = prepared["research"]["seal"]
    require(
        fingerprint(prepared) == MATERIAL
        and fingerprint(panel) == PANEL
        and s["work"] == fingerprint(prepared["work"])
        and s["events"] == fingerprint(prepared["events"])
        and prepared["work"][0] == w["origin"]["proof"]["work"],
        "unverified material",
    )
    return sign(
        dict(
            version="deliberation-preparation-v1",
            window=w["identity"],
            receipt=w["receipt"]["identity"],
            revision=w["revision"],
            source=fingerprint(w["source"]),
            transition=BASELINE,
            parent=w["parent"],
            control=w["control"],
            reference=w["result"],
            order=w["source_order"],
            development=w["development"],
            evaluation=fingerprint(w["evaluation"]),
            start=w["start"],
            deadline=w["deadline"],
            limit=w["active"],
            maximum=w["maximum"],
            architecture=w["architecture"],
            qualification=w["qualification"],
            slices=w["slices"],
            rate=w["origin"]["rate"],
            incoming=fields(
                w["origin"], "checkpoint chain tensors update proof run prefix ledger rates"
            ),
            attempt=attempt,
            material=fingerprint(prepared),
            work=fields(
                s,
                "start end targets steps update order work natural added_targets carry events partial reserved research validation_seconds",
            ),
            changed=len(s["changed"]),
            positions=fingerprint(s["changed"]),
            pending=fields(
                s["source"],
                "batch carry continuation delivered family next_index pending remaining through verified_events world worlds_closed worlds_started",
            ),
            cells=numeric(
                fields(
                    s["cells"],
                    "addresses conditional echo executed families integrated records reduction route routing time",
                )
            ),
            counts=numeric(
                fields(s["counts"], "assistant calls fields places returns routing rows")
            ),
            corpus=dict(
                **fields(corpus, "train_index dev_index exact_repeats dev_overlap"),
                intervals=numeric(corpus["intervals"]),
                sample=numeric(corpus["sample"]),
                stream=numeric(corpus["stream"]),
            ),
            research=fields(
                panel, "space roots depth autonomous required prior manifest baselines retries"
            ),
        )
    )


def prepare(rows, w, x):
    require(x.history.done["prepare"] == 454, "unexpected preparation")
    return material_record(w, x.prepared, closed(rows, 454))


def verify_preparation(record):
    z = check(record)
    base = prior()
    a = z["attempt"]
    verify_attempt(a, "prepare", 454)
    require(
        z["version"] == "deliberation-preparation-v1"
        and z["window"] == WINDOW
        and z["receipt"] == c.RECEIPT
        and z["revision"] == REVISION
        and z["source"] == SOURCE
        and z["material"] == MATERIAL
        and z["transition"] == BASELINE
        and z["parent"] == base["parent"]
        and z["control"] == base["control"]
        and z["reference"] == release.old.RESULT
        and z["order"] == release.old.NATURAL
        and z["start"] == spec.RECEIVED
        and z["deadline"] == spec.DEADLINE
        and z["limit"] == spec.ACTIVE
        and z["maximum"] == 52580963840
        and z["architecture"] == spec.architecture()
        and z["qualification"] == release.COVER
        and z["slices"] == [62761, spec.END],
        "different release",
    )
    inc = z["incoming"]
    require(
        inc["checkpoint"] == spec.TRANSITION
        and inc["update"] == spec.BASE
        and inc["run"] == spec.LINEAGE
        and inc["prefix"] == a["before"] == spec.PREFIX
        and inc["ledger"] == 453
        and inc["proof"] == base["next"]
        and inc["tensors"] == base["tensors"]
        and inc["chain"] == base["chain"]
        and inc["rates"] == [0.007499999832361937, 0.0005000000237487257, 0.0005000000237487257],
        "incorrect incoming proof",
    )
    v = z["rate"]
    blocks = v["intervals"]
    require(
        [v[k] for k in ("block", "warm", "investigate", "stop", "consecutive")]
        == [400, 20, 0.95, 0.9, 2]
        and len(blocks) == 20
        and v["source"] == spec.TRANSITION
        and all(
            (s, e) == (41162 + j * 400, 41561 + j * 400) and 0 < speed < float("inf")
            for j, (s, e, speed) in enumerate(blocks)
        )
        and median(t[2] for t in blocks) == v["rate"] == 3166.89309673513,
        "reference altered",
    )
    p = z["pending"]
    require(
        [
            p[k]
            for k in "through verified_events worlds_started worlds_closed family world delivered pending next_index remaining".split()
        ]
        == [49161, 838, 637, 636, "conditional", 167, 1, 1, 2091, 0],
        "unresolved linked inputs",
    )
    m = z["work"]
    require(
        m["start"] == vars(spec.START)
        and m["end"] == vars(spec.FINAL)
        and m["update"] == spec.END
        and m["steps"] == spec.END - spec.BASE
        and z["changed"] == 2721
        and z["positions"] == fingerprint(list(range(49167, spec.END + 1, 10)))
        and m["added_targets"] == (m["steps"] - z["changed"]) * 4096 == 100298752
        and m["targets"] == spec.TARGETS
        and m["end"]["text_steps"] * 4096 == 283398144
        and (283398144 - 4096) * 10 < 3 * spec.TARGETS <= 283398144 * 10
        and m["validation_seconds"] == base["validation_seconds"],
        "exposure or clock differs",
    )
    panel = z["research"]
    require(
        m["research"] == fingerprint(panel) == PANEL
        and panel["roots"] == 192
        and panel["autonomous"] == 32 * 72 + 64 * 4 + 32 * (20 + 30 + 16) == 4672
        and panel["required"] == 32 * 24 + 64 * 2 + 32 * 16 == 1408
        and panel["depth"] == 3,
        "research identity",
    )
    n = numeric(z["counts"])
    cells = numeric(z["cells"])
    families = cells["families"]
    require(
        sum(families.values()) == n["rows"] == z["changed"] * 16 == 43536
        and sum(cells["echo"].values()) == families["echo"] == n["rows"] - n["routing"]
        and sum(cells["executed"].values()) == n["calls"] == 20066
        and sum(cells["routing"].values()) == n["routing"] == 38108
        and cells["routing"]["1/0"] + cells["routing"]["1/1"] == n["calls"]
        and cells["addresses"]["same"] > 0
        and cells["addresses"]["distinct_equal"] > 0
        and all(cells["executed"][k] >= 450 and cells["echo"][k] >= 1000 for k in ("5", "6")),
        "incorrect training denominators",
    )
    for family, size, copies in (
        ("records", 24, 226),
        ("route", 4, 676),
        ("time", 28, 97),
        ("conditional", 20, 136),
        ("integrated", 16, 169),
    ):
        require(
            sum(cells[family].values()) == families[family]
            and sum(n == copies for n in cells[family].values()) == size,
            "incomplete " + family,
        )
    for a, b, d in product(range(6), range(2), range(2)):
        require(
            cells["time"][f"{a}.{b}.{d}"] == 97
            and (a >= 5 or cells["conditional"][f"{a}.{b}.{d}"] == 136),
            "missing contrast",
        )
    require(
        families["reduction"] == sum(cells["reduction"].values()) == 340 * 8
        and cells["reduction"]["7"] == 64 * 8
        and cells["reduction"]["2"] == 123 * 6,
        "incomplete reduction rehearsal",
    )
    corpus = z["corpus"]
    require(
        corpus["exact_repeats"] == corpus["dev_overlap"] == 0
        and set(corpus["stream"]) == set(corpus["sample"]) == DOMAINS
        and sum(t["targets"] for t in corpus["stream"].values()) == spec.TARGETS
        and set(corpus["intervals"]) == {"before", "matched", "next", "remaining"},
        "index mismatch",
    )
    for k, by_source in corpus["intervals"].items():
        target = spec.TARGETS - 283398144 if k == "remaining" else m["added_targets"]
        require(
            set(by_source) == DOMAINS
            and sum(r["targets"] for r in by_source.values()) == target
            and all(
                r["targets"] >= r["documents"] >= r["groups"] > 0
                and r["max_document"] <= r["max_group"] <= r["top5"] <= r["targets"]
                for r in by_source.values()
            ),
            "incomplete natural window",
        )
    require(
        all(
            0 < v["n"] and v["repeated"] <= v["chunks"] and v["empty"] <= v["short"] <= v["n"]
            for v in corpus["sample"].values()
        ),
        "incorrect sample",
    )
    return check(z, PREPARATION)


def outcome(*args):
    from scripts.iii_deliberation_result import gather

    return gather(*args)


def verify_outcome(record):
    from scripts.iii_deliberation_result import verify

    return verify(record)


REPORTS = {
    "result": (outcome, verify_outcome),
    "preparation": (prepare, verify_preparation),
    "baseline": (review.baseline, review.verify_native),
    "migration": (move.migration, move.verify_migration),
    "qualification": (partial(train.training, through=release.COVER), train.verify_training),
    "segment": (partial(train.training, through=spec.BASE + 13600), train.verify_training),
    "training": (partial(train.training, through=spec.END), train.verify_training),
    "review": (partial(review.gather, job="review"), partial(review.verify_native, job="review")),
}


_digests = ContextVar("replay_digests", default=None)


@contextmanager
def replay():
    """Verify each public dependency once within a replay. Retain no records between calls."""
    if _digests.get() is not None:
        yield
        return
    token = _digests.set({})
    try:
        yield
    finally:
        _digests.reset(token)


@replay()
def public(name):
    # Reread each file even on reuse. Reject a changed, redirected or ambiguous input and
    # keep a caller's local edits from affecting other readers in the same reconstruction.
    checked = _digests.get()
    source = read_json(FIGURES / f"iii-deliberation-{name}.json")
    if name in checked:
        return check(source, checked[name])
    record = REPORTS[name][1](source)
    boundaries = {
        "qualification": release.COVER,
        "segment": spec.BASE + 13600,
        "training": spec.END,
    }
    if name in boundaries and record["through"] != boundaries[name]:
        raise ValueError("wrong milestone")
    checked[name] = record["identity"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=REPORTS)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    # Keep the command and all of its imported dependencies in the same replay.
    from scripts import iii_deliberation_report as core

    with core.replay():
        if args.private:
            build, verify = REPORTS[args.name]
            with idle() as snapshot:
                record = verify(build(*snapshot))
        else:
            record = core.public(args.name)
    print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
