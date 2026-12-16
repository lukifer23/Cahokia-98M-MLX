"""Summarize a published elementary prefix from metadata, without loading a model."""

import argparse
from collections import Counter
import json
from math import isclose, isfinite
from statistics import fmean, median

from cahokia.iii.artifacts import check, read_json, sign, SHA
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.protocol import validate
from cahokia.iii.schedule import Cursor, FAMILIES
from scripts.iii_refine.audit import population
from cahokia.iii.snapshots import GENERATION
from scripts.confluence import release
from scripts.confluence_next import elementary as stage, recipe
from scripts.iii_confluence_report import health_sample
from . import concentration, managed, promotion, report, training
from .repair_result import aggregate


VERSION = "elementary-progress-v1"
ORIGIN = stage.BASE
WIDTH = stage.BLOCK


def publication_chain(path, source, through=None):
    previous = source["checkpoint"]
    last = ORIGIN
    result = {}
    for p in sorted((path / "publications").glob("*.json")):
        r = check(read_json(p))
        if not GENERATION.fullmatch(p.stem) or r["generation"] != p.stem:
            raise ValueError("bad publication name")
        u = int(p.stem[1:13])
        if through is not None and u > through:
            break
        if r["parent"] != previous or not last < u <= stage.END:
            raise ValueError("broken roll ancestry")
        result[u] = dict(
            update=u,
            **report.select(
                r, "identity", "parent", "state", "chain", "ledger", "seconds"
            ),
        )
        last = u
        previous = r["state"]
    if (through is not None and last != through) or not result:
        raise ValueError("select a published boundary")
    return result


def outcome(row):
    if not row["required"]:
        return "clean" if row["clean"] else "false" if row["called"] else "miss"
    if not row["called"]:
        return "declined"
    if not row["robust"]:
        return "unsupported"
    return "joint" if row["joint"] else "read_error"


def transitions(before, after):
    """Pair actual autonomous requests, preserving direct and required denominators."""
    if any(
        before[k] != after[k] for k in ("settings", "panel", "protocol", "documents_id")
    ):
        raise ValueError("changed paired scope")
    changes = Counter()
    for first, second in zip(before["roots"], after["roots"], strict=True):
        if any(
            first[k] != second[k] for k in ("family", "scenario", "index", "requests")
        ):
            raise ValueError("different paired scenarios")
        for u, v in zip(first["rows"], second["rows"], strict=True):
            if any(u[k] != v[k] for k in ("member", "condition", "required")):
                raise ValueError("unmatched requests")
            if v["condition"] == "autonomous":
                changes[outcome(u) + "/" + outcome(v)] += 1
    return dict(changes)


def verify_transitions(data, before, after):
    def counts(c):
        return dict(
            clean=c["clean"],
            false=c["false"],
            miss=c["miss"],
            declined=c["required"] - c["called"],
            unsupported=c["called"] - c["supported"],
            read_error=c["supported"] - c["joint"],
            joint=c["joint"],
        )

    rows = Counter()
    cols = Counter()
    direct = {"clean", "false", "miss"}
    for pair, n in data.items():
        a, b = pair.split("/")
        if (a in direct) != (b in direct) or type(n) is not int or n <= 0:
            raise ValueError("invalid autonomous transition")
        rows[a] += n
        cols[b] += n
    if rows != Counter(counts(before)) or cols != Counter(counts(after)):
        raise ValueError("transition margins differ from observed scores")


def measurement(path, base, ticket, row, previous=None):
    i = row["ledger"]
    u = row["update"] - 1
    d = check(read_json(path / "periodic" / f"{i}-{u}.json"), row["health"])
    expected = dict(
        ledger=i, decision=ticket["identity"], update=u, chain=row["previous"]
    )
    review = d["review"]
    validate(review)
    if (
        dict(review["binding"]) != dict(expected, run=ticket["run"])
        or any(d[k] != v for k, v in expected.items())
        or any(
            review[k] != base[k] for k in ("panel", "documents_id", "settings", "tier")
        )
    ):
        raise ValueError("unmatched elementary health observation")
    obs = dict(
        ledger=i,
        receipt=d["identity"],
        review=review["identity"],
        next_application=row["identity"],
        sample=health_sample(review, base),
        families={
            k: {
                t: c[t]
                for t in (
                    "direct",
                    "clean",
                    "false",
                    "required",
                    "called",
                    "joint",
                    "wrong_value",
                )
            }
            for k, c in population(review["roots"])["family"].items()
        },
    )
    if previous:
        owner = previous["ledger"]
        step = previous["sample"]["update"]
        old = check(
            read_json(path / "periodic" / f"{owner}-{step}.json"), previous["receipt"]
        )
        obs["from_previous"] = transitions(old["review"], review)
    return obs


def interval(rows, control):
    block = stage.block(rows, control)
    text = [r for r in rows if r["stream"] == "text"]
    events = [r for r in rows if r["stream"] == "event"]
    labels = Counter()
    for r in rows:
        labels.update(r["exposure"])
    gradients = training.gradients(rows)
    norm = {}
    for s, stats in gradients.items():
        norm[s] = dict(
            pre=stats["pre"]["median"],
            post=stats["post"]["median"],
            multiplier=stats["multiplier"]["median"],
            share={k: v["mean_squared_share"] for k, v in stats["components"].items()},
        )
    eligible = sum(bool(r["exposure"].get("calls")) for r in events)
    if any(
        not r["exposure"].get("calls")
        and any(r["gradient_groups"][k] for k in ("writer", "blend", "selector"))
        for r in events
    ):
        raise ValueError("writer gradient without a supervised call")
    losses = [concentration.terms(r) for r in events]
    active = {k: v["nonzero"] for k, v in gradients["event"]["components"].items()}
    measured = {
        field: sum(r[field] for r in rows)
        for field in (
            "preparation_seconds",
            "forward_backward_seconds",
            "optimizer_seconds",
            "reduction_seconds",
            "active_seconds",
        )
    }
    return dict(
        block,
        **measured,
        chain=rows[-1]["identity"],
        gradients=norm,
        event_nonzero=active,
        event_terms={k: fmean(r[k] for r in losses) for k in losses[0]},
        writer_batches=eligible,
        nll=sum(r["losses"]["natural"]["nll"] for r in text) / labels["natural"],
        event_loss=fmean(r["loss"] for r in events),
        median_event_loss=median(r["loss"] for r in events),
        counts=report.select(
            labels,
            "natural",
            "rows",
            "assistant",
            "routing",
            "calls",
            "returns",
            "fields",
            "places",
        ),
    )


def attempt(i, cert, work):
    p = managed.ticket(i)
    b = p["boundary"]
    proof = check(read_json(managed.home() / "restored" / f"{i}.json"))
    if (
        p["job"] != "train-elementary"
        or p["promotion"] != cert["result"]
        or p["acceptance"] != cert["acceptance"]
        or p["protocol"] != cert["protocol"]
        or p["run"] != cert["acceptance"]["source"]["lineage"]
        or p["schedule_digest"] != fingerprint(work[p["start"] - ORIGIN :])
        or p["end"] != stage.END
        or proof["ledger"] != i
        or proof["decision"] != p["identity"]
        or proof["run"] != p["run"]
        or proof["proof"] != b["next"]
        or proof["checkpoint"] != b["checkpoint"]
        or proof["tensors"] != b["tensors"]
        or proof["advanced"] != (cert["advanced"] if b["durable"] == ORIGIN else None)
    ):
        raise ValueError("changed elementary training attempt")
    return p, dict(
        ledger=i,
        revision=p["revision"],
        decision=p["identity"],
        restore=proof["identity"],
        initial=proof["checkpoint"],
        start=p["start"],
        cap=p["seconds"],
        storage=p["storage"],
    )


def collect(cert, through=None):
    path = stage.folder()
    a = cert["acceptance"]
    source = a["source"]
    cfg = recipe.config()
    base = check(read_json(release.branch() / "periodic" / "407-25351.json"))["review"]
    validate(base)
    p = managed.evidence(cert["ledger"])
    material = p["data"]["material"]
    work = material["work"]
    if (
        p["identity"] != cert["result"]
        or p["decision"] != cert["decision"]
        or fingerprint(work) != cert["schedule"]
        or fingerprint(material["events"]) != cert["events"]
        or base["panel"] != cert["panel"]
        or base["documents_id"] != cert["documents"]
    ):
        raise ValueError("unmatched promotion evidence")
    saves = publication_chain(path, source, through)
    end = max(saves)
    cursor = Cursor(**a["cursor"])
    previous = source["chain"]
    owner = {}
    health = []
    series = []
    pending = []
    applied = ORIGIN
    counts = Counter()
    for journal in sorted((path / "steps").glob("*.jsonl"), key=lambda p: int(p.stem)):
        if applied == end:
            break
        i = int(journal.stem)
        plan, auth = attempt(i, cert, work)
        if plan["start"] != applied or plan["boundary"]["continuity"] != previous:
            raise ValueError("wrong preceding journal")
        owner[i] = auth
        for r in receipts(journal, incomplete=True):
            stream, index, depth = cursor.next(cfg)
            if (
                r["ledger"] != i
                or r["decision"] != plan["identity"]
                or r["previous"] != previous
                or r["update"] != applied + 1
                or r["work"] != work[applied - ORIGIN]
                or r["stream"] != stream
                or r["depth"] != depth
                or not 0 < r["active_seconds"] < float("inf")
                or not isfinite(r["loss"])
                or (stream == "text" and r["exposure"] != {"natural": 4096})
                or (
                    stream == "event"
                    and fingerprint(r["exposure"]) != material["events"][index]
                )
            ):
                raise ValueError("changed elementary application")
            if r["health"]:
                health.append(
                    measurement(path, base, plan, r, health[-1] if health else None)
                )
            previous = r["identity"]
            applied += 1
            cursor = cursor.applied(cfg)
            if applied in saves and saves[applied]["chain"] != previous:
                raise ValueError("different journal at publication")
            counts.update(r["exposure"])
            pending.append(r)
            if len(pending) == WIDTH:
                series.append(interval(pending, a["control_rate"]))
                pending.clear()
            if applied == end:
                break
    if applied != end or set(v["ledger"] for v in saves.values()) - owner.keys():
        raise ValueError("publication not covered by applied training")
    return sign(
        dict(
            version=VERSION,
            run=source["lineage"],
            promotion=cert["result"],
            schedule=cert["schedule"],
            owners=list(owner.values()),
            publications=list(saves.values()),
            update=end,
            chain=previous,
            cursor=vars(cursor),
            counts=dict(counts),
            checks=health,
            blocks=series,
            tail=len(pending),
        )
    )


def verify(x, cert):
    check(x)
    a = cert["acceptance"]
    source = a["source"]
    cfg = recipe.config()
    n = x["update"] - ORIGIN
    expected = Cursor(**a["cursor"])
    events = n // 10
    text = n - events
    target = Cursor(
        stage=1,
        text_steps=expected.text_steps + text,
        event_steps=expected.event_steps + events,
        start_text=expected.start_text,
        start_event=expected.start_event,
    )
    c = x["counts"]
    if (
        x["version"] != VERSION
        or x["run"] != source["lineage"]
        or x["promotion"] != cert["result"]
        or x["schedule"] != cert["schedule"]
        or not 0 < n <= stage.STEPS
        or not x["owners"]
        or not x["publications"]
        or x["cursor"] != vars(target.validate(cfg))
        or x["tail"] != n % WIDTH
        or len(x["blocks"]) != n // WIDTH
        or c["natural"] != text * 4096
        or c.get("rows", 0) != events * 16
        or c.get("routing", 0) + c.get("returns", 0) - c.get("calls", 0) != events * 16
        or any(
            type(v) is not int or not 0 <= v <= cert["planned"]["exposure"].get(k, 0)
            for k, v in c.items()
        )
        or sum(v for k, v in c.items() if k.startswith("sign/")) != c.get("returns", 0)
        or sum(v for k, v in c.items() if k.startswith("depth/")) != 16 * events
    ):
        raise ValueError("inconsistent elementary progress")
    prev = cert["ledger"]
    owners = {}
    for owner in x["owners"]:
        i = owner["ledger"]
        if (
            i <= prev
            or owner["start"] < ORIGIN
            or owner["start"] >= x["update"]
            or not SHA.fullmatch(owner["restore"])
            or not SHA.fullmatch(owner["decision"])
            or (
                not owners
                and (
                    owner["start"] != ORIGIN or owner["initial"] != source["checkpoint"]
                )
            )
            or managed.duration("train-elementary", owner["cap"]) != owner["cap"]
        ):
            raise ValueError("invalid continuation owner")
        owners[i] = owner
        prev = i
    prev = ORIGIN
    prior = source["checkpoint"]
    observed = set()
    chains = {}
    for item in x["publications"]:
        u = item["update"]
        if (
            item["parent"] != prior
            or item["state"] in observed
            or any(not SHA.fullmatch(item[k]) for k in ("identity", "state", "chain"))
            or not prev < u <= x["update"]
            or item["ledger"] not in owners
            or not 0 < item["seconds"] < float("inf")
        ):
            raise ValueError("invalid elementary publication chain")
        observed.add(item["state"])
        chains[u] = item["chain"]
        prev = u
        prior = item["state"]
    if prev != x["update"] or chains[prev] != x["chain"]:
        raise ValueError("uncovered prefix")
    control = a["control_rate"]
    labels = Counter()
    for j, b in enumerate(x["blocks"], 1):
        cnt = b["counts"]
        rate = 360 * 4096 / b["synchronized_seconds"]
        if (
            b["start"] != ORIGIN + (j - 1) * WIDTH + 1
            or b["end"] != ORIGIN + j * WIDTH
            or not SHA.fullmatch(b["chain"])
            or b["chain"] != chains.get(b["end"], b["chain"])
            or b["streams"] != {"text": 360, "event": 40}
            or cnt["natural"] != 360 * 4096
            or cnt["rows"] != 40 * 16
            or cnt["routing"] + cnt["returns"] - cnt["calls"] != cnt["rows"]
            or not 0 <= b["clipped"]["event"] <= 40
            or not 0 <= b["clipped"]["text"] <= 360
            or set(b["gradients"]) != {"text", "event"}
            or any(
                not 0 < v["post"] <= min(1.0, v["pre"]) + 1e-6
                or not 0 < v["multiplier"] <= 1
                or v["pre"] >= float("inf")
                or set(v["share"]) != set(b["event_nonzero"])
                or min(v["share"].values()) < 0
                or not isclose(sum(v["share"].values()), 1, rel_tol=2e-5)
                for v in b["gradients"].values()
            )
            or not 0 <= b["writer_batches"] <= 40
            or any(
                b["event_nonzero"][k] > b["writer_batches"]
                for k in ("selector", "blend", "writer")
            )
            or any(not 0 <= v <= 40 for v in b["event_nonzero"].values())
            or set(b["event_terms"]) != {"reply", "routing", "fields", "places"}
            or not isclose(
                sum(b["event_terms"].values()),
                b["event_loss"],
                abs_tol=1e-6,
                rel_tol=2e-6,
            )
            or not 0 < b["synchronized_seconds"] <= b["active_seconds"] < float("inf")
            or any(
                not 0 <= b[k] < b["active_seconds"]
                for k in (
                    "preparation_seconds",
                    "forward_backward_seconds",
                    "optimizer_seconds",
                    "reduction_seconds",
                )
            )
            or not 0 < b["nll"] < float("inf")
            or not 0 < b["event_loss"] < float("inf")
            or not isclose(rate, b["rate"], rel_tol=1e-12)
            or b["control"] != control
            or not isclose(rate / control, b["relative"], rel_tol=1e-12)
            or b["diagnostic"] != (rate <= 0.95 * control)
            or b["slow"] != (rate <= 0.9 * control)
        ):
            raise ValueError("inconsistent elementary interval")
        labels.update(cnt)
    if any(v > c[k] or (not x["tail"] and v != c[k]) for k, v in labels.items()):
        raise ValueError("different block totals")
    prev = ORIGIN - 1
    for j, obs in enumerate(x["checks"]):
        if j:
            verify_transitions(
                obs["from_previous"],
                x["checks"][j - 1]["sample"]["counts"],
                obs["sample"]["counts"],
            )
        elif "from_previous" in obs:
            raise ValueError("no preceding scheduled observation")
        sample = obs["sample"]
        z = sample["counts"]
        fam = obs["families"]
        if (
            set(fam) != set(FAMILIES)
            or any(
                not (
                    0 <= v["clean"] + v["false"] <= v["direct"]
                    and 0
                    <= v["wrong_value"] + v["joint"]
                    <= v["called"]
                    <= v["required"]
                )
                or any(type(n) is not int or n < 0 for n in v.values())
                for v in fam.values()
            )
            or any(
                sum(v[k] for v in fam.values()) != z[k]
                for k in (
                    "direct",
                    "clean",
                    "false",
                    "required",
                    "called",
                    "joint",
                    "wrong_value",
                )
            )
            or fam["time"]["false"] != sample["temporal_false"]
        ):
            raise ValueError("changed health family totals")
        if (
            obs["ledger"] not in owners
            or not prev < sample["update"] < x["update"]
            or any(
                not SHA.fullmatch(obs[k])
                for k in ("receipt", "review", "next_application")
            )
            or z["clean"] + z["miss"] + z["false"] != z["direct"]
            or z["direct"] != 18
            or z["called"] + z["declined_wrong"] + z["declined_exact"] != z["required"]
            or z["required"] != 23
            or z["valid"]
            != z["supported"] + z["accidental"] + z["untested"] + z["wrong_value"]
            or not 0 <= z["joint"] <= z["supported"] <= z["valid"] <= z["called"] <= 23
            or not 0 <= sample["temporal_false"] <= min(4, z["false"])
            or not 0 <= sample["verified"]["exact"] <= sample["verified"]["total"] == 24
            or any(
                sample["language"][k]["groups"] != m
                or not 0 < sample["language"][k]["bpb"] < float("inf")
                for k, m in (("pooled", 14), ("python", 2))
            )
        ):
            raise ValueError("inconsistent elementary health")
        prev = sample["update"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--observed", action="store_true")
    cli.add_argument("--through", type=int)
    args = cli.parse_args()
    if args.through is not None and not args.observed:
        cli.error("select a private signed publication with --observed")
    cert = aggregate("promotion")
    promotion.verify(cert)
    x = (
        collect(cert, args.through)
        if args.observed
        else aggregate("elementary-progress")
    )
    verify(x, cert)
    print(
        json.dumps(
            x if args.observed else report.select(x, "update", "identity"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
