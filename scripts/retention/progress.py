"""Read an immutable publication prefix without touching a running model or its rolls."""

import argparse
from collections import Counter
from itertools import islice
import json
from statistics import fmean
from math import isclose
from cahokia.iii.artifacts import check, read_json, sign, SHA
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.schedule import depth
from scripts.confluence_analysis import elementary_progress as native, training
from scripts.confluence_next import elementary, recovery, recipe
from scripts.iii_confluence_report import health_sample
from . import admission, book, custody as c, monitor, report
from .material import BASE, END, CHECKS
from .reproducibility import validate_opening, DIAGNOSTIC
from cahokia.iii.accounting import entries
from scripts.confluence_analysis import concentration, managed, standard
from . import curriculum

NAME = "iii-retention-progress"


def incoming(through):
    if not BASE + 64 <= through <= END:
        raise ValueError("choose an admitted durable treatment prefix")
    path = c.folder()
    approved = report.verify(read_json(report.FIGURES / (report.NAME + ".json")))
    seal = book.evidence(approved["ledger"])
    if seal["identity"] != approved["manifest"]:
        raise ValueError("different material")
    manifest = seal["data"]["schedule"]
    historical = managed.evidence(427)["data"]["material"]["work"][: END - BASE]
    if (
        fingerprint(historical) != approved["control"]
        or fingerprint(manifest) != approved["schedule"]
        or any(
            (a == b) != (j % 10 != 9)
            for j, (a, b) in enumerate(zip(historical, manifest["work"], strict=True))
        )
    ):
        raise ValueError("actual control and intended schedule differ outside treatment batches")
    run = check(read_json(path / "lineage.json"), approved["lineage"])
    origin = next((p for p in sorted((path / "publications").glob("*.json"))), None)
    if origin is None:
        raise ValueError("waiting for a durable publication")
    parent = check(read_json(origin))["parent"]
    links = [check(read_json(p)) for p in (path / "origins").glob("*/state.json")]
    (fork,) = [state for state in links if state["identity"] == parent]
    fi = fork["ledger"]
    refs = admission.inputs()
    ticket = book.ticket(fi)
    record = book.evidence(fi)["data"]
    proof = admission.check_restore(fi, ticket, record)
    if (
        fork != c.initial_state(refs, run, ticket, fi)
        or record["state"] != parent
        or proof["loaded"] != parent
        or proof["advanced"] != approved["inputs"]["first"]
        or ticket["manifest"] != approved["manifest"]
    ):
        raise ValueError("unmatched first stage")
    publications = native.publication_chain(path, dict(checkpoint=parent), through)
    return (
        refs,
        approved,
        manifest,
        publications,
        dict(parent=parent, fork=fi, review=record["review"], proof=proof["identity"]),
    )


def long_sample(observations):
    """Take the same single contrast per crossed root as monitor.long_panel."""
    result = []
    for group in observations:
        j = len(result)
        width = 5 + j % 2
        sign = "neg" if j % 4 < 2 else "pos"
        choices = [r for r in group if (r["width"], r["sign"]) == (width, sign)]
        if choices:
            result.append(choices[(j // 2) % len(choices)])
        if len(result) == 16:
            break
    if len(result) != 16:
        raise ValueError("missing long-result sample")
    return result


def long_counts(rows):
    result = {}
    for w in (5, 6):
        sub = [r for r in rows if r["width"] == w]
        counts = Counter()
        for r in sub:
            a, v = r["autonomous"], r["verified"]
            counts.update(
                n=1,
                negative=int(r["sign"] == "neg"),
                called=int(a["called"]),
                supported=int(a["supported"]),
                joint=int(a["joint"]),
                verified=int(v["exact"]),
                polarity=int(v["polarity"]),
                width=int(v["width"]),
                terminated=int(v["terminated"]),
            )
        result[str(w)] = dict(counts)
    return result


def temporal(roots):
    counts = Counter()
    for g in roots:
        if g["family"] not in ("time", "integrated"):
            continue
        rows = {r["member"]: r for r in g["rows"] if r["condition"] == "autonomous"}
        if g["family"] == "integrated":
            counts.update(integrated_missing_calls=int(rows["missing"]["called"]))
            continue
        present = [rows[k] for k in ("before", "equal", "after")]
        counts.update(
            n=1,
            constant=int(len({r["output"] for r in present}) == 1),
            boundary=int(present[0]["output"] != present[1]["output"]),
            transition=int(all(r["clean"] for r in present)),
            missing=int(rows["missing"]["clean"]),
        )
    return dict(counts)


def record_activity(roots):
    """Count current-value answers, operation selection and ordered addresses separately."""
    rows = []
    output = Counter()
    for g in roots:
        if g["family"] != "records":
            continue
        direct = {
            r["member"]: r
            for r in g["rows"]
            if r["condition"] == "autonomous" and not r["required"]
        }
        a, b = direct["base"], direct["edit"]
        output.update(
            n=1,
            changed=int(a["clean"]),
            other=int(b["clean"]),
            both=int(a["clean"] and b["clean"]),
            newest_twice=int(a["clean"] and a["output"] == b["output"]),
        )
        rows.extend(g["rows"])
    data = dict(output)
    for k in ("sum", "difference"):

        def selected(condition):
            return standard.section(
                [r for r in rows if r["member"] == k and r["condition"] == condition]
            )

        a = selected("autonomous")
        marker = selected("marker")
        data[k] = dict(
            called=a["calls"],
            opcode=a.get("opcode", 0),
            ordered=a.get("operands", 0),
            joint=a["supported_exact"],
            structurally_equivalent=sum(
                r["condition"] == "autonomous"
                and r["member"] == k
                and r["equivalent"] == "structural"
                and r["exact"]
                for r in rows
            ),
            marker=marker["supported_exact"],
            verified=selected("verified")["exact"],
        )
    return data


def sample(row, p, refs):
    if row["intermediate"]:
        v = monitor.validate_check(row, p["run"], p["evaluation"])
        r = v["review"]
        ref = managed.evidence(422)["data"]
        before = long_sample(ref["observations"])
        if ref["source"] != refs.source.describe() or any(
            any(a[k] != b[k] for k in ("op", "signs", "sign", "width", "order", "traits"))
            for a, b in zip(before, v["long"], strict=True)
        ):
            raise ValueError("unmatched long-result sample")
        extra = dict(
            long_results=v["summary"]["long_results"],
            tensors=v["unchanged"]["tensors"],
            long_widths=dict(corrected=long_counts(before), candidate=long_counts(v["long"])),
        )
    else:
        v = check(
            read_json(c.folder() / "periodic" / f'{row["ledger"]}-{row["update"]-1}.json'),
            row["health"],
        )
        r = v["review"]
        validate(r)
        verify_scope(r, p["evaluation"]["health"])
        extra = {}
    binding = dict(
        ledger=row["ledger"],
        update=row["update"] - 1,
        decision=p["identity"],
        run=p["run"],
        chain=row["previous"],
    )
    if r["binding"] != binding:
        raise ValueError("noncontiguous health evidence")
    groups = {}
    for arm, source in (
        ("corrected", refs.source.review),
        ("elementary", refs.control.review),
        ("candidate", r),
    ):
        base = health_sample(source, r)
        sample = {g["scenario"] for g in r["roots"]}
        subset = [g for g in source["roots"] if g["scenario"] in sample]
        from scripts.iii_refine.audit import population

        by_family = population(subset)["family"]
        families = {
            k: {
                field: v[field]
                for field in ("required", "called", "joint", "direct", "clean", "false")
            }
            for k, v in by_family.items()
        }
        groups[arm] = dict(
            base, families=families, clock=temporal(subset), records=record_activity(subset)
        )
    missed = [
        row
        for root in r["roots"]
        for row in root["rows"]
        if row["condition"] == "verified" and not row["exact"]
    ]
    errors = standard.numbers(missed).get("all", {})
    return dict(
        receipt=v["identity"], review=r["identity"], groups=groups, verified_misses=errors, **extra
    )


def collect(through):
    refs, approved, manifest, links, origin = incoming(through)
    chain = refs.source.state["chain"]
    rows = []
    attempts = []
    timed = []
    fixed = []
    ledger = {r["id"]: r for r in entries()}
    for i in range(origin["fork"] + 1, links[through]["ledger"] + 1):
        p = book.ticket(i)
        if p["job"] == "diagnose-cover":
            if book.evidence(i)["identity"] != DIAGNOSTIC or rows:
                raise ValueError("unmatched diagnosis")
            continue
        if (
            p["job"] not in book.TRAIN
            or p["run"] != approved["lineage"]
            or p["manifest"] != approved["manifest"]
            or p["start"] != BASE + len(rows)
            or p["boundary"]["continuity"] != chain
        ):
            raise ValueError("unlinked training approval")
        source = c.folder() / "steps" / f"{i}.jsonl"
        attempt = dict(
            ledger=i, decision=p["identity"], source=p["revision"], job=p["job"], start=p["start"]
        )
        attempts.append(attempt)
        if ledger[i]["outcome"] == "failed":
            failure = check(read_json(c.home() / "failed" / f"{i}.json"))
            if failure["ledger"] != i or failure["decision"] != p["identity"]:
                raise ValueError("failed row evidence")
            attempt["failure"] = failure["identity"]
            attempt["seconds"] = ledger[i]["seconds"]
        elif ledger[i]["outcome"] == "completed" and p["end"] <= through:
            d = book.evidence(i)
            data = d["data"]
            if data["applied"] <= through:
                attempt.update(
                    closed=data["applied"],
                    result=d["identity"],
                    seconds=ledger[i]["seconds"],
                    peak=data["memory"]["peak"],
                    device=data["device"],
                    replayed=data["replayed"],
                    saved_seconds=sum(t for _, t in data["saves"]),
                    health_seconds=sum(t for _, t in data["health"]),
                    interim_seconds=sum(t for _, t in data["checks"]),
                )
        if not source.exists():
            continue
        proof = check(read_json(c.home() / "restored" / f"{i}.json"))
        admission.check_restore(i, p, dict(restore=proof["identity"]))
        attempt["restored"] = proof["identity"]
        for row in islice(receipts(source, incomplete=True), through - BASE - len(rows)):
            j = len(rows)
            if (
                row["ledger"] != i
                or row["decision"] != p["identity"]
                or row["previous"] != chain
                or row["update"] != BASE + j + 1
                or row["work"] != manifest["work"][j]
                or row["lr_fraction"] != 1.0
                or bool(row["intermediate"]) != (j in CHECKS)
            ):
                raise ValueError("changed optimizer application")
            if j % 10 == 9:
                if (
                    row["stream"] != "event"
                    or fingerprint(row["exposure"]) != manifest["events"][j // 10]
                ):
                    raise ValueError("different treatment")
            elif row["stream"] != "text" or row["exposure"] != dict(natural=4096):
                raise ValueError("different natural application")
            if row["health"]:
                timed.append(sample(dict(row, intermediate=None), p, refs))
            if row["intermediate"]:
                fixed.append(sample(row, p, refs))
            chain = row["identity"]
            if row["update"] in links and links[row["update"]]["chain"] != chain:
                raise ValueError("incorrect checkpoint chain")
            rows.append(row)
    if len(rows) != through - BASE or chain != links[through]["chain"]:
        raise ValueError("incomplete prefix")
    return summarize(rows, approved, links, origin, attempts, timed, fixed, p["control_rate"])


def scientific(rows):
    first, *rest = list(islice(receipts(elementary.folder() / "steps" / "428.jsonl"), 10))
    old = [first, *rest]
    for j in range(9):
        recovery.verify_rebuilt(old[j], rows[j])
    if rows[9]["work"] == old[9]["work"]:
        raise ValueError("no intervention")
    row = rows[0]
    journal = validate_opening(row, book.ticket(row["ledger"]))
    data = book.evidence(434)["data"]
    repeat = data["checks"]
    failed = check(
        read_json(c.home() / "control-cover" / "433.json"), data["diagnostic"]["witness"]
    )
    before = check(failed["comparison"])
    exact = check(read_json(c.home() / "control-cover" / f'{row["ledger"]}.json'))["comparison"]
    if (
        {k: v for k, v in before.items() if k not in ("tensors", "identity")}
        != {k: v for k, v in exact.items() if k not in ("tensors", "identity")}
        or before["tensors"]["model"] != exact["tensors"]["model"]
        or before["tensors"]["optimizer"] == exact["tensors"]["optimizer"]
    ):
        raise ArithmeticError("unexpected control difference")
    return dict(
        control=journal["expected"],
        update=row["update"],
        work=row["work"],
        loss=row["loss"],
        gradient=row["gradient_norm"],
        first_changed=rows[9]["update"],
        original_event=old[9]["work"],
        new_event=rows[9]["work"],
        matching_natural=9,
        receipt=journal["identity"],
        diagnostic=DIAGNOSTIC,
        failed_projection=before["tensors"],
        diagnostic_seconds=read_json(c.home() / "receipts" / "434.json")["seconds"],
        projections=len(journal["observed"]),
        preview_seconds=journal["seconds"],
        projection=journal["observed"][-1],
        stages={
            str(r["update"]): r["opening_digests"] for r in rows[:10] if "opening_digests" in r
        },
        fixed_gradient_digests=len({d["digest"] for d in repeat}),
        embedding=[r["differences"]["embedding"] for r in repeat[1:]],
    )


def streams(rows):
    out = {}
    for s, gradient in training.gradients(rows).items():
        sub = [r for r in rows if r["stream"] == s]
        parts = [concentration.terms(r) for r in sub]
        times = {
            k: sum(r[k] for r in sub)
            for k in (
                "active_seconds",
                "preparation_seconds",
                "forward_backward_seconds",
                "reduction_seconds",
                "optimizer_seconds",
                "synchronized_seconds",
            )
        }
        cold = [r for r in sub if r["cold"]]
        out[s] = dict(
            gradient,
            times=times,
            mean_loss=fmean(r["loss"] for r in sub),
            objective={k: fmean(a[k] for a in parts) for k in parts[0]},
            cold=len(cold),
            cold_seconds=sum(r["synchronized_seconds"] for r in cold),
            depths=dict(Counter(str(r["depth"]) for r in sub)),
        )
    return out


def summarize(rows, approved, links, origin, attempts, timed, fixed, control):
    n = len(rows)
    block = elementary.BLOCK
    intervals = [
        native.interval(rows[j : j + block], control) for j in range(0, n - block + 1, block)
    ]
    counts = Counter()
    events = []
    text = []
    movements = []
    for row in rows:
        counts.update(row["exposure"])
        if row["stream"] == "text":
            text.append(row["work"])
        else:
            events.append(row["work"])
            if "movement" in row:
                movements.append(row["movement"])
    ratios = (
        {
            k: training.quant([m[k][0] / m[k][1] for m in movements if m[k][1] > 0])
            for k in movements[0]
            if all(m[k][1] > 0 for m in movements)
        }
        if movements
        else {}
    )
    t = streams(rows)
    sync = sum(r["times"]["synchronized_seconds"] for r in t.values())
    charged = sum(a["seconds"] for a in attempts) if all("seconds" in a for a in attempts) else None
    u = BASE + n
    return sign(
        c.wire(
            dict(
                version=NAME,
                material=approved["identity"],
                run=approved["lineage"],
                origin=origin,
                update=u,
                tail=n % block,
                complete=u == END,
                checkpoint=links[u]["state"],
                chain=rows[-1]["identity"],
                proof=scientific(rows),
                attempts=attempts,
                publications=list(links.values()),
                counts=dict(counts),
                natural=fingerprint(text),
                procedural=fingerprint(events),
                work=fingerprint([r["work"] for r in rows]),
                streams=t,
                movement=dict(observations=len(movements), relative=ratios),
                synchronized_seconds=sync,
                synchronized_rate=counts["natural"] / sync,
                charged=charged,
                charged_rate=counts["natural"] / charged if charged else None,
                timed=timed,
                intermediate=fixed,
                blocks=intervals,
            )
        )
    )


def check_health(x):
    """Require matched support and separate valid, supported and exact outcomes."""
    for series in ("timed", "intermediate"):
        reference = None
        previous = BASE
        for checkup in x[series]:
            arms = checkup["groups"]
            current = arms["candidate"]["update"]
            if not previous < current < x["update"] or not SHA.fullmatch(checkup["receipt"]):
                raise ValueError("unordered health check")
            previous = current
            support = {k: arms[k] for k in ("corrected", "elementary")}
            if reference is not None and support != reference:
                raise ValueError("unmatched historical health panel")
            reference = support
            base = arms["corrected"]
            for group in arms.values():
                v, f = group["counts"], group["families"]
                records = group["records"]
                totals = f["records"]
                if (
                    any(
                        not 0 <= records[k]["structurally_equivalent"] <= records[k]["joint"]
                        for k in ("sum", "difference")
                    )
                    or records["n"] != group["clock"]["n"]
                    or records["changed"] + records["other"] != totals["clean"]
                    or not max(0, totals["clean"] - records["n"])
                    <= records["both"]
                    <= min(records["other"], records["changed"])
                    or records["newest_twice"] + records["both"] > records["changed"]
                    or any(
                        records["sum"][k] + records["difference"][k] != totals[k]
                        for k in ("called", "joint")
                    )
                    or any(
                        not 0 <= records[k][s] <= records[k]["called"] <= records["n"]
                        for k in ("sum", "difference")
                        for s in ("opcode", "ordered", "joint")
                    )
                ):
                    raise ValueError("inconsistent record panel")
                returned = group["verified"]
                if (
                    len(f) != 12
                    or group["clock"]["n"] != (8 if series == "intermediate" else 1)
                    or group["clock"]["integrated_missing_calls"] != f["integrated"]["false"]
                    or not 0
                    <= group["clock"]["transition"]
                    <= group["clock"]["boundary"]
                    <= group["clock"]["n"] - group["clock"]["constant"]
                    or set(f) != set(base["families"])
                    or any(
                        f[k][q] != base["families"][k][q] for k in f for q in ("required", "direct")
                    )
                    or any(
                        sum(r[k] for r in f.values()) != v[k]
                        for k in ("direct", "clean", "false", "required", "called", "joint")
                    )
                    or not 0
                    <= v["joint"]
                    <= v["supported"]
                    <= v["valid"]
                    <= v["called"]
                    <= v["required"]
                    or v["valid"]
                    != sum(v[k] for k in ("supported", "accidental", "untested", "wrong_value"))
                    or v["clean"] + v["false"] + v["miss"] != v["direct"]
                    or group["temporal_false"] != f["time"]["false"]
                    or not 0 <= returned["exact"] <= returned["total"] == base["verified"]["total"]
                    or any(
                        r["groups"] != base["language"][d]["groups"]
                        or not 0 < r["bpb"] < float("inf")
                        for d, r in group["language"].items()
                    )
                ):
                    raise ValueError("inconsistent health counts")
            errors = checkup["verified_misses"]
            verdict = arms["candidate"]["verified"]
            failed = verdict["total"] - verdict["exact"]
            if errors.get("n", 0) != failed or (
                errors
                and (
                    not 0 <= errors["places"] <= errors["digits"]
                    or errors["exact"]
                    or any(
                        not 0 <= errors[k] <= failed
                        for k in ("sign", "length", "magnitude", "malformed", "terminated")
                    )
                )
            ):
                raise ValueError("unmatched numerical errors")
            if series == "intermediate":
                long = checkup["long_results"]
                for label in ("candidate", "corrected"):
                    widths = checkup["long_widths"][label]
                    if set(widths) != {"5", "6"} or any(
                        r["n"] != 8
                        or r["negative"] != 4
                        or not 0 <= r["joint"] <= r["supported"] <= r["called"] <= 8
                        or any(
                            not 0 <= r[k] <= 8
                            for k in ("verified", "width", "polarity", "terminated")
                        )
                        for r in widths.values()
                    ):
                        raise ValueError("incomplete long-result cells")
                if any(
                    long[k] != sum(r[k] for r in checkup["long_widths"]["candidate"].values())
                    for k in ("n", "joint", "verified")
                ):
                    raise ValueError("inconsistent numerical outcomes")
                if long["n"] != 16 or any(not 0 <= long[k] <= 16 for k in ("joint", "verified")):
                    raise ValueError("wrong long-result panel")


def verify(record):
    x = check(record)
    s = report.verify(read_json(report.FIGURES / (report.NAME + ".json")))
    n = x["update"] - BASE
    events = n // 10
    text = n - events
    if (
        x["version"] != NAME
        or not 64 <= n <= END - BASE
        or x["complete"] != (n == END - BASE)
        or x["material"] != s["identity"]
        or x["run"] != s["lineage"]
        or x["tail"] != n % 400
        or len(x["blocks"]) != n // 400
    ):
        raise ValueError("wrong experiment or exposure")
    if any(
        not SHA.fullmatch(x[k]) for k in ("checkpoint", "chain", "natural", "procedural", "work")
    ):
        raise ValueError("missing boundary digest")
    previous = x["origin"]["parent"]
    last = BASE
    for p in x["publications"]:
        if p["parent"] != previous or not last < p["update"] <= x["update"] or p["seconds"] <= 0:
            raise ValueError("unlinked publication")
        previous = p["state"]
        last = p["update"]
    if (
        last != x["update"]
        or x["checkpoint"] != previous
        or x["chain"] != p["chain"]
        or x["publications"][0]["update"] != BASE + 1
    ):
        raise ValueError("uncovered report")
    witness = x["proof"]
    if (
        witness["diagnostic"] != DIAGNOSTIC
        or witness["work"] != s["inputs"]["first"]["work"]
        or witness["matching_natural"] != 9
        or witness["first_changed"] != BASE + 10
        or witness["original_event"] == witness["new_event"]
        or witness["update"] != BASE + 1
        or witness["control"] != "6a995435aca9b3293198c8af95c9cfdb498c778ea50b20f59a24b0a0b525523a"
        or witness["projection"]["state"] != witness["control"]
        or witness["projection"]["tensors"] != witness["stages"][str(BASE + 1)]
        or witness["failed_projection"]["model"] != witness["projection"]["tensors"]["model"]
        or witness["failed_projection"]["optimizer"]
        == witness["projection"]["tensors"]["optimizer"]
        or not 1 <= witness["projections"] <= 128
    ):
        raise ValueError("inconsistent control agreement")
    v = x["counts"]
    if (
        v["natural"] != 4096 * text
        or v["rows"] != events * 16
        or v["routing"] + v["returns"] - v["calls"] != v["rows"]
        or sum(v.get("length/" + str(j), 0) for j in range(1, 7)) != v["returns"]
        or any(
            k != "natural" and not 0 <= z <= s["exposure"]["exposure"].get(k, 0)
            for k, z in v.items()
        )
    ):
        raise ValueError("mismatched supervision")
    if x["complete"] and (
        v != dict(s["exposure"]["exposure"], natural=46215168)
        or x["work"] != s["work"]
        or x["natural"] != s["natural"]
        or x["procedural"] != s["event_work"]
    ):
        raise ValueError("different executed schedule")
    cfg = recipe.config()
    delivered = Counter()
    for j in range(events):
        for family, _ in curriculum.placements(j):
            delivered[f"depth/{depth(cfg,1,'event',j)}/{family}"] += 4
    if delivered != Counter({k: z for k, z in v.items() if k.startswith("depth/")}):
        raise ValueError("different delivered curriculum")
    for stream, steps in (("text", text), ("event", events)):
        d = x["streams"][stream]
        if (
            d["n"] != steps
            or Counter(d["depths"]) != Counter(str(depth(cfg, 1, stream, j)) for j in range(steps))
            or not 0 <= d["clipped"] <= steps
            or not isclose(sum(d["objective"].values()), d["mean_loss"], rel_tol=2e-6)
            or not isclose(
                sum(q["mean_squared_share"] for q in d["components"].values()), 1.0, rel_tol=2e-5
            )
            or not 0 < d["times"]["synchronized_seconds"] <= d["times"]["active_seconds"]
        ):
            raise ValueError("invalid optimization evidence")
        fields = ("natural",) if stream == "text" else ("assistant", "routing", "fields", "places")
        if any(d["labels"][k] != v[k] for k in fields):
            raise ValueError("unmatched supervised labels")
    sync = sum(a["times"]["synchronized_seconds"] for a in x["streams"].values())
    if not isclose(sync, x["synchronized_seconds"]) or not isclose(
        v["natural"] / sync, x["synchronized_rate"]
    ):
        raise ValueError("inconsistent synchronized rate")
    if all("seconds" in a for a in x["attempts"]):
        charge = sum(a["seconds"] for a in x["attempts"])
        if x["charged"] != charge or not isclose(v["natural"] / charge, x["charged_rate"]):
            raise ValueError("unmatched charged attempts")
    elif x["charged"] is not None or x["charged_rate"] is not None or x["complete"]:
        raise ValueError("incomplete charges")
    for j, r in enumerate(x["blocks"]):
        if (
            r["start"] != BASE + 400 * j + 1
            or r["end"] != BASE + 400 * (j + 1)
            or r["streams"] != dict(text=360, event=40)
            or not isclose(r["rate"], 1474560 / r["synchronized_seconds"])
            or not isclose(r["relative"], r["rate"] / r["control"])
            or r["diagnostic"] != (r["relative"] <= 0.95)
            or r["slow"] != (r["relative"] <= 0.9)
        ):
            raise ValueError("invalid performance interval")
    if [m["groups"]["candidate"]["update"] - BASE for m in x["intermediate"]] != [
        k for k in CHECKS if k < n
    ]:
        raise ValueError("misplaced intermediate observation")
    check_health(x)
    return x


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--through", type=int)
    args = cli.parse_args()
    data = collect(args.through) if args.through else read_json(report.FIGURES / (NAME + ".json"))
    print(json.dumps(verify(data), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
