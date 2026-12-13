"""Aggregate completed II.2 observations. No reply text, case details or token ids leave the receipt."""

import argparse
import hashlib
import json
import math
import time
import runpy
import sqlite3
import subprocess
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median

from cahokia.campaign import artifact_home, compute_session, previous_phase_seconds
from cahokia.eval.ii_readout_panel import FROZEN, PIN, PRIMARY, VERSION
from cahokia.eval.temporal import summarize

HERE = Path(__file__).resolve().parent


def receipt(db, state, mode, number):
    row = db.execute("SELECT pid,start_utc,finish_utc,seconds FROM compute WHERE id=? "
                     "AND outcome='completed' AND phase='ii22-diagnostic'", (number,)).fetchone()
    if not row or not row[2]:
        raise ValueError("expected a completed readout observation")
    pid, start, end, duration = row
    records = []
    for path in (artifact_home()/"runs/ii-reviews").glob(f"*-{pid}.jsonl"):
        with path.open() as f:
            if json.loads(next(f)).get("readout_session", {}).get("ledger_row_id") == number:
                records.append(path)
    path, = records
    data = path.read_bytes()
    session, h, protocol, *body, last = [json.loads(line) for line in data.splitlines()]
    source = h["evaluation_source"]
    parent = json.loads((artifact_home()/"milestones/cahokia-ii/ii-2h/state.json").read_bytes())
    if (session["mode"] != mode or h["tokenizer"] != parent["tokenizer_sha256"]
            or h["mlx"] != parent["mlx"] or h["targets"] != state["targets_seen"]
            or h["delta_sha256"] != parent["sources"]["model/delta.py"]
            or session["readout_session"]["ledger_phase"] != "ii22-diagnostic" or session["readout_session"]["ledger_start_utc"] != start
            or h["checkpoint"] != PIN or h["state"] != state["state_digest"] or h["pin"] != "ii-2h"
            or h["source"] != state["source_commit"] or h["dirty"] or h["update"] != 76804
            or h["representation"] != "ii-decimal-place-v1" or protocol["protocol"] != FROZEN
            or not last["unchanged"] or not start <= h["utc"] <= last["utc"] <= end
            or h["review_sha256"] != hashlib.sha256(subprocess.check_output(
                ["git", "show", source+":scripts/ii-review.py"])).hexdigest()):
        raise ValueError("unverified readout")
    meta = dict(ledger=number, seconds=duration, source=source, protocol=protocol,
                sha256=hashlib.sha256(data).hexdigest(), **{k: h[k] for k in (
                    "tokenizer", "state", "checkpoint", "mlx", "representation", "review_sha256")})
    if mode != "cache":
        peak = body.pop()["peak_bytes"]
        if peak > 11*1024**3:
            raise ValueError("peak exceeded")
        meta["peak"] = peak
    return meta, [x["readout"] for x in body]


def metrics(records):
    fields = ("terminated", "exact", "foil_exact", "integer", "sign", "magnitude", "length", "short", "long",
              "target_top")
    values = dict(n=len(records), **{key: sum(r[key] for r in records) for key in fields})
    values["stops"] = Counter(r["stop"] for r in records)
    values["rank_median"] = median(r["rank"] for r in records)
    values["p_first"] = mean(r["prob"][0] for r in records)
    values["p_end"] = mean(r["prob"][-1] for r in records)
    values["median_greedy_ms"] = 1000*median(r["seconds"] for r in records)
    values["nll"] = mean(r["nll"] for r in records)
    values["margin"] = mean(r["margin"] for r in records)
    values["places"] = [dict(right=sum(r["places"][i] for r in records if len(r["places"])>i),
                             n=sum(len(r["places"])>i for r in records))
                        for i in range(max(len(r["places"]) for r in records))]
    for key in ("negative", "positive"):
        group = [r for r in records if bool(r["negative"]) == (key == "negative")]
        if group:
            values[key] = dict(n=len(group), sign=sum(r["sign"] for r in group),
                               first=mean(r["prob"][0] for r in group))
    steps = defaultdict(list)
    for r in records:
        if (not all(0 < p <= 1 for p in r["prob"]) or
                abs(math.fsum(math.log(p) for p in r["prob"])+r["nll"]) > 1e-4):
            raise ValueError("target probabilities disagree with sequence NLL")
        if len(r["prob"]) != len(r["stop_p"]):
            raise ValueError("missing stop probability")
        for i, p in enumerate(r["prob"][:-1]):
            tag = "minus" if r["negative"] and not i else f"number_{i-int(r['negative'])}"
            steps[tag].append((p, r["stop_p"][i]))
    values["prefixes"] = {k: dict(n=len(g), correct=mean(p for p, _ in g), end=mean(e for _, e in g))
                          for k,g in steps.items()}
    values["greedy_end"] = [dict(n=len(g), mean=mean(g)) for i in range(max(len(r["turns"]) for r in records))
                            if (g := [r["turns"][i] for r in records if len(r["turns"]) > i])]
    if "cache_relative" in records[0]:
        errors = [x for r in records for x in r["cache_relative"]]
        values["cache"] = dict(n=len(errors), maximum=max(errors), median=median(errors),
                               disagreements=sum(r["cache_flips"] for r in records))
    return values


def paired(rows, arm):
    roots = defaultdict(list)
    changed = corrected = damaged = 0
    for sample in rows:
        a, b = sample["rows"][arm+"/true"], sample["rows"][arm+"/swap"]
        changed += (a["reply"],a["stop"]) != (b["reply"],b["stop"])
        corrected += a["exact"] and not b["exact"]
        damaged += b["exact"] and not a["exact"]
        roots[sample["root"]].append(dict(discrimination=a["margin"]-b["margin"],
                                          switch=int(a["exact"] and b["foil_exact"])))
        first = math.log(a["prob"][0]/b["prob"][0])
        roots[sample["root"]][-1].update(first_logp=first, later_logp=b["nll"]-a["nll"]-first)
    units = [{k:mean(d[k] for d in g) for k in g[0]} for g in roots.values()]
    return dict(changed=changed, corrected=corrected, damaged=damaged, ci95=summarize(units,seed=VERSION))


def difference(rows):
    roots = defaultdict(list)
    for item in rows:
        r = item["rows"]
        a, b = r["A1/true"], r["A4/true"]
        changes = {k: b[k]-a[k] for k in ("sign","exact","magnitude","terminated","length","margin","nll")}
        changes["place_fraction"] = mean(b["places"])-mean(a["places"])
        changes["discrimination"] = changes["margin"]-r["A4/swap"]["margin"]+r["A1/swap"]["margin"]
        roots[item["root"]].append(changes)
    units = [{k: mean(d[k] for d in g) for k in g[0]} for g in roots.values()]
    return dict(improved_roots=sum(d["exact"]>0 for d in units), worse_roots=sum(d["exact"]<0 for d in units),
                constants=[k for k in units[0] if len({d[k] for d in units}) == 1],
                ci95=summarize(units, seed=VERSION))


def collect(rows):
    samples = defaultdict(list)
    expected = []
    for root in range(32):
        for group in (*PRIMARY, "reserved", "boundary", *(("zero",) if root%4==0 else ())):
            expected.extend((root, group, d) for d in ((2,1,3) if group=="novel" else (2,)))
    for item, key in zip(rows, expected, strict=True):
        if tuple(item[k] for k in ("root","group","depth")) != key:
            raise ValueError("changed condition order")
        root, group, depth = key
        samples[f"{group}/{depth}"].append(item)
        if depth == 2 and group in PRIMARY:
            samples["primary/2"].append(dict(item,rows={k:v for k,v in item["rows"].items() if k.startswith("A")}))
    result = {}
    for name, group in samples.items():
        cells = {}
        required = {f"{arm}/{suffix}" for arm in (("A1",) if not name.endswith("/2") else ("A0","A1","A4"))
                    for suffix in ("true","swap","trace")}
        if name == "novel/2":
            required.update(("B/native","B/swap","B/copy","B/missing","B/zero"))
        if any(set(r["rows"]) != required for r in group):
            raise ValueError("missing or extra condition")
        for key in group[0]["rows"]:
            records = [d["rows"][key] for d in group]
            if key.endswith("/trace"):
                cells[key] = {k: mean(r[k] for r in records) for k in records[0]}
            else:
                cells[key] = metrics(records)
        for arm in ("A1","A0","A4"):
            if arm+"/true" in cells:
                cells[arm+"/effect"] = paired(group, arm)
        if "A4/true" in cells:
            cells["amplification"] = difference(group)
        if name == "novel/2":
            cells["B/effect"] = paired([dict(root=r["root"], rows={"B/true":r["rows"]["B/native"],
                "B/swap":r["rows"]["B/swap"]}) for r in group], "B")
        result[name] = cells
    return result


def decision(groups):
    full, new = (groups[k+"/2"]["amplification"] for k in ("primary","recomposed"))
    delta, other = full["ci95"], new["ci95"]
    exact = sum(groups["primary/2"][arm+"/true"]["exact"]*n for arm,n in (("A4",1),("A1",-1)))
    return dict(discrimination=delta["discrimination"][0]>0,
                performance=((exact>=4 and full["improved_roots"]>=3) or
                             (delta["place_fraction"][0]>=.10 and delta["margin"][0]>=.10)),
                replication=other["discrimination"][0]>0 and max(other[k][0] for k in ("exact","place_fraction"))>0,
                preservation=min(delta[k][0] for k in ("sign","length","terminated"))>=-.03)


MODES = ("cache","gain","gradients","stability","candidate","timing","polarity")


def export(ids):
    home = artifact_home()
    inspect = runpy.run_path(str(HERE/"ii-state.py"))["inspect"]
    state, _ = inspect(home/"milestones/cahokia-ii/ii-2h", None)
    if state["manifest"] != PIN:
        raise ValueError("wrong milestone")
    meta, data = {}, {}
    with closing(sqlite3.connect(f"{(home/'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as db:
        for mode,number in zip(MODES,ids,strict=True):
            meta[mode], data[mode] = receipt(db,state,mode,number)
    if data.pop("cache") or any(len({v[k] for v in meta.values()}) != 1 for k in (
            "tokenizer","state","checkpoint","mlx","representation")):
        raise ValueError("incompatible observations")
    if [v["depth"] for v in data["timing"]] != [1,2,3] or len({v["sha256"] for v in data["timing"]}) != 1:
        raise ValueError("invalid temporal trace")
    groups = collect(data.pop("gain"))
    timing = data.pop("timing")
    if any(len(v)!=1 for v in data.values()):
        raise ValueError("incomplete receipt")
    return dict(sessions=meta,groups=groups,decision=decision(groups),timing=timing,
                **{k:v[0] for k,v in data.items()})


def full_report(ids):
    from cahokia.compute.decimal import DecimalEngine
    from cahokia.data.tokenizer import load_tokenizer
    from cahokia.eval import ii_readout_audit, ii_serialization
    from cahokia.runtime.resources import ResourceGuard

    with compute_session("ii22-diagnostic") as remaining:
        started = time.monotonic()
        limit = min(remaining,1800-previous_phase_seconds("ii22-diagnostic"))
        if limit<150:
            raise RuntimeError("insufficient diagnostic allowance")
        guard=ResourceGuard(artifact_home(),interval=10,power_telemetry_only=True)

        def check():
            _,reason=guard.sample()
            if reason or time.monotonic()-started>limit-60:
                raise RuntimeError(reason or "review time limit")

        check()
        report=export(ids)
        report["support"]=ii_readout_audit.audit(check)
        tokenizer=load_tokenizer(artifact_home()/"data/broad-v1/tokenizer.json")
        held=ii_serialization.exclusions(tokenizer,check)
        report["prospective"]=ii_serialization.inspect(tokenizer,DecimalEngine(),held,check)
        if report["candidate"]["version"] != report["prospective"]["version"]:
            raise ValueError("candidate qualification and generated prefix disagree")
        check()
        return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in MODES:
        parser.add_argument("--"+opt, type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(full_report([getattr(args, k) for k in MODES]), separators=(",",":"),allow_nan=False))
