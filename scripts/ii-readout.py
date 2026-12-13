"""Aggregate completed II.2 observations. No reply text, case details or token ids leave the receipt."""

import argparse
import hashlib
import json
import runpy
import sqlite3
import subprocess
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median

from cahokia.campaign import artifact_home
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
    if (session["mode"] != mode or session["readout_session"]["ledger_start_utc"] != start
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
    if mode == "gain" and b"mx.softmax(scores, axis=-1)" not in subprocess.check_output(
            ["git", "show", source+":src/cahokia/eval/ii_readout.py"]):
        raise ValueError("withdrawn token probabilities")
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
    return dict(changed=changed, corrected=corrected, damaged=damaged,
                **{k: mean(mean(d[k] for d in g) for g in roots.values()) for k in ("discrimination","switch")})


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
            samples["primary/2"].append(item)
    result = {}
    for name, group in samples.items():
        cells = {}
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
        result[name] = cells
    return result


def export(cache, gain, gradients):
    home = artifact_home()
    inspect = runpy.run_path(str(HERE/"ii-state.py"))["inspect"]
    state, _ = inspect(home/"milestones/cahokia-ii/ii-2h", None)
    if state["manifest"] != PIN:
        raise ValueError("wrong milestone")
    with closing(sqlite3.connect(f"{(home/'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as db:
        c, empty = receipt(db,state,"cache",cache)
        a, rows = receipt(db,state,"gain",gain)
        b, (grad,) = receipt(db,state,"gradients",gradients)
        if empty or any(len({entry[k] for entry in (a,b,c)}) != 1 for k in (
                "tokenizer","state","checkpoint","mlx","representation")):
            raise ValueError("incompatible observations")
    return dict(cache=c, gain=a, gradient=b, groups=collect(rows), batches=grad["batches"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("cache","gain","gradients"):
        parser.add_argument("--"+opt, type=int, required=True)
    print(json.dumps(export(**vars(parser.parse_args())), separators=(",", ":"), allow_nan=False))
