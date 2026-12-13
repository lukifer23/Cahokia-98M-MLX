"""Allowlisted root-paired summaries. No prompts, continuations, tapes or row identities."""

import math
from collections import Counter, defaultdict
from statistics import mean, median

from cahokia.eval.temporal import summarize


def averages(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


def paired(rows, score):
    by_root = defaultdict(list)
    for r in rows:
        by_root[r["root"]].append(score(r))
    return summarize([averages(v) for v in by_root.values()],seed="ii23-root-v1")


def first(rows):
    scalar = ("gold","rank","digit_p","digit_share","positive","competitor_p","entropy")
    return dict(n=len(rows),means=averages([{k:r[k] for k in scalar} for r in rows]),
                median_rank=median(r["rank"] for r in rows),
                mass=averages([r["mass"] for r in rows]),
                controls=list(map(mean,zip(*(r["controls"] for r in rows),strict=True))),
                best=Counter(r["category"] for r in rows),
                strongest_digit_ids=Counter(r["digit"] for r in rows),
                token_correct=sum(r["target"]==r["best"] for r in rows),
                pooled_right=sum(r["category_right"] for r in rows),
                pooled_wrong_token=sum(r["category_right"] and r["category_token"]!=r["target"] for r in rows))


def copies(rows):
    invalid = [r for r in rows if r["invalid"] is not None]
    return dict(first=first([r["first"] for r in rows]),
                invalid=Counter(r["invalid"] for r in invalid),
                positions=Counter(r["position"] for r in invalid),
                digits_before=Counter(r["digits"] for r in invalid),
                contains=sum(r["contains"] for r in invalid),
                restricted=Counter(r["stop"] for r in rows),exact=sum(r["exact"] for r in rows),
                ordinary=Counter(r["ordinary"]["stop"] for r in rows),
                calls=sum(r["ordinary"]["called"] for r in rows),
                executions=Counter(r["ordinary"]["status"] for r in rows),
                ordinary_exact=sum(r["ordinary"]["exact"] for r in rows))


def changes(a,b):
    return dict(correction=int(a and not b),regression=int(b and not a),net=int(a)-int(b))


def difference(r,tag):
    a,b = (r["conditions"][tag+s] for s in ("native","swap"))
    j = r["diff"]
    return dict(margin=a["diff_margin"],swapped=b["diff_margin"],gain=a["diff_margin"]-b["diff_margin"],
                p=a["gold"][j],p_change=a["gold"][j]-b["gold"][j],end=a["stop"][j],js=r["js"][tag][j],
                changed=a["choices"][j]!=b["choices"][j],
                **changes(*(x["choices"][j]==r["gold"][j] for x in (a,b))))


def place_counts(tok,rows,arm,which):
    counts, hits = Counter(), Counter()
    exact = n = turns = 0
    for r in rows:
        j = dict(free=0,signed=r["negative"],after_digit=r["negative"]+1,shared=r["diff"])[which]
        gold = tok.decode(r["gold"][j:-1]).lstrip("-")
        if not gold:
            continue
        f = r["conditions"][arm]["forced"][str(j)]
        reply = f["reply"]
        if len(gold)!=f["digits"] or not gold.isdigit():
            raise ValueError("incorrect suffix denominator")
        n += 1
        exact += f["exact"]
        turns += f["stop"]=="turn"
        for i,d in enumerate(reversed(gold)):
            counts[i]+=1
            hits[i]+=int(reply.isascii() and reply.isdigit() and len(reply)>i and reply[-1-i]==d)
    return dict(n=n,turns=turns,exact=exact,positions=counts,hits=hits)


def numeric(tok,rows):
    if Counter(r["root"] for r in rows)!=Counter({i:3 for i in range(32)}):
        raise ValueError("incorrect dependence groups")
    firsts,positions,geometry,decision = {},{},{},{}
    for k in rows[0]["conditions"]:
        if not k.startswith("repeat_"):
            firsts[k]={}
            for neg in (0,1):
                subset = [r["conditions"][k] for r in rows if r["negative"]==neg]
                report = first([x["first"] for x in subset])
                # P(all magnitude tokens | '-' already supplied) or conditioned
                # on a legal nonnegative start. Turn is a separate decision.
                report["conditional_magnitude"] = mean(
                    math.prod(x["gold"][neg:-1])/(1 if neg else x["first"]["positive"]) for x in subset)
                firsts[k]["negative" if neg else "positive"] = report
        series = defaultdict(list)
        for r in rows:
            obs = r["conditions"][k]
            for j,g in enumerate(r["gold"]):
                series[j].append(dict(p=obs["gold"][j],stop=obs["stop"][j],
                                      turn_target=g==5,correct=obs["choices"][j]==g))
        positions[k]=[dict(n=len(v),**averages(v)) for v in series.values()]
    for tag,title in (("","marker"),("repeat_","persistent")):
        geometry[title]={}
        for key in rows[0]["geometry"][tag]:
            items = defaultdict(list)
            for r in rows:
                for j,x in enumerate(r["geometry"][tag][key]):
                    items[j].append(x)
            geometry[title][key]=[dict(n=len(v),rms=mean(x[0] for x in v),
                                       delta=mean(x[1] for x in v),relative=mean(x[2] for x in v))
                                  for v in items.values()]
        decision[title]={}
        for key,subset in dict(all=rows,shared=[r for r in rows if r["diff"]>r["negative"]],
                               negative=[r for r in rows if r["negative"]],
                               equal_length=[r for r in rows if len(r["gold"])==len(r["foil"])]).items():
            decision[title][key]=dict(n=len(subset),**paired(subset,lambda r:difference(r,tag)))
        by_pos = defaultdict(list)
        for r in rows:
            for j,js in enumerate(r["js"][tag]):
                by_pos[j].append(js)
        decision[title]["js_by_position"] = [mean(v) for v in by_pos.values()]
    def effect(r):
        def lift(tag):
            a,b = (r["conditions"][tag+s] for s in ("native","swap"))
            return sum(math.log(x/y) for x,y in zip(a["gold"],b["gold"],strict=True))
        return dict(native=lift(""),repeat=lift("repeat_"),delta=lift("repeat_")-lift(""),
                    delta_margin=difference(r,"repeat_")["gain"]-difference(r,"")["gain"])
    checked = [v for r in rows for v in r["conditions"].values() if "cache" in v]
    cache = dict(positions=sum(len(x["cache"]) for x in checked),max_relative=max(max(x["cache"]) for x in checked),
                 argmax_changes=sum(x["cache_flips"] for x in checked),
                 max_slice_shift=max(x.get("short_error",0) for x in checked))
    places = {k:{stage:place_counts(tok,rows,k,stage) for stage in ("free","signed","after_digit","shared")}
              for k in ("native","swap")}
    return dict(ordinary={k:sum(r["ordinary"][k] for r in rows) for k in rows[0]["ordinary"]},
                first=firsts,decisions=decision,geometry=geometry,positions=positions,cache=cache,
                generated=places,sequence_advantage=paired(rows,effect))


def programs(data):
    out = {}
    for k,v in data["groups"].items():
        out[k] = dict(n=len(v),calls=sum(r["called"] for r in v),status=Counter(r["status"] for r in v),
                      relation=Counter(r["relation"] for r in v),joint=sum(r["joint"] for r in v),
                      exact=sum(r["exact"] for r in v),length=Counter(len(r["ops"]) for r in v if r["called"]),
                      shorter=sum(r["called"] and len(r["ops"])<r["reference"] for r in v),
                      slots=[Counter(r["ops"][j] if j<len(r["ops"]) else "halt" for r in v
                                     if r["called"] and len(r["ops"])>=j) for j in range(8)])
    actions = {}
    for k in data["actions"][0]["stats"]:
        rows = []
        for a,b in zip(data["actions"][::2],data["actions"][1::2],strict=True):
            if a["root"]!=b["root"] or a["layout"]!=b["layout"] or [a["role"],b["role"]]!=[0,1]:
                raise ValueError("incompatible action pair")
            x,y = a["stats"][k],b["stats"][k]
            rows.append(dict(root=a["root"],contrast=y[0]-x[0],paired=int(y[1] and not x[1]),
                             read=x[0],compute=y[0],change=mean(
                                 abs(r["stats"][k][0]-r["stats"]["native"][0]) for r in (a,b))))
        actions[k]=paired(rows,lambda r:{name:v for name,v in r.items() if name!="root"})
    return dict(transfer=data["transfer"],tapes=out,actions=actions)


def sensitivity(rows):
    out = {}
    for name,subset in (
        ("positive_start",[r for r in rows if r["first"] and not r["negative"]]),
        ("negative_start",[r for r in rows if r["first"] and r["negative"]]),
        ("divergence",[r for r in rows if r["difference"]]),
    ):
        lost = [r for r in subset if r["margin"]<0]
        out[name] = dict(n=len(subset),behind=len(lost),
            max_shift=max(abs(r["margin"]-r["inference"]) for r in subset),
            differences=sum(r["margin"]!=r["inference"] for r in subset),
            switch=sum((r["margin"]>=0)!=(r["inference"]>=0) for r in subset),
            median_behind={k:median(r[k] for r in lost) for k in
                           ("margin","gradient","local_tie","late_tie","late_norm")} if lost else {})
    return out


def aggregate(directory,tokenizer,reference,check):
    """Rebuild solely from the locked private input set and successful ledger receipts."""
    import hashlib
    import json
    import sqlite3
    from contextlib import closing
    from cahokia.runtime import ii22

    ids = (285,286,287,289,290,291,292,293,296,298,299,301,302,303,304)
    source = hashlib.sha256()
    results,receipts = {},{}
    with closing(sqlite3.connect(f"file:{ii22.artifact_home()}/campaign.sqlite3?mode=ro",uri=True)) as db:
        for i in ids:
            path, = directory.glob(f"{i}-*.json")
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            source.update(f"{sha}  {path.name}\n".encode())
            record = json.loads(raw)
            ledger = db.execute("SELECT phase,start_utc,outcome,seconds FROM compute WHERE id=?",(i,)).fetchone()
            if (record["ledger_row_id"]!=i or not record["verified"]
                    or ledger[:3]!=("ii23-diagnostic",record["ledger_start_utc"],"completed")
                    or record["evidence"]!=reference):
                raise ValueError("wrong source receipt")
            if i!=286 and "solver" in record and (record["solver"]!=16 or record["panel"]!=results[286]["panel"]):
                raise ValueError("incompatible solver or panel")
            results[i]=record
            receipts[i]=dict(task=record["task"],sha256=sha,revision=record["revision"],seconds=ledger[3],
                             peak=record.get("peak"))
            check()
    if source.hexdigest()!="b01a0175bc8469ea21b8f535d0b4b19fd0e9b885ed2d3ab9468e7b536b3f59b8":
        raise ValueError("changed private diagnostic set")
    audit = results[293]["result"]
    baseline = results[285]["result"]["exposure"]["applied"]
    # The second audit also reports a binary zero indicator. Derive it
    # independently from the historical per-depth sign table.
    from cahokia.eval.ii23_audit import dependence
    zeros = dependence({d:+Counter({"1":r.get("zero",0),"0":r["positive"]+r["negative"]})
                        for d,r in baseline["neutral_sign"]["counts"].items()})
    if audit["exposure"]["applied"]!=dict(baseline,neutral_zero=zeros):
        raise ValueError("historical depth changed")
    for row in audit["actions"]:
        row["groups"]={k:v for k,v in row["groups"].items() if not k.startswith("root_")}
    report = dict(source=reference,receipts=receipts,audit=audit,pairs=results[296]["result"])
    for pin,indices in (("ii-2h",(287,290,292,299,302,304)),("ii22-screen",(286,289,291,298,301,303))):
        identity = {}
        parts = {}
        for i,fn in zip(indices,(copies,lambda x:numeric(tokenizer,x),programs,None,sensitivity,None),strict=True):
            r = results[i]
            fields = {k:r[k] for k in ("manifest","state","tokenizer","update","panel","solver")}
            if (identity and identity!=fields) or not r["task"].endswith("-"+pin):
                raise ValueError("crossed pin")
            identity=fields
            parts[r["task"].split("-")[0]]=fn(r["result"]) if fn else r["result"]
            check()
        report[pin]=dict(identity=identity,**parts)
    return report
