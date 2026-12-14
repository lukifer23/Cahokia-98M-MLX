"""Review the public II.3b evidence. Private export requires the original authorization."""

import argparse
import json
import math
import runpy
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from cahokia.data import ii23b_stream as stream
from cahokia.eval import ii_readout_panel as panel
from cahokia.eval.temporal import summarize
from cahokia.runtime import ii22, ii23_screen as screen, ii23b as plan

HERE=Path(__file__).resolve().parent
OLD=runpy.run_path(str(HERE/"ii23-report.py"))
TOOLS=OLD["TOOLS"]


def historical():
    """Cross-foot the published cells. No private row reconstruction from aggregates."""
    d=screen.read_json(plan.HISTORICAL)
    audit=screen.read_json(screen.AUDIT)
    if ii22.sha(screen.AUDIT)!=d["policy"]["evidence"] or audit["pairs"]["512"]!=d["support"]:
        raise ValueError("inconsistent history")
    before,after=[d[k]["numerical"]["primary"] for k in ("before","after")]
    for name,main in (("before",before),("after",after)):
        cells=d["supplement"][name]["by_digits_and_tokens"].values()
        strata=d[name]["numerical"]
        for field in ("n","exact","length","sign","place_hits","place_n","magnitude","changed"):
            if main[field]!=sum(strata[k][field] for k in panel.PRIMARY):
                raise ValueError("arithmetic stratum mismatch")
        if (main["n"]!=sum(x["n"] for x in cells) or main["place_n"]!=sum(x["place_n"] for x in cells)
                or main["place_hits"]!=sum(x["hits"] for x in cells)
                or main["place_hits"]!=sum(x["right"] for x in main["places"])
                or main["sign"]!=sum(main[k]["sign"] for k in ("positive","negative"))
                or main["exact"]!=sum(x["exact"] for x in cells)):
            raise ValueError("denominator mismatch")
    a,b=[audit["pairs"][key] for key in ("512","1024")]
    lengths=[b["lengths"][str(i)]-a["lengths"][str(i)] for i in range(1,6)]
    fit=d["supplement"]["seen_by_digits"]
    p=d["supplement"]["prefix"]["after"]
    if (p["n"]!=after["n"] or d["after"]["actions"]["n"]!=256
            or d["after"]["actions"]["required"]!=128
            or sum(x["n"] for x in d["after"]["temporal"].values())!=96
            or sum(x["n"] for x in fit.values())!=64
            or sum(x["targets"] for x in d["blocks"])!=a["counts"]["tokens"]
            or sum(x["examples"] for x in d["blocks"])!=a["rows"]):
        raise ValueError("exposure or supplemental denominator mismatch")
    return dict(steps=d["steps"]["end"],sample=after["n"],exact=after["exact"],
                magnitude_token_rank=p["median_rank"],answered=after["terminated"],
                magnitude=after["magnitude"],sign=after["sign"],changed=after["changed"],
                length=[before["length"],after["length"]],
                hits=[before["place_hits"],after["place_hits"]],places=after["place_n"],
                net_places=[y["right"]-x["right"] for x,y in zip(before["places"],after["places"],strict=True)],
                contrast=[p[k] for k in ("two_way","both","first","suffix","has_suffix")],
                fit=[[fit["1"]["exact"],fit["1"]["n"]],
                     [sum(v[k] for i,v in fit.items() if i!="1") for k in ("exact","n")]],
                action=d["after"]["actions"]["pairs"],
                paired=sum(x["joint_pairs"] for x in d["after"]["transfer"].values()),
                temporal=sum(x["correct"] for x in d["after"]["temporal"].values()),
                saturation=d["blocks"][-1]["saturated"],nominal=dict(lengths=lengths,
                A=b["counts"]["tokens"]-a["counts"]["tokens"],
                B=sum((i+2)*n for i,n in enumerate(lengths))+b["counts"]["negative"]-a["counts"]["negative"],
                excess={k:b["rows"]-b[k] for k in ("contexts","computations")}))


def differences(left,right,identity,score,*,seed=ii22.VERSION):
    groups=defaultdict(list)
    visited=set()
    for a,b in zip(left,right,strict=True):
        if identity(a) in visited or identity(a)!=identity(b):
            raise ValueError("order or identity mismatch")
        visited.add(identity(a))
        groups[identity(a)[0]].append(int(score(b))-int(score(a)))
    delta=[mean(v) for v in groups.values()]
    return dict(corrections=sum(x==1 for v in groups.values() for x in v),
                regressions=sum(x==-1 for v in groups.values() for x in v),
                improved=sum(x>0 for x in delta),worse=sum(x<0 for x in delta),
                unchanged=delta.count(0),interval=summarize([dict(exact=x) for x in delta],
                                                            seed=seed)["exact"])


def decisions(rows):
    result={}
    for policy in ("A","B"):
        a,b=([r[policy][key] for r in rows] for key in ("native","swapped"))
        def arm(values):
            return dict(n=len(values),first=sum(x["first"] for x in values),
                        rank=median(x["rank"] for x in values),probability=mean(x["prob"] for x in values),
                        nll=mean(x["nll"] for x in values),margin=mean(x["margin"] for x in values),
                        next_hits=sum(x["next_hits"] for x in values),next_n=sum(x["next_n"] for x in values),
                        suffix=sum(x["suffix"] is True for x in values),
                        suffix_n=sum(x["suffix"] is not None for x in values),
                        turn=sum(x["turn"] for x in values),saturation=mean(x["saturated"] for x in values))
        result[policy]=dict(native=arm(a),swapped=arm(b),
                            binary=sum(x["gap"]>0>y["gap"] for x,y in zip(a,b,strict=True)),
                            both=sum(x["correct"] and y["other"] for x,y in zip(a,b,strict=True)),
                            discrimination=mean(x["margin"]-y["margin"] for x,y in zip(a,b,strict=True)))
    return result


def speed(train,rows):
    times=[r["seconds"] for r in rows]
    sat=[r["saturated"]/(768*r["targets"]) for r in rows]
    labels=sum(r["targets"] for r in rows)
    if len(rows)!=512 or any(r["step"]!=i+1 or r["depth"]!=stream.depth(i)
                            or r["lr"]!=.001*min(1.,(i+1)/32) for i,r in enumerate(rows)):
        raise ValueError("training exposure changed")
    return dict(charged=train,per_example=train/8192,per_label=train/labels,
                examples_per_second=8192/train,labels_per_second=labels/train,
                batch_seconds=mean(times),labels=labels,
                profile={k:mean(r["profile"][k] for r in rows)
                         for k in ("prepare","forward","loss_and_backward","optimizer")},
                per_example_nll=sum(r["ce"]*r["targets"] for r in rows)/8192,
                per_token_nll=sum(r["ce"]*r["targets"] for r in rows)/labels,
                saturation_quantiles=[sorted(sat)[i] for i in (25,255,486)],
                blocks=[OLD["block"](rows[i:i+32]) for i in range(0,512,32)])


def outcome(raw,baseline,tok,prior,arm,charges,support):
    d=raw["original"]
    old,new=map(TOOLS["aggregate"],(baseline,d))
    change=TOOLS["movement"](baseline,d)
    shifts=TOOLS["transitions"](baseline,d)
    gates=TOOLS["gates"](old,new,change,shifts)
    controls=OLD["invariant"](baseline,d)
    if controls!=raw["stable"] or len(raw["seen"])!=240 or len(raw["decisions"])!=96:
        raise ValueError("missing verification")
    # Exact document equality is stricter than the two-percent retention ceiling.
    docs={k:TOOLS["documents"](baseline[k],d[k]) for k in ("documents","repositories")}
    if docs["documents"]["n"]!=72 or docs["repositories"]["n"]!=64:
        raise ValueError("incorrect language denominators")
    direct=[r for r in d["original"] if not r["required"] and r["family"]!="clock"]
    new["original"]["direct_numeric_uncalled"]=sum(r["exact"] and not r["called"] for r in direct)
    new["original"]["retrieval"]={}
    for called in (False,True):
        subset=[x for x in direct if bool(x["called"])==called]
        new["original"]["retrieval"]["called" if called else "direct"]=dict(
            n=len(subset),exact=sum(x["exact"] and x["terminated"] for x in subset))
    for k in ("language","python"):
        def bpb(arm):
            a=arm["language"]
            return (a if k=="language" else a["by_domain"]["code"])["bits_per_original_byte"]
        gates["retention"][k]=bpb(new)<=bpb(old)*1.02
    for family,scenarios in d["transfer"].items():
        for field in ("base_joint","edit_joint"):
            new["transfer"][family][field]=sum(r[field] for r in scenarios)
    gates["integration"]["original_clock"]=new["families"]["clock"]["exact"]>=2
    gates["integration"]["temporal_net"]=shifts["temporal"]["corrections"]-shifts["temporal"]["regressions"]>=2
    if sum(x["n"] for x in new["temporal"].values())!=96:
        raise ValueError("incomplete time panel")
    groups={}
    for depth in (1,2,3):
        group=[r for r in raw["autonomous"] if r["depth"]==depth]
        if list(map(key,group))!=list(map(key,TOOLS["selected"](d))):
            raise ValueError("missing depth")
        groups[depth]=dict(seconds=sum(x["seconds"] for x in group),
                           **{k:sum(x[k] for x in group) for k in ("call","executed","canonical","correct","exact","joint","turn")})
        if depth==1:
            fast=group
        else:
            delta=differences(fast,group,key,lambda r:r["joint"],seed="ii23-depth")
            net=delta["corrections"]-delta["regressions"]
            extra=groups[depth]["seconds"]-groups[1]["seconds"]
            groups[depth].update(vs_fast=delta,extra_seconds=extra,seconds_per_net_joint=extra/net if net>0 else None)
    supplied=gates.pop("useful_depth")
    gates["useful_depth"]=any(groups[d]["vs_fast"]["interval"][1]>0 and
                              shifts["depth"][str(d)]["corrections"]-shifts["depth"][str(d)]["regressions"]>=2
                              for d in (2,3))
    gates["joint_depth_interval"]=any(groups[d]["vs_fast"]["interval"][1]>0 for d in (2,3))
    gates["supplied_depth_net_two"]=supplied
    if [x["root"] for x in raw["held"]]!=list(range(64)):
        raise ValueError("incomplete transfer")
    teacher=decisions(raw["decisions"])
    if not math.isclose(teacher["A"]["discrimination"],new["numerical"]["primary"]["discrimination"],
                        abs_tol=1e-4):
        raise ValueError("canonical teacher contrast changed")
    prefix=runpy.run_path(str(HERE/"ii23-transfer.py"))["parent"]()
    tokens=OLD["decoding"](d,prefix,tok)
    groups_seen={}
    for size in range(1,6):
        g=[x for x in raw["seen"] if x["digits"]==size]
        if Counter((x["step"]//128,x["depth"]) for x in g)!=Counter(
                {(q,m):4 for q in range(4) for m in (1,2,3)}):
            raise ValueError("incorrect fit coverage")
        groups_seen[size]=dict(n=len(g),exact=sum(x["exact"] for x in g),
                               hits=sum(sum(x["places"]) for x in g),rank=median(x["rank"] for x in g))
    wording={}
    for i in range(5):
        g=[x for x in raw["wording"] if x["wording"]==i]
        if [x["root"] for x in g]!=list(range(32)):
            raise ValueError("missing wording")
        if i<2:
            field=("native","neutral")[i]
            for x,y in zip(g,TOOLS["selected"](d,"novel"),strict=True):
                if any(x["native"][k]!=y[field][k] for k in ("nll","reply","stop")):
                    raise ValueError("changed wording control")
        wording[i]=dict(native=TOOLS["readout"](g),removed=TOOLS["readout"](g,"removed",None))
    sessions=[prior[arm+"-"+k] for k in ("proof","continue")]
    rows=sessions[0]["rows"]+sessions[1]["rows"]
    if ([x["step"] for session in sessions for x in session["saves"]]!=[1,2,*range(32,513,32)]
            or any(s["saves"][-1]!=s["generation"] for s in sessions)
            or sessions[0]["initial"]!=sessions[1]["initial"]
            or sessions[1]["generation"]!=prior[arm+"-review"]["restored"]):
        raise ValueError("incomplete save chain")
    timing=speed(sum(charges[s["task"]] for s in sessions),rows)
    if (timing["labels"]!=support["counts"]["labels"][arm] or not sessions[1]["parity"]
            or sessions[1]["restored"]!=sessions[0]["generation"]):
        raise ValueError("unqualified restoration")
    timing.update(restore=sessions[1]["restore_seconds"],saves=sum(x["seconds"] for s in sessions for x in s["saves"]),
                  peak=max(s["peak"] for s in sessions),min_free=min(x["memory_free_percent"] for s in sessions for x in s["resources"]),
                  max_swap=max(x["swap_used_mib"] for s in sessions for x in s["resources"]))
    total=sum(n for task,n in charges.items() if task.startswith(arm+"-"))
    hits=new["numerical"]["primary"]["exact"]
    joint=groups[2]["joint"]
    def fit(group):
        return dict(n=len(group),exact=sum(x["exact"] for x in group),hits=sum(sum(x["places"]) for x in group),
                    places=sum(len(x["places"]) for x in group))
    fit_by_block={f"{q}_{m}":fit([x for x in raw["seen"] if x["step"]//128==q and x["depth"]==m])
                  for q in range(4) for m in (1,2,3)}
    special={}
    for feature in ("internal_zero","trailing_zero","repeated"):
        part=[x for x in raw["held"] if x[feature]]
        special[feature]=dict(fit=fit([x for x in raw["seen"] if x[feature]]),
                              held=TOOLS["readout"](part) if part else {"n":0})
    return dict(primary=new,documents=docs,changes=change,transitions=shifts,
                teacher=teacher,depths=groups,wording=wording,
                fit_by_block_depth=fit_by_block,patterns=special,
                token_effect=tokens,held=TOOLS["readout"](raw["held"]),fit=groups_seen,gates=gates,
                action_roots=OLD["independent_actions"](d),timing=timing,stable=controls,seconds=total,
                per_supplied_exact=total/hits if hits else None,per_joint=total/joint if joint else None,
                reader=all(gates["reader"].values()),
                integrated=all(all(gates[k].values()) for k in ("reader","retention","integration")),
                endpoint=OLD["snapshot"](sessions[-1]["generation"]))


def key(row):
    return row["root"],row["group"]


def compare(a,b):
    main=differences(TOOLS["selected"](a["original"]),TOOLS["selected"](b["original"]),
                     key,lambda r:r["native"]["exact"])
    held=differences(a["held"],b["held"],lambda x:(x["root"],),lambda r:r["native"]["exact"])
    seen=differences(*([x for x in arm["seen"] if x["digits"]>=2] for arm in (a,b)),
                     lambda x:(x["step"],x["slot"]),lambda r:r["exact"])
    return dict(primary=main,held=held,multidigit_fit=seen,
                by_stratum={s:differences(TOOLS["selected"](a["original"],s),TOOLS["selected"](b["original"],s),
                                           key,lambda r:r["native"]["exact"]) for s in panel.PRIMARY},
                passive=TOOLS["movement"](a["original"],b["original"]),
                rendering_advantage=main["corrections"]-main["regressions"]>=4 and
                main["improved"]>=3 and main["interval"][1]>0,
                improved_fit=seen["corrections"]-seen["regressions"]>=20 and seen["interval"][1]>0)


def report(prior,mode,check):
    from cahokia.data.tokenizer import load_tokenizer
    parent=runpy.run_path(str(HERE/"ii23.py"))["retained"](0)["result"]
    tok=load_tokenizer(screen.HOME/"data/broad-v1/tokenizer.json")
    path=plan.schedule(mode)[:-1]
    rows=plan.ledger()[:-1]
    charges={t:r[3] for t,r in zip(path,rows,strict=True)}
    data=screen.read_json(plan.DATA)
    public=dict(mode=mode,revision=prior["prepare"]["policy"]["revision"],
                approval=prior["prepare"]["approval"], dataset=prior["prepare"]["dataset"],
                charges=charges,historical=ii22.sha(plan.HISTORICAL),support=data["public"],
                receipts={k:ii22.sha(plan.ROOT/(k+".json")) for k in prior},arms={})
    arms={}
    for arm in plan.SCOPES[mode]:
        raw=prior[arm+"-review"]["result"]
        if [[r["step"],r["slot"]] for r in raw["seen"]]!=data["fit"]:
            raise ValueError("fit identities changed")
        public["arms"][arm]=outcome(raw,parent,tok,prior,arm,charges,data["public"])
        arms[arm]=raw
        check()
    if mode=="matched":
        OLD["invariant"](arms["A"]["original"],arms["B"]["original"])
        public["paired"]=compare(arms["A"],arms["B"])
        b=public["arms"]["B"]
        paired=public["paired"]
        paired["transfer_supported"]=(b["held"]["exact"]>=4 and b["held"]["follow_roots"]>=2
                                      and paired["held"]["interval"][1]>0)
        paired["integration_study_candidate"]=all((b["reader"],all(b["gates"]["retention"].values()),
                                                  paired["rendering_advantage"],
                                                  paired["improved_fit"],paired["transfer_supported"]))
    return public


def export(mode,token):
    """After close, include reporting cost and elapsed wall time from the actual ledger."""
    if HERE.parent!=ii22.ROOT:
        raise RuntimeError("wrong checkout")
    policy=plan.authenticate(mode,token)
    path=plan.schedule(mode)
    rows=plan.ledger()
    if len(rows)!=len(path):
        raise ValueError("incomplete ledger")
    last=rows[-1]
    room=plan.budget(mode,"report",rows[:-1],1800,480)
    if last[0]!=plan.ORIGIN+len(path) or not 0<last[3]<=room:
        raise ValueError("invalid close")
    receipt=plan.receipts(mode,policy,token,rows)["report"]
    public=receipt["public"]
    charges={t:r[3] for t,r in zip(path,rows,strict=True)}
    if public["charges"]!={k:v for k,v in charges.items() if k!="report"}:
        raise ValueError("changed charges")
    elapsed=(datetime.fromisoformat(last[2])-datetime.fromisoformat(rows[0][2])).total_seconds()+last[3]
    return dict(public,charges=charges,seconds=sum(charges.values()),wall_seconds=elapsed,
                report=ii22.sha(plan.ROOT/"report.json"))


# Canonical JSON of the closed release, independently checked against ledger 322–331.
# Bind arm labels and unplotted evidence too. The digest of a private receipt in a
# user-supplied table cannot by itself authenticate any of the table's cells.
RELEASE = "09a98c513f65de78ab3bf8abac1b05917bbbf07e5374df3b326086b67b56eaa9"


def check_release(data):
    if ii22.fingerprint(data)!=RELEASE:
        raise ValueError("unrecognized II.3b release")
    if (set(data["arms"])!=set(plan.SCOPES[data["mode"]]) or data["historical"]!=ii22.sha(plan.HISTORICAL)
            or set(data["receipts"])!=set(plan.schedule(data["mode"])[:-1])
            or set(data["charges"])!=set(plan.schedule(data["mode"]))
            or not math.isclose(data["seconds"],sum(data["charges"].values()))
            or len(data["report"])!=64):
        raise ValueError("incomplete comparison")


def label_mix(counts):
    """Pooled label frequencies, before per-batch means or contrast weighting."""
    n=sum(counts["sign"].values())
    minus=counts["sign"]["negative"]
    lengths={}
    shares={}
    for arm in ("A","B"):
        hist={int(k):v for k,v in counts[arm+"_tokens"].items()}
        total=sum((k+1)*v for k,v in hist.items())
        if sum(hist.values())!=n or total!=counts["labels"][arm]:
            raise ValueError("token histogram mismatch")
        lengths[arm]=hist
        shares[arm]=dict(turn=n/total,minus=minus/total,magnitude=(total-n-minus)/total)
    digits=sum(int(k)*v for k,v in counts["places"].items())
    if digits+minus+n!=counts["labels"]["B"]:
        raise ValueError("digit exposure mismatch")
    # Same ASCII number, same minus. A cannot be longer than B. Consequently
    # F_A(k)-F_B(k) counts rows with A complete and B still spelling at k.
    gap=0
    pending=[]
    for k in range(1,max(map(max,lengths.values()))+1):
        gap+=lengths["A"].get(k,0)-lengths["B"].get(k,0)
        if gap<0:
            raise ValueError("impossible paired spelling lengths")
        pending.append(gap)
    if gap or sum(pending)!=counts["labels"]["B"]-counts["labels"]["A"]:
        raise ValueError("inconsistent spelling exposure")
    return dict(pooled_shares=shares,unresolved_after_k=pending)


def review(data):
    """Post hoc arithmetic only. Does not reclassify any registered outcome."""
    check_release(data)
    pairs=data["paired"]["primary"]
    up,down=pairs["improved"],pairs["worse"]
    n=up+down
    if n+pairs["unchanged"]!=data["paired"]["passive"]["scenarios"]:
        raise ValueError("paired root mismatch")
    # Exact two-sided sign test conditional on discordant root count, ignoring ties.
    tail=sum(math.comb(n,k) for k in range(min(up,down)+1))
    p=min(1.,2*tail/2**n) if n else None
    return dict(**label_mix(data["support"]["counts"]),discordant_roots=n,
                sign_test_two_sided=p,
                primary_cache={k:x["primary"]["numerical"]["primary"]["cache"]
                               for k,x in data["arms"].items()})


def plot(data):
    """Render only the verified closed comparison."""
    check_release(data)
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 390">',
           '<rect width="740" height="390" fill="white"/>',
           '<g fill="#152c45" font-family="sans-serif" font-size="15">',
           '<text x="20" y="30" font-size="19">II.3b · Standard depth · share correct</text>']
    for j,(name,arm) in enumerate(sorted(data["arms"].items())):
        primary=arm["primary"]["numerical"]["primary"]
        if (primary["n"],primary["place_n"],arm["held"]["n"])!=(96,290,64):
            raise ValueError("unrecognized denominator")
        color={"A":"#39506d","B":"#007363"}[name]
        label={"A":"A · BPE","B":"B · digits"}[name]
        lines.append(f'<text x="{460+120*j}" y="30" fill="{color}">{label}</text>')
        cells=[("Primary exact",primary["exact"],96),("Correct places",primary["place_hits"],290),
               ("Correct sign",primary["sign"],96),("Correct length",primary["length"],96),
               ("Fresh transfer exact",arm["held"]["exact"],64),
               ("Original joint",arm["primary"]["original"]["joint"],16)]
        for i,(label,value,total) in enumerate(cells):
            if type(value)!=int or not 0<=value<=total:
                raise ValueError("invalid count")
            y=62+54*i
            if not j:
                lines.append(f'<text x="20" y="{y+13}">{label}</text>')
            lines += [f'<rect x="202" y="{y+17*j}" width="420" height="14" fill="#eef2f7"/>',
                      f'<rect x="202" y="{y+17*j}" width="{420*value/total:.2f}" height="14" fill="{color}"/>',
                      f'<text x="635" y="{y+12+17*j}" fill="{color}">{value}/{total}</text>']
    return "\n".join(lines+["</g></svg>"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["audit","review","plot","export"])
    parser.add_argument("--table",type=Path)
    parser.add_argument("--mode",choices=plan.SCOPES)
    parser.add_argument("--approval")
    args=parser.parse_args()
    if args.action=="audit":
        print(json.dumps(historical(),sort_keys=True,indent=2))
    elif args.action=="export":
        print(json.dumps(export(args.mode,args.approval),sort_keys=True,allow_nan=False,indent=2))
    elif args.table is None:
        parser.error("supply a completed public --table")
    elif args.action=="review":
        print(json.dumps(review(json.loads(args.table.read_bytes())),sort_keys=True,indent=2))
    else:
        print(plot(json.loads(args.table.read_bytes())))
