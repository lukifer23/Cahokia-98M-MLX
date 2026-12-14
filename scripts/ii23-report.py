"""Reproduce the II.3 public aggregate from private, ledger-bound paired measurements."""

import json
import runpy
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median

from cahokia.campaign import compute_session
from cahokia.eval.ii23_audit import candidate_depth
from cahokia.eval.temporal import summarize
from cahokia.runtime import ii22, ii23_screen as plan
from cahokia.runtime.resources import ResourceGuard

HERE = Path(__file__).resolve().parent
TOOLS = runpy.run_path(str(HERE/"ii22-report.py"))


def invariant(a,b):
    if a["panel"]!=b["panel"] or a["inputs"]!=b["inputs"]:
        raise ValueError("changed instruments")
    for k in ("documents","repositories"):
        if a[k]!=b[k]:
            raise ValueError("unmarked language changed")
    def cases(x):
        return x["original"]+x["crossed"]+[r for pair in x["actions"] for r in pair]
    direct = 0
    for x,y in zip(cases(a),cases(b),strict=True):
        for k in ("family","required","probability","margin","called","ok","correct","relation"):
            if x[k]!=y[k]:
                raise ValueError(f"pre-return change in {k}")
        if not x["called"]:
            direct+=1
            if (x["exact"],x["terminated"])!=(y["exact"],y["terminated"]):
                raise ValueError("changed direct answer")
    for family,group in a["transfer"].items():
        for x,y in zip(group,b["transfer"][family],strict=True):
            if any(x[k]!=y[k] for k in x if k.endswith(("_value","_canonical","_call"))):
                raise ValueError("writer transfer changed")
    for x,y in zip(a["numbers"],b["numbers"],strict=True):
        if any(x[k]!=y[k] for k in ("root","group","depth")):
            raise ValueError("readout order changed")
        for k in ("missing","copy"):
            if k in x and any(x[k][f]!=y[k][f] for f in ("nll","reply","stop","prob")):
                raise ValueError("unmarked control changed")
    return dict(decisions=len(cases(a)),direct=direct)


def block(rows):
    seconds=sum(r["seconds"] for r in rows)
    return dict(start=rows[0]["step"],end=rows[-1]["step"],seconds=seconds,
                targets=sum(r["targets"] for r in rows),examples=16*len(rows),
                clipped=sum(r["gradient"]>1 for r in rows),
                gradient=median(r["gradient"] for r in rows),
                multiplier=median(min(1,1/(r["gradient"]+1e-6)) for r in rows),
                peak_residual=max(r["max_change"] for r in rows),
                saturated=sum(r["saturated"] for r in rows)/(768*sum(r["targets"] for r in rows)),
                **{k:mean(r[k] for r in rows) for k in ("loss","ce","contrast")})


def decoding(data, old, tok):
    """Post-hoc localization. Compare two valid results on the identical model prefix."""
    from cahokia.eval.ii23_summary import paired
    from cahokia.data.tokenizer import encode_text

    by_size = {}
    rows = []
    for x, ref in zip(TOOLS["selected"](data),old,strict=True):
        if (x["root"],x["group"])!=(ref["root"],ref["group"]):
            raise ValueError("unpaired token sequence")
        j = int(ref["negative"])
        native, swapped = x["native"], x["swapped"]
        gold, foil = (tok.decode(ref[k][j:-1]) for k in ("gold","foil"))
        if (not gold.isdigit() or not foil.isdigit() or len(native["prob"])!=len(ref["gold"])
                or encode_text(tok,("-" if j else "")+gold)!=ref["gold"][:-1]):
            raise ValueError("incorrect target tokenization")

        def hits(response, target, parity=False):
            digits = response["reply"].lstrip("-") if response["integer"] else ""
            return sum((int(a)%2==int(b)%2 if parity else a==b)
                       for a,b in zip(digits[::-1],target[::-1]))

        if hits(native,gold)!=sum(native["places"]) or len(native["places"])!=len(gold):
            raise ValueError("invalid fixed-place score")
        parts = len(ref["gold"])-j-1
        first = tok.decode([ref["gold"][j]])
        key = f"{len(gold)}d_{parts}t"
        entry = by_size.setdefault(key,Counter())
        entry.update(n=1,exact=int(native["exact"]),length=int(native["length"]),
                     initial=int(native["reply"].lstrip("-").startswith(first)),
                     place_n=len(gold),hits=hits(native,gold),parity=hits(native,gold,True))
        rows.append(dict(root=x["root"],p=native["prob"][j],turn=native["stop_p"][j],
                         first_change=native["prob"][j]-swapped["prob"][j],
                         place_response=(hits(native,gold)-hits(swapped,gold)+hits(swapped,foil)-hits(native,foil))/2,
                         parity_response=(hits(native,gold,True)-hits(swapped,gold,True)
                                          +hits(swapped,foil,True)-hits(native,foil,True))/2))
    return dict(by_digits_and_tokens=by_size,paired=paired(rows,lambda r:{k:v for k,v in r.items() if k!="root"}))


def prefix_report(spec, approval, end, old):
    """Compare actual decisions at a shared answer prefix. A supplied token never earns credit."""
    from cahokia.eval.ii23_summary import paired

    source=plan.ROOT/"prefix.json"
    data=plan.read_json(source)
    plan.authenticate(data,plan.REVIEW)
    if (not data["verified"] or data["task"]!="prefix" or data["approval"]!=approval
            or data["generation"]!=end["generation"] or data["panel"]!=spec["base"]["panel"]
            or dict(data["policy"],revision=spec["revision"])!=spec):
        raise ValueError("unpaired prefix review")
    results = {}
    for name in ("before","after"):
        samples=[]
        ranks=[]
        for ref,out in zip(old,data["rows"],strict=True):
            if (out["root"],out["group"])!=(ref["root"],ref["group"]):
                raise ValueError("unpaired prefix")
            start=int(ref["negative"])
            gold,foil,d=ref["gold"],ref["foil"],ref["diff"]
            left,right=((ref["conditions"]["native"],ref["conditions"]["swap"]) if name=="before"
                        else (out["native"],out["swapped"]))
            if name=="after":
                ranks.append(left["rank"])
            a,b=left["choices"],right["choices"]
            rest=0
            remaining=len(gold)>start+2
            if remaining:
                rest=(left["forced"][str(start+1)]["exact"] if name=="before" else left["rest"])
                if rest is None:
                    raise ValueError("missing forced suffix")
            samples.append(dict(root=ref["root"],first=a[start]==gold[start],turn=a[-1]==5,
                                has_suffix=remaining,suffix=rest,first_change=a[start]!=b[start],
                                diff_change=a[d]!=b[d],both=a[d]==gold[d] and b[d]==foil[d],
                                target=a[d]==gold[d],foil=b[d]==foil[d],
                                forced_continuations=sum(x==y for x,y in zip(a[start+1:-1],gold[start+1:-1],strict=True)),
                                continuations=len(gold)-start-2,
                                two_way=left["diff_margin"]>0>right["diff_margin"],
                                margin=left["diff_margin"]-right["diff_margin"]))
        results[name]=dict(n=len(samples),**{k:sum(x[k] for x in samples) for k in samples[0]
                                             if k not in ("root","margin")},
                           margin=paired(samples,lambda r:dict(lift=r["margin"])))
        if ranks:
            results[name].update(median_rank=median(ranks),top_ten=sum(v<=10 for v in ranks))
    return dict(results,ledger=data["ledger_row_id"],sha256=ii22.sha(source),revision=data["policy"]["revision"])


def independent_actions(data):
    from cahokia.eval.ii_support import action_pairs
    roots = Counter()
    both_right = complete = 0
    for ((root, _, _), pair), (a,b) in zip(action_pairs(),data["actions"],strict=True):
        if a["required"] or not b["required"] or pair[0].program or not pair[1].program:
            raise ValueError("wrong action order")
        joint=all(b[k] for k in ("called","ok","correct","exact","terminated"))
        if joint:
            roots[root]+=1
            both_right+=not a["called"]
            complete+=not a["called"] and a["exact"] and a["terminated"]
    return dict(roots=8,successful_roots=len(roots),max_per_root=max(roots.values(),default=0),
                with_correct_routing=both_right,complete=complete)


def additional(spec, approval, end, primary, before):
    from cahokia.data.tokenizer import load_tokenizer
    path=plan.HOME/"data/broad-v1/tokenizer.json"
    if ii22.sha(path)!=spec["base"]["tokenizer"]:
        raise ValueError("tokenizer mismatch")
    tok=load_tokenizer(path)
    module=runpy.run_path(str(HERE/"ii23-transfer.py"))
    old=module["parent"]()
    source=plan.ROOT/"transfer.json"
    extra=plan.read_json(source)
    plan.authenticate(extra,plan.REVIEW)
    if (not extra["verified"] or extra["task"]!="transfer" or extra["approval"]!=approval
            or extra["generation"]!=end["generation"] or extra["panel"]!=spec["base"]["panel"]
            or dict(extra["policy"],revision=spec["revision"])!=spec):
        raise ValueError("unpaired supplemental review")
    def summarize_calls(rows):
        return dict(n=len(rows),**{k:sum(x[k] for x in rows) for k in ("call","correct","exact","joint")})
    depths={}
    for d in (1,2,3):
        rows=[x for x in extra["ordinary"] if x["depth"]==d]
        if len(rows)!=96 or any((x["root"],x["group"])!=(p["root"],p["group"])
                               for x,p in zip(rows,old,strict=True)):
            raise ValueError("misaligned numerical generation")
        depths[d]=dict(**summarize_calls(rows),seconds=sum(x["seconds"] for x in rows),
                       canonical=sum(x["canonical"] for x in rows),
                       canonical_joint=sum(x["canonical"] and x["joint"] for x in rows),
                       turns=sum(x["turn"] for x in rows))
        if d==1:
            fast=rows
        else:
            paired=[]
            for i in range(32):
                group=[(x,y) for x,y in zip(fast,rows,strict=True) if x["root"]==i]
                if len(group)!=3:
                    raise ValueError("incomplete root")
                paired.append(dict(joint=mean(int(y["joint"])-int(x["joint"]) for x,y in group)))
            depths[d].update(interval=summarize(paired,seed="ii23-depth"),
                             **TOOLS["shifts"]([x["joint"] for x in fast],[x["joint"] for x in rows]))
    contrasts=extra["contrasts"]
    controls={}
    for i in range(5):
        rows=[r for r in contrasts["rows"] if r["wording"]==i]
        if sorted(x["root"] for x in rows)!=list(range(32)):
            raise ValueError("missing wording pair")
        if i in (0,1):
            field=("native","neutral")[i]
            for x,y in zip(rows,TOOLS["selected"](primary,"novel"),strict=True):
                if x["root"]!=y["root"] or any(x["native"][k]!=y[field][k] for k in ("nll","reply","stop")):
                    raise ValueError("changed supplied result")
        controls[i]=dict(native=TOOLS["readout"](rows),removed=TOOLS["readout"](rows,"removed",None))
    seen=extra["seen"]
    if Counter(x["step"] for x in seen)!=dict.fromkeys((1,171,342,512),16):
        raise ValueError("incomplete training fit")
    def fit(rows):
        return dict(n=len(rows),exact=sum(r["native"]["exact"] for r in rows),
                    both=sum(r["native"]["exact"] and r["swapped"]["foil_exact"] for r in rows),
                    sign=sum(r["native"]["sign"] for r in rows),
                    length=sum(r["native"]["length"] for r in rows),
                    places=sum(sum(r["native"]["places"]) for r in rows),
                    target_places=sum(len(r["native"]["places"]) for r in rows))
    return dict(prefix=prefix_report(spec,approval,end,old),
                actions=independent_actions(primary),
                seen_by_digits={n:fit([x for x in seen if len(x["native"]["places"])==n]) for n in range(1,6)},
                before=decoding(before,old,tok),after=decoding(primary,old,tok),
                ledger=extra["ledger_row_id"],sha256=ii22.sha(source),revision=extra["policy"]["revision"],
                peak=extra["peak"],wording=contrasts["wording"],controls=controls,
                seen={k:fit([x for x in seen if x["kind"]==k or k=="all"])
                      for k in ("all","sign","magnitude","stop")},
                parent_standard=summarize_calls([x["ordinary"] for x in old]),depths=depths)


def snapshot(row):
    return {k:row[k] for k in ("manifest","digest","seconds","step")}


def report():
    from cahokia.training.checkpoint import verify_generation
    spec = plan.read_json(plan.ROOT/"qualify.json")["policy"]
    if spec!=plan.policy(spec["revision"]):
        raise ValueError("incompatible registration")
    approval=ii22.sha(plan.ROOT/"operator.json")
    # Further broad charges close admission permanently. Reproduction of this already
    # published study may verify its exact, pinned receipts without reopening admission.
    if any(r[1]==plan.TRAIN and r[0]>321 for r in plan.history()):
        archive=ii22.ROOT/"docs/figures/ii23-screen.json"
        if ii22.sha(archive)!="003686735ed489014da852851b353918ef7f18e80c115613e489a267f7eefd2b":
            raise ValueError("changed historical evidence")
        published=plan.read_json(archive)
        if (published["policy"]!=spec or published["approval"]!=approval
                or plan.read_json(plan.ROOT/"operator.json")!=plan.authorization(spec)
                or [r[0] for r in plan.history() if r[1]==plan.TRAIN and r[0]<=321]!=[312,313]):
            raise ValueError("changed closed-screen provenance")
        for name,entry in published["evidence"].items():
            if ii22.sha(plan.ROOT/(name+".json"))!=entry["sha256"]:
                raise ValueError("changed archived receipt")
        proof,end=[plan.receipt(name,plan.TRAIN,spec) for name in ("proof","continue")]
        if end["restored"]!=proof["generation"] or end["stop"]!="step-limit":
            raise ValueError("incomplete closed screen")
    else:
        proof,end=plan.admission("review",spec,approval)
    q=plan.receipt("qualify",plan.REVIEW,spec)
    final=plan.receipt("review",plan.REVIEW,spec)
    pin=plan.ROOT/"pins/ii23-readout"
    state=verify_generation(pin)
    if (final["generation"]!=end["generation"] or ii22.sha(pin/"complete.json")!=end["generation"]["manifest"]
            or state["state_digest"]!=end["generation"]["digest"] or state["approval"]!=approval
            or state["policy"]!=spec or final["approval"]!=approval or state["update"]!=plan.COUNT
            or state["ledger"]!=end["ledger_row_id"] or state["rows"]!=16*plan.COUNT
            or state["targets_seen"]!=end["targets"] or state["next_depth"] is not None):
        raise ValueError("pin mismatch")
    rows=proof["rows"]+end["rows"]
    for session in (proof,end):
        with (plan.ROOT/(session["task"]+".jsonl")).open() as f:
            if list(map(json.loads,f))!=session["rows"]:
                raise ValueError("changed step log")
    if (len(rows)!=512 or sum(r["targets"] for r in rows)!=26830 or
            any(r["step"]!=i+1 or r["depth"]!=candidate_depth(i) or r["lr"]!=.001*min(1.,(i+1)/32)
                for i,r in enumerate(rows))):
        raise ValueError("exposure mismatch")
    parent=runpy.run_path(str(HERE/"ii23.py"))["retained"](0)
    if (parent["ledger_row_id"]!=spec["baseline_review"] or parent["size"]!=spec["solver"]
            or any(parent[k]!=spec["base"][k] for k in ("manifest","state","update","tokenizer"))):
        raise ValueError("unmatched parent checkpoint")
    a=parent["result"]
    b=final["result"]
    stable=invariant(a,b)
    old,new=map(TOOLS["aggregate"],(a,b))
    intervals=TOOLS["movement"](a,b)
    transitions=TOOLS["transitions"](a,b)
    gates=TOOLS["gates"](old,new,intervals,transitions)
    # II.3 specifies the actual calibrated parent, not a rounded historical BPB.
    def bpb(arm, key):
        table=arm["language"] if key=="language" else arm["language"]["by_domain"]["code"]
        return table["bits_per_original_byte"]
    for key in ("language","python"):
        gates["retention"][key]=bpb(new,key)<=bpb(old,key)*1.02
    gates["integration"]["clock_preserved"]=new["families"]["clock"]["exact"]>=2
    gates["integration"]["temporal_net"]=transitions["temporal"]["corrections"]-transitions["temporal"]["regressions"]>=2
    extra=additional(spec,approval,end,b,a)
    gates["supplied_depth_net_two"]=gates.pop("useful_depth")
    gates["joint_depth_interval"]=any(extra["depths"][d]["interval"]["joint"][1]>0 for d in (2,3))
    for item, data in ((old,a),(new,b)):
        item["original"]["direct_numeric_uncalled"]=sum(
            r["exact"] and not r["called"] for r in data["original"] if not r["required"] and r["family"]!="clock")
        for k, group in data["transfer"].items():
            for f in ("base_joint","edit_joint"):
                item["transfer"][k][f]=sum(x[f] for x in group)
    docs={k:TOOLS["documents"](a[k],b[k]) for k in ("documents","repositories")}
    select=TOOLS["selected"]
    fast=select(b,"novel",1)
    depth={}
    for d in (2,3):
        differences=[dict(exact=int(y["native"]["exact"])-int(x["native"]["exact"]))
                     for x,y in zip(fast,select(b,"novel",d),strict=True)]
        depth[d]=summarize(differences,seed="ii23-novel-depth")
    by_id={r[0]:r for r in plan.history()}
    evidence={}
    for session in (q,proof,end,final):
        k=session["task"]
        i=session["ledger_row_id"]
        evidence[k]=dict(ledger=i,seconds=by_id[i][3],sha256=ii22.sha(plan.ROOT/(k+".json")),
                         peak=session["peak"],max_cache=max(r["full"] for r in session["controls"]["cache"])
                         if "controls" in session else None)
    extra["prefix"]["seconds"]=by_id[extra["prefix"]["ledger"]][3]
    extra["seconds"]=by_id[extra["ledger"]][3]
    charged=evidence["proof"]["seconds"]+evidence["continue"]["seconds"]
    if (charged>=plan.LIMIT or end["saves"][-1]!=end["generation"]
            or [s["step"] for s in end["saves"]]!=[2,*range(32,plan.COUNT+1,32)]):
        raise ValueError("missing restart coverage or overspend")
    samples=proof["resources"]+end["resources"]
    timing=dict(charged=charged,examples_per_second=8192/charged,labels_per_second=26830/charged,
                seconds_per_batch=mean(r["seconds"] for r in rows),max_ratio=max(end["timing"]),
                saves_seconds=sum(r["seconds"] for r in proof["saves"]+end["saves"]),
                peak_swap=max(r["swap_used_mib"] for r in samples),
                min_free_percent=min(r["memory_free_percent"] for r in samples),
                thermal=sum(r["thermal_warning"] for r in samples))
    return dict(policy=spec,approval=approval,evidence=evidence,proof=snapshot(proof["generation"]),
                restore_match=end["restored"]==proof["generation"],covering=snapshot(end["saves"][0]),
                final=snapshot(end["generation"]),supplement=extra,input_hash=b["inputs"],support=q["support"],
                novel_foil_hits=q["novel_foil_hits"],leakage=q["leakage"],stable=stable,
                steps=block(rows),blocks=[block(rows[i:i+32]) for i in range(0,512,32)],
                depth_counts=dict(Counter(r["depth"] for r in rows)),timing=timing,
                documents=docs,before=old,after=new,paired=intervals,transitions=transitions,
                depth_vs_fast=depth,gates=gates,reader_pass=all(gates["reader"].values()),
                integrated_pass=all(all(gates[k].values()) for k in ("reader","retention","integration")))


if __name__=="__main__":
    if plan.allowance(False)<40 or plan.status("cahokia-ii")["worker_lock_held"]:
        raise RuntimeError("review unavailable")
    with compute_session(plan.REVIEW) as remaining:
        start=time.monotonic()
        guard=ResourceGuard(plan.HOME,interval=0,power_telemetry_only=True)
        if remaining<40 or guard.sample()[1]:
            raise RuntimeError("resource guard")
        result=report()
        if guard.sample()[1] or time.monotonic()-start>30:
            raise RuntimeError("resource or time guard")
        print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
