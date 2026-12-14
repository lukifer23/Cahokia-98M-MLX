"""Read-only supplemental decisions. Training labels never enter ordinary generation."""

import math
import runpy
from dataclasses import replace

from cahokia.data import ii23b as target, ii23b_stream as stream
from cahokia.data.chat import user_prompt_ids
from cahokia.eval import ii_readout_panel as panel
from cahokia.runtime import ii22, ii23_screen as screen


def teacher(model, targets, case, other, vector, policy, historical=None):
    """Score both strings at one fixed representation, including turn and all vocabulary rows."""
    import mlx.core as mx
    from cahokia.eval import ii23_late, ii_readout
    from cahokia.eval.ii23_probe import rollout

    tok=targets.tok
    ids=user_prompt_ids(tok,case.text)
    gold,foil=[targets.render(c.answer,policy) for c in (case,other)]
    start=int(case.answer.startswith("-"))
    k=target.legacy.decision(gold,foil)
    clock=mx.array([case.clock.features()])
    xs=mx.array([ids+[6]+list(gold[:-1])])
    pos=mx.array([len(ids)])
    payload=mx.array([vector])
    h,w=model.forward(xs,2,clock=clock,positions=pos,returns=payload)
    logits=model.logits(h)[:,len(ids):]
    z=logits[0].astype(mx.float32)
    nll=mx.sum(mx.fast.cross_entropy(logits,mx.array([list(gold)]))).item()
    probs=mx.softmax(z,axis=-1)[mx.arange(len(gold)),mx.array(list(gold))].tolist()
    if (not math.isfinite(nll) or historical is not None and
            (probs!=historical["prob"] or abs(nll-historical["nll"])>1e-4)):
        raise ArithmeticError("teacher-forced score mismatch")
    alt=ii_readout.conditional(model,2,ids,list(foil),clock,vector,cache_check=False)
    winners=mx.argmax(z,axis=-1).tolist()
    rank=(1+mx.sum(z[start]>z[start,gold[start]])+
          mx.sum(z[start,:gold[start]]==z[start,gold[start]])).item()
    step=ii23_late.positions(xs,pos,payload)
    residual=ii23_late.condition(model.adapter.maps(),mx.zeros(h.shape),payload,step)[0,len(ids):]
    suffix=None
    if len(gold)>start+2:
        text,stop=rollout(model,tok,ids,clock,vector,gold[:start+1])
        suffix=text==tok.decode(list(gold[start+1:-1])) and stop=="turn"
    return w,dict(first=winners[start]==gold[start],rank=rank,prob=probs[start],suffix=suffix,
                  next_n=len(gold)-start-2,labels=len(gold),nll=nll,margin=alt["nll"]-nll,
                  next_hits=sum(a==b for a,b in zip(winners[start+1:-1],gold[start+1:-1],strict=True)),
                  turn=winners[-1]==5,correct=winners[k]==gold[k],other=winners[k]==foil[k],
                  gap=(z[k,gold[k]]-z[k,foil[k]]).item(),
                  saturated=mx.mean((mx.abs(residual)>=.24).astype(mx.float32)).item())


def contrast(model,targets,engine,t,observed,check):
    import mlx.core as mx
    result={}
    a,b=(panel.verified(engine,c).features() for c in (t.case,t.foil))
    if a[30:]!=b[30:] or a==b:
        raise ValueError("confounded magnitude contrast")
    for key,policy in target.POLICIES.items():
        frozen=None
        conditions={}
        for label,vector in (("native",a),("swapped",b)):
            ref=observed[label] if policy==target.BPE else None
            writer,score=teacher(model,targets,t.case,t.foil,vector,policy,ref)
            if frozen is not None and not mx.array_equal(frozen,writer).item():
                raise ArithmeticError("future label or return affected writer")
            frozen=writer
            conditions[label]=score
            check()
        result[key]=conditions
    return result


def features_of(answer):
    s=answer.lstrip("-")
    return dict(digits=len(s),internal_zero="0" in s[1:-1],
                trailing_zero=len(s)>1 and s.endswith("0"),repeated=len(set(s))<len(s))


def evaluate(model,targets,engine,state,baseline,data,check):
    from cahokia.eval.ii import generate
    from cahokia.eval.ii22_review import measure, controls
    from cahokia.eval.ii_readout import score
    tok=targets.tok
    original=measure(model,screen.HOME/"data/broad-v1",tok,engine,state,check)
    report=runpy.run_path(str(ii22.ROOT/"scripts/ii23-report.py"))
    stable=report["invariant"](baseline,original)
    tools=report["TOOLS"]
    rows=tools["selected"](original)
    identity,trials=panel.panel(tok,check)
    if identity!=panel.FROZEN:
        raise ValueError("changed arithmetic controls")
    old=runpy.run_path(str(ii22.ROOT/"scripts/ii23-transfer.py"))["parent"]()
    primary=[t for t in trials if t.group in panel.PRIMARY]
    decisions=[]
    generated=[]
    for t,r,parent in zip(primary,rows,old,strict=True):
        if any((x["root"],x["group"])!=(t.root,t.group) for x in (r,parent)):
            raise ValueError("primary order changed")
        c=t.case
        for d in ((1,2,3) if t.root%2==0 else (3,2,1)):
            out=generate(model,tok,engine,c.text,c.clock,d)
            call=out["program"] is not None
            result=out["execution"]
            good=bool(call and result and result["status"]=="ok" and str(result["value"])==c.answer)
            exact=out["stop"]=="turn" and out["answer"]==c.answer
            if d==2 and (call,good)!=(parent["ordinary"]["call"],parent["ordinary"]["correct"]):
                raise ArithmeticError("changed pre-return decision")
            generated.append(dict(root=t.root,group=t.group,depth=d,call=call,correct=good,
                                  executed=bool(result and result["status"]=="ok"),exact=exact,
                                  canonical=out["program"]==c.program,turn=out["stop"]=="turn",
                                  joint=good and exact,seconds=out["seconds"]))
            check()
        decisions.append(contrast(model,targets,engine,t,r,check))

    extra=controls(model,tok,engine,check)
    if not all(x["passed"] for x in extra["cache"]):
        raise ArithmeticError("failed wording control cache")
    seen=[]
    for i,j in data["fit"]:
        batch=stream.examples(data,i)
        row=batch[j]
        features=panel.verified(engine,row.case).features()
        c=replace(row.case,text=row.neutral)
        val=score(model,tok,c,batch[j^1].case,2,features)
        seen.append(dict(step=i,slot=j,depth=stream.depth(i),**features_of(c.answer),**val))
        check()

    held=[]
    if ii22.fingerprint(data["transfer"])!=data["public"]["transfer"]:
        raise ValueError("transfer changed")
    for t in data["transfer"]:
        c,f=stream.event(t["case"]),stream.event(t["foil"])
        a,b=(panel.verified(engine,x).features() for x in (c,f))
        if a==b or a[30:]!=b[30:]:
            raise ValueError("unmatched transfer")
        held.append(dict(root=t["root"],**features_of(c.answer),
                         native=score(model,tok,c,f,2,a),swapped=score(model,tok,c,f,2,b)))
        check()
    return dict(original=original,stable=stable,decisions=decisions,autonomous=generated,
                wording=extra["rows"],seen=seen,held=held)
