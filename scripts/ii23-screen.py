"""One closed late-readout screen on the retained II.1 weights. See docs/training-plan.md."""

import argparse
import json
import os
import runpy
import time
from pathlib import Path

from cahokia.runtime import ii22, ii23_screen as plan
from cahokia.runtime.supervisor import read_json

HERE = Path(__file__).resolve().parent
ROOT = plan.ROOT
DATA = plan.HOME/"data/broad-v1"
PIN = "ii23-readout"


def restore_base(record, check):
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from cahokia.data.stream import read_parts
    from cahokia.model.ii import CahokiaII, IIConfig
    from cahokia.optim import optimizer_for
    from cahokia.training.ii import state_digest

    old = runpy.run_path(str(HERE/"ii23.py"))
    parent, endpoint = [old["retained"](i) for i in range(2)]
    base,state,tok = old["authenticate"](0,parent)
    _,last,_ = old["authenticate"](1,endpoint)
    policy = record["policy"]
    for row,key in ((parent,"base"),(endpoint,"predecessor")):
        if any(row[k]!=policy[key][k] for k in ("manifest","state","update","tokenizer")):
            raise ValueError("unexpected retained identity")
    if (state["dataset_prefix_sha256"]!=last["dataset_prefix_sha256"]
            or [p.digest for p in read_parts(DATA)]!=state["dataset_prefix_sha256"]
            or (state["next_source_cursor"],state["next_event_cursor"])!=(policy["model_text"],policy["model_events"])
            or (last["next_source_cursor"],last["next_event_cursor"])!=(policy["historical_text"],policy["historical_events"])
            or parent["ledger_row_id"]!=policy["baseline_review"] or mx.__version__!=state["mlx"]):
        raise ValueError("changed input, cursor or MLX version")
    checkpoint = plan.HOME/"checkpoints/managed-cahokia-ii"
    if ii22.sha(checkpoint/(checkpoint/"latest").read_text().strip()/"complete.json")!=endpoint["manifest"]:
        raise ValueError("broad training has advanced")
    model = CahokiaII(IIConfig(**state["model"]))
    model.set_delta_size(16)
    opt = optimizer_for(model,state["recipe"],state["ns_steps"])
    model.load_weights(str(base/"model.safetensors"))
    opt.state = tree_unflatten(list(mx.load(str(base/"optimizer.safetensors")).items()))
    def verify():
        if (state_digest(model,opt)!=parent["state"]
                or any(g.step.item()!=76804 for g in opt.optimizers)):
            raise ArithmeticError("frozen base or optimizer changed")
    verify()
    check()
    return model,tok,state,parent["result"],verify


def qualify(runtime,model,tok,engine,held,trials,adapter,opt,record,check):
    import mlx.core as mx
    from cahokia.compute.integers import strict_literals
    from cahokia.training.ii import state_digest
    from cahokia.eval import ii23_pairs as pairs

    support = pairs.support(tok,engine,held,check)[plan.COUNT]
    if support["sha256"]!=plan.PREFIX:
        raise ValueError("changed teaching stream")
    values,programs=set(),set()
    for i in range(plan.COUNT):
        rows,_ = pairs.pairs(i,tok,held[0])
        for row in rows:
            c = row.case
            values.add(int(c.answer))
            programs.add((c.program,strict_literals(c.text)))
    leakage = sum(int(t.case.answer) in values for t in trials if t.group in ("novel","reserved"))
    leakage += sum((t.case.program,strict_literals(t.case.text)) in programs for t in trials
                   if t.group in ("recomposed","novel","reserved"))
    if leakage:
        raise ValueError("training and transfer overlap")
    record.update(initial=state_digest(adapter,opt),support=support,leakage=leakage,
                  novel_foil_hits=sum(int(t.foil.answer) in values for t in trials if t.group=="novel"))
    record["controls"]=runtime.checks(model,adapter,tok,engine,trials,check)
    record["gradient"]=[]
    for i,depth in enumerate((1,2,3)):
        data = pairs.inputs(tok,engine,i,held[0])
        g, row = runtime.differentiate(model,adapter,data,depth)
        if mx.linalg.norm(g["down"]).item()!=0 or not mx.linalg.norm(g["up"]).item()>0:
            raise ArithmeticError("wrong gradient path")
        x,y,mask,clock,pos,payload,at = data
        h = model.hidden(x,depth,clock=clock,positions=pos,returns=payload)
        if sum(pairs.score(model.logits(h),y,mask,at)).item()!=row["loss"]:
            raise ArithmeticError("initial loss changed")
        record["gradient"].append(row)
        check()
    if state_digest(adapter,opt)!=record["initial"]:
        raise ArithmeticError("qualification modified state")


def restore(adapter,opt,spec,token,session):
    from cahokia.training.checkpoint import restore_checkpoint,verify_generation,generations
    from cahokia.training.ii import state_digest
    expected = session["generation"]
    path = plan.ROLL/expected["name"]
    if (path!=generations(plan.ROLL)[0] or path.name!=(plan.ROLL/"latest").read_text().strip()
            or expected["manifest"]!=ii22.sha(path/"complete.json")):
        raise ValueError("rolling pointer mismatch")
    state = verify_generation(path)
    from cahokia.eval.ii23_audit import candidate_depth
    step = session["steps"]
    if (state["rows"]!=16*step or state["next_depth"]!=(candidate_depth(step) if step<plan.COUNT else None)
            or state["policy"]!=spec or state["approval"]!=token or state["update"]!=session["steps"]
            or state["targets_seen"]!=session["targets"] or state["ledger"]!=session["ledger_row_id"]
            or state["state_digest"]!=expected["digest"]):
        raise ValueError("changed successor state")
    selected,metadata=restore_checkpoint(plan.ROLL,adapter,opt,state)
    if (selected!=path or metadata!=state or state_digest(adapter,opt)!=expected["digest"]
            or opt.step.item()!=state["update"]):
        raise ArithmeticError("inexact adapter restore")
    return state


def train(runtime,model,tok,engine,held,trials,adapter,opt,record,prior,check,verify):
    import mlx.core as mx
    from cahokia.training.checkpoint import save_checkpoint
    from cahokia.training.ii import state_digest
    from cahokia.eval.ii23_audit import candidate_depth
    from cahokia.eval import ii23_pairs as pairs

    proof = record["task"]=="proof"
    spec = record["policy"]
    targets = 0
    if prior:
        state = restore(adapter,opt,spec,record["approval"],prior[-1])
        targets = state["targets_seen"]
        record["restored"]=prior[-1]["generation"]
        record["controls"]=runtime.checks(model,adapter,tok,engine,trials,check)
    else:
        if state_digest(adapter,opt)!=read_json(ROOT/"qualify.json")["initial"]:
            raise ArithmeticError("initialization changed")
    rows = []
    timing = []
    saves = []
    def save(step):
        digest=state_digest(adapter,opt)
        metadata=dict(phase="ii23-late",policy=spec,approval=record["approval"],ledger=record["ledger_row_id"],
                      update=step,targets_seen=targets,rows=step*16,state_digest=digest,
                      next_depth=candidate_depth(step) if step<plan.COUNT else None)
        start=time.monotonic()
        path=save_checkpoint(plan.ROLL,adapter,opt,metadata)
        saves.append(dict(name=path.name,digest=digest,manifest=ii22.sha(path/"complete.json"),
                          step=step,seconds=time.monotonic()-start))

    if prior:
        rows.extend(prior[-1]["rows"])
    with (ROOT/f'{record["task"]}.jsonl').open("x") as log:
        for i in range(len(rows),1 if proof else plan.COUNT):
            stop = check(boundary=True)
            if stop:
                break
            start=time.monotonic()
            data=pairs.inputs(tok,engine,i,held[0])
            row=runtime.update(model,adapter,opt,data,i)
            targets+=row["targets"]
            if i in (0,1) or (i+1)%32==0:
                save(i+1)
            row["seconds"]=time.monotonic()-start
            rows.append(row)
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if len(rows)%32==0:
                ratio=plan.latency(rows)
                if ratio is not None:
                    timing.append(ratio)
                print("step",i+1,"loss",round(row["loss"],3),"relative time",ratio,flush=True)
                if len(timing)>=2 and min(timing[-2:])>1.1:
                    stop="latency"
                    break
        else:
            stop="restore-proof" if proof else "step-limit"
    step=opt.step.item()
    if not rows or step!=len(rows) or (not proof and step<=1):
        raise RuntimeError("no fresh applied step")
    if not saves or saves[-1]["step"]!=step:
        save(step)
    verify()
    record.update(stop=stop,steps=step,targets=targets,rows=rows if proof else rows[1:],
                  timing=timing,saves=saves,generation=saves[-1])
    if not proof and stop=="step-limit":
        from cahokia.training.milestones import pin_checkpoint
        if targets!=read_json(ROOT/"qualify.json")["support"]["counts"]["tokens"]:
            raise ArithmeticError("incorrect assistant denominator")
        pin_checkpoint(plan.ROLL,ROOT/"pins",PIN,update=step)
        if ii22.sha(ROOT/"pins"/PIN/"complete.json")!=saves[-1]["manifest"]:
            raise ArithmeticError("wrong pinned state")


def run(task,token):
    with plan.session(task) as (record,check):
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.eval import ii_readout_panel as panel, ii_serialization as serial
        from cahokia.training import ii23 as runtime
        from cahokia.training.ii import state_digest
        spec=record["policy"]
        prior=[]
        if task!="qualify":
            prior=plan.admission(task,spec,token)
            record["approval"]=token
        model,tok,state,history,verify=restore_base(record,check)
        engine=DecimalEngine()
        adapter,opt=runtime.initialize()
        identity,trials=panel.panel(tok,check)
        if identity!=history["panel"] or identity!=spec["base"]["panel"]:
            raise ValueError("panel changed")
        if task=="review":
            from cahokia.eval.ii22_review import measure
            restore(adapter,opt,spec,token,prior[-1])
            if ii22.sha(ROOT/"pins"/PIN/"complete.json")!=prior[-1]["generation"]["manifest"]:
                raise ValueError("incorrect milestone")
            from cahokia.training.checkpoint import verify_generation
            verify_generation(ROOT/"pins"/PIN)
            record["generation"]=prior[-1]["generation"]
            record["controls"]=runtime.checks(model,adapter,tok,engine,trials,check)
            record["result"]=measure(runtime.Readout(model,adapter),DATA,tok,engine,state,check)
            if (record["result"]["inputs"]!=history["inputs"]
                    or state_digest(adapter,opt)!=record["generation"]["digest"]):
                raise ArithmeticError("review identity mismatch")
        else:
            held=serial.exclusions(tok,check)
            if task=="qualify":
                qualify(runtime,model,tok,engine,held,trials,adapter,opt,record,check)
            else:
                return train(runtime,model,tok,engine,held,trials,adapter,opt,record,prior,check,verify)
        verify()


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["qualify","authorize","proof","continue","review"])
    parser.add_argument("--approval")
    parser.add_argument("--consent")
    args=parser.parse_args()
    if args.task=="authorize":
        if args.consent!=plan.SCOPE or any(r[1]==plan.TRAIN for r in plan.history()):
            raise ValueError("requires explicit, unused approval")
        data=plan.authorization(plan.policy(ii22.revision()))
        plan.immutable(ROOT/"operator.json",data)
        print(ii22.sha(ROOT/"operator.json"))
    else:
        run(args.task,args.approval)
