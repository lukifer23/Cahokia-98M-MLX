"""One explicitly approved stage per fresh process. No operator receipt is created here."""

import argparse
import json
import os
import runpy
import time
from pathlib import Path

from cahokia.data import ii23b as target, ii23b_stream as stream
from cahokia.runtime import ii22, ii23_screen as screen, ii23b as plan

HERE = Path(__file__).resolve().parent
ORIGINAL = runpy.run_path(str(HERE/"ii23-screen.py"))


def next_identity(data, index):
    if index==stream.COUNT:
        return None
    return ii22.fingerprint([index,stream.depth(index),data["batches"][index]])


def validate_restore(state, arm, data, step, rate):
    expected=dict(arm=arm, rendering=target.POLICIES[arm], semantic=data["public"]["semantic"],
                  next_example=next_identity(data,step), update=step, rows=step*16, rate=rate)
    if any(state[k]!=value for k,value in expected.items()):
        raise ValueError("incompatible rendering, rate or continuation")


def run(task, mode, token):
    if HERE.parent!=ii22.ROOT:
        raise RuntimeError("run against this checkout's src directory")
    with plan.session(mode,task,token) as (record, check, prior):
        if task=="report":
            exporter=runpy.run_path(str(HERE/"ii23b-report.py"))
            record["public"]=exporter["report"](prior,mode,check)
            record["passed"]=True
            return
        import mlx.core as mx
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.eval import ii23_late, ii23_pairs, ii_readout_panel
        from cahokia.eval.ii_readout_cache import compare
        from cahokia.training import ii23 as runtime
        from cahokia.training.checkpoint import save_checkpoint, verify_generation, generations
        from cahokia.training.ii import state_digest
        from cahokia.training.milestones import pin_checkpoint

        spec=record["policy"]
        frozen=spec["frozen"]
        base,tok,state,baseline,verify=ORIGINAL["restore_base"]({"policy":frozen},check)
        engine=DecimalEngine()
        targets=target.Targets(tok)
        previous=screen.read_json(plan.HISTORICAL)
        pin=screen.ROOT/"pins/ii23-readout"
        if (verify_generation(pin)["state_digest"]!=previous["final"]["digest"]
                or ii22.sha(pin/"complete.json")!=previous["final"]["manifest"]
                or ii22.sha(screen.ROOT/"qualify.json")!=previous["evidence"]["qualify"]["sha256"]):
            raise ValueError("unrecognized historical release")
        if task=="prepare":
            data=stream.build(tok,engine,check,screen.read_json(screen.AUDIT)["pairs"])
            screen.immutable(plan.DATA,data)
            record.update(dataset=ii22.sha(plan.DATA),support=data["public"])
            verify()
            check()
            record["passed"]=True
            return

        arm,job=task.split("-")
        root=plan.ROOT/arm
        roll=root/"rolling"
        data=screen.read_json(plan.DATA)
        if data["public"]!=prior["prepare"]["support"]:
            raise ValueError("dataset fingerprint mismatch")
        record.update(arm=arm,rendering=target.POLICIES[arm],dataset=prior["prepare"]["dataset"])
        adapter,opt=runtime.initialize()
        initial=state_digest(adapter,opt)
        if (initial!=screen.read_json(screen.ROOT/"qualify.json")["initial"]
                or opt.step.item()!=0 or ii23_late.SEED!=spec["seed"]):
            raise ValueError("adapter initialization differs")
        record.update(initial=initial,inventory=adapter.parameter_inventory())
        model=runtime.Readout(base,adapter)

        def inputs(i):
            return target.tensors(stream.batch(targets,engine,stream.examples(data,i),arm))

        def probe(i):
            tensors=inputs(i)
            g,row=runtime.differentiate(base,adapter,tensors,stream.depth(i))
            return dict(identity=next_identity(data,i),depth=stream.depth(i),loss=row["loss"],
                        norms=[mx.linalg.norm(g[k]).item() for k in ("down","up")])

        def qualify():
            identity,trials=ii_readout_panel.panel(tok,check)
            if identity!=baseline["panel"]:
                raise ValueError("changed readout sample")
            record["controls"]=runtime.checks(base,adapter,tok,engine,trials,check)
            record["alignment"]=[]
            for d in (1,2,3):
                i=next(j for j in range(32) if stream.depth(j)==d)
                batch=stream.examples(data,i)
                tensors=inputs(i)
                x,y,mask,clock,pos,returns,at=tensors
                if not mx.array_equal(mask,ii23_late.positions(x,pos,returns)>=0).item():
                    raise ArithmeticError("incorrect mask")
                # Compare the writer under equal-shaped passes. Future answer IDs may differ.
                other=target.tensors(stream.batch(targets,engine,batch,"B" if arm=="A" else "A"))
                def writer(t):
                    return model.forward(t[0],d,clock=t[3],positions=t[4],returns=t[5])[1]
                if not mx.array_equal(writer(tensors),writer(other)).item():
                    raise ArithmeticError("labels altered the writer")
                if arm=="A":
                    legacy=ii23_pairs.serial.materialize(tok,engine,batch)
                    if any(not mx.array_equal(a,b).item() for a,b in zip(tensors[:6],legacy[:6],strict=True)):
                        raise ArithmeticError("canonical tensor mismatch")
                evidence=[]
                for j in (0,1,12,13):
                    r=compare(model,tensors,j,d,precision="bf16",sequential=False)
                    if (not r["passed"] or r["active_positions"]!=pos[j].item()+mx.sum(mask[j]).item()
                            or int(y[j,r["active_positions"]-1].item())!=target.TURN):
                        raise ArithmeticError("cached serialization mismatch")
                    evidence.append(r)
                if job=="qualify":
                    result=probe(i)
                    h=base.hidden(x,d,clock=clock,positions=pos,returns=returns)
                    actual=model.hidden(x,d,clock=clock,positions=pos,returns=returns)
                    expected=sum(ii23_pairs.score(base.logits(h),y,mask,at)).item()
                    if (not mx.array_equal(h,actual).item() or result["loss"]!=expected
                            or result["norms"][0]!=0 or not result["norms"][1]>0):
                        raise ArithmeticError("initial residual, gradient or CE mismatch")
                record["alignment"].extend(evidence)
                check()

        if job in ("continue","review"):
            source=prior[arm+("-proof" if job=="continue" else "-continue")]
            start=time.monotonic()
            metadata=ORIGINAL["restore"](adapter,opt,spec,token,source,root=roll)
            validate_restore(metadata,arm,data,source["steps"],opt.learning_rate.item())
            record.update(restored=source["generation"],restore_seconds=time.monotonic()-start)
            if job=="continue":
                if source["steps"]!=1 or probe(1)!=source["next_probe"]:
                    raise ArithmeticError("next-example loss or gradient mismatch")
                record["parity"]=True

        if job=="qualify":
            qualify()
            if state_digest(adapter,opt)!=initial:
                raise ArithmeticError("qualification mutated trainable state")
        elif job=="review":
            from cahokia.eval.ii23b import evaluate
            check_pin=root/"pins"/"readout"
            if (source["steps"]!=512 or ii22.sha(check_pin/"complete.json")!=source["generation"]["manifest"]
                    or verify_generation(check_pin)!=metadata
                    or [verify_generation(p)["update"] for p in generations(roll)]!=[512,480]):
                raise ValueError("incorrect endpoint or rotation")
            qualify()
            record["result"]=evaluate(model,targets,engine,state,baseline,data,check)
            if state_digest(adapter,opt)!=source["generation"]["digest"]:
                raise ArithmeticError("evaluation mutated trainable state")
        else:
            proof=job=="proof"
            if proof and root.exists():
                raise FileExistsError("used arm")
            root.mkdir(exist_ok=True)
            rows=[] if proof else prior[arm+"-proof"]["rows"].copy()
            saves=[]
            timing=[]
            def save():
                step=opt.step.item()
                if step!=len(rows):
                    raise ArithmeticError("step mismatch")
                digest=state_digest(adapter,opt)
                meta=dict(phase="ii23b",arm=arm,rendering=target.POLICIES[arm],approval=token,
                          ledger=record["ledger_row_id"],policy=spec,semantic=data["public"]["semantic"],
                          update=step,targets_seen=sum(r["targets"] for r in rows),rows=16*step,
                          next_example=next_identity(data,step),state_digest=digest,rate=opt.learning_rate.item(),
                          next_depth=stream.depth(step) if step<512 else None)
                begin=time.monotonic()
                path=save_checkpoint(roll,adapter,opt,meta)
                saves.append(dict(step=step,name=path.name,manifest=ii22.sha(path/"complete.json"),
                                  digest=digest,seconds=time.monotonic()-begin))
            with (root/(job+".jsonl")).open("x") as log:
                for i in range(len(rows),1 if proof else 512):
                    stop=check(boundary=True)
                    if stop:
                        if rows and (not saves or saves[-1]["step"]!=len(rows)):
                            save()
                        raise RuntimeError(stop)
                    start=time.monotonic()
                    tensors=inputs(i)
                    mx.eval(tensors)
                    profile=dict(prepare=time.monotonic()-start)
                    row=runtime.update(base,adapter,opt,tensors,i,profile=profile)
                    rows.append(row)
                    if i in (0,1) or (i+1)%32==0:
                        save()
                    row.update(profile=profile,seconds=time.monotonic()-start)
                    print(json.dumps(row,allow_nan=False),file=log,flush=True)
                    ratio=screen.latency(rows)
                    if ratio is not None:
                        timing.append(ratio)
                        if ratio>1.05:
                            print("Investigate matched latency",i+1,ratio,flush=True)
                        if len(timing)>=2 and min(timing[-2:])>1.10:
                            raise RuntimeError("sustained matched slowdown")
            record.update(steps=len(rows),targets=sum(r["targets"] for r in rows),
                          rows=rows if proof else rows[1:],generation=saves[-1],saves=saves,timing=timing)
            if proof:
                record["next_probe"]=probe(1)
            else:
                if (record["targets"]!=data["public"]["counts"]["labels"][arm]
                        or saves[0]["step"]!=2 or saves[-1]["step"]!=512):
                    raise ArithmeticError("invalid exposure")
                pin_checkpoint(roll,root/"pins","readout",update=512)
        verify()
        check()
        record["passed"]=True


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--mode",required=True,choices=plan.SCOPES)
    parser.add_argument("--approval",required=True)
    args=parser.parse_args()
    run(args.task,args.mode,args.approval)
