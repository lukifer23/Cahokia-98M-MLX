"""Budgeted II.3 diagnostics. No optimizer steps, worker admission or pin changes."""
import argparse
import json
import runpy
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from cahokia.campaign import artifact_home, compute_session, previous_phase_seconds
from cahokia.runtime import ii22
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.runtime.supervisor import status, atomic_json

PHASE = "ii23-diagnostic"
HOME = artifact_home()
HERE = Path(__file__).resolve().parent
OUTPUT = HOME/"runs/ii-reviews/ii23"
SOURCE = HERE.parent/"docs/figures/ii-serialization.json"
LIMIT = 600
PINS = ("ii-2h","ii22-screen")


def retained(index):
    report = json.loads(SOURCE.read_bytes())
    meta = report["outputs"][1+index]
    path = ii22.directory()/f"{meta['ledger']}-{meta['mode']}.json"
    data = json.loads(path.read_bytes())
    with closing(sqlite3.connect(f"file:{HOME}/campaign.sqlite3?mode=ro", uri=True)) as db:
        ledger = db.execute("select phase,start_utc,outcome from compute where id=?", (meta["ledger"],)).fetchone()
    manifest = (report["parent"],report["training"]["state"]["manifest"])[index]
    if (ii22.sha(path)!=meta["sha256"] or data["ledger_row_id"]!=meta["ledger"]
            or ledger!=(("ii22-diagnostic","ii22-post")[index],data["ledger_start_utc"],"completed")
            or data["pin"]!=PINS[index] or not data["verified"] or data["manifest"]!=manifest
            or data["commit"]!=report["commit"] or data["size"]!=16
            or data["result"]["inputs"]!=report["inputs"] or data["result"]["panel"]!=report["panel"]):
        raise ValueError("incompatible comparison")
    return data


def authenticate(index, old):
    from cahokia.data.tokenizer import load_tokenizer
    base = HOME/"milestones/cahokia-ii"/PINS[index]
    receipt,_ = runpy.run_path(str(HERE/"ii-state.py"))["inspect"](base,None)
    state = json.loads((base/"state.json").read_bytes())
    if (receipt["manifest"]!=old["manifest"] or receipt["state_digest"]!=old["state"]
            or receipt["update"]!=old["update"] or old["tokenizer"]!=state["tokenizer_sha256"]
            or old["mlx"]!=state["mlx"] or state["representation"]!="ii-decimal-place-v1"
            or state.get("delta_size",32)!=(32,16)[index]):
        raise ValueError("unexpected retained pin")
    return base,state,load_tokenizer(HOME/"data/broad-v1/tokenizer.json")


def model_run(mode,index,check,record):
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from cahokia.compute.decimal import DecimalEngine
    from cahokia.eval import ii_readout_panel
    from cahokia.model.ii import IIConfig, CahokiaII
    from cahokia.optim import optimizer_for
    from cahokia.training.ii import state_digest
    from cahokia.eval import ii23_probe

    old = retained(index)
    base,state,tok = authenticate(index,old)
    if not mx.metal.is_available() or mx.__version__!=old["mlx"]:
        raise ValueError("unexpected MLX configuration")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(2*GIB)
    model = CahokiaII(IIConfig(**state["model"]))
    model.set_delta_size(16)
    opt = optimizer_for(model,state["recipe"],state["ns_steps"])
    model.load_weights(str(base/"model.safetensors"))
    opt.state = tree_unflatten(list(mx.load(str(base/"optimizer.safetensors")).items()))

    def verify():
        if state_digest(model,opt)!=old["state"] or any(g.step.item()!=old["update"] for g in opt.optimizers):
            raise ArithmeticError("model or optimizer mismatch")
        check()
    verify()
    identity,trials = ii_readout_panel.panel(tok,check)
    if identity!=old["result"]["panel"] or identity!=ii_readout_panel.FROZEN:
        raise ValueError("panel changed")
    record.update(manifest=old["manifest"],state=old["state"],tokenizer=old["tokenizer"],
                  update=old["update"],panel=identity,solver=16)
    if mode=="qualify":
        from cahokia.eval.ii23_pairs import qualify
        prior = authenticate(0,retained(0))[0] if index else None
        output = qualify(model,tok,DecimalEngine(),check,prior)
    elif mode=="late":
        from cahokia.eval import ii23_late
        output = ii23_late.qualify(model,tok,DecimalEngine(),trials,old["result"],check)
    else:
        output = getattr(ii23_probe, mode)(model,tok,DecimalEngine(),trials,old["result"],check)
    verify()
    record["peak"] = mx.get_peak_memory()
    return output


def main(task):
    mode,_,pin = task.partition("-")
    if status("cahokia-ii")["worker_lock_held"] or previous_phase_seconds(PHASE)>=LIMIT-45:
        raise RuntimeError("busy or budget exhausted")
    record = dict(task=task,revision=ii22.revision(),evidence=ii22.sha(SOURCE))
    with compute_session(PHASE,receipt=record) as remaining:
        start = time.monotonic()
        available = min(remaining,LIMIT-previous_phase_seconds(PHASE))
        guard = ResourceGuard(HOME,interval=5,power_telemetry_only=True)

        def check():
            import sys
            mx = sys.modules.get("mlx.core")
            _,reason = guard.sample(mx.get_active_memory() if mx else 0)
            if reason or (mx and mx.get_peak_memory()>11*GIB) or time.monotonic()-start>available-30:
                raise RuntimeError(reason or "time or memory guard")

        check()
        if mode=="report":
            from cahokia.eval.ii23_summary import aggregate
            _,_,tok = authenticate(1,retained(1))
            result = aggregate(OUTPUT,tok,record["evidence"],check)
        elif mode=="pairs":
            from cahokia.compute.decimal import DecimalEngine
            from cahokia.eval import ii23_pairs, ii_serialization
            old = retained(1)
            _,_,tok = authenticate(1,old)
            record.update(tokenizer=old["tokenizer"],manifest=old["manifest"])
            result = ii23_pairs.support(tok,DecimalEngine(),ii_serialization.exclusions(tok,check),check)
        elif mode=="audit":
            from cahokia.eval.ii23_audit import audit
            old = [retained(i) for i in range(2)]
            pairs = [authenticate(i,x) for i,x in enumerate(old)]
            result = audit(old,pairs,check)
        else:
            result = model_run(mode,PINS.index(pin),check,record)
        check()
        if ii22.revision()!=record["revision"]:
            raise ValueError("source changed during measurement")
        record.update(verified=True,result=result)
        OUTPUT.mkdir(parents=True,exist_ok=True)
        path = OUTPUT/f"{record['ledger_row_id']}-{task}.json"
        if path.exists():
            raise FileExistsError(path)
        atomic_json(path,record)
        print(path.name,ii22.sha(path),round(time.monotonic()-start,2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["audit","pairs","report"]+[f"{mode}-{pin}" for mode in ("copy","prefix","programs","qualify","sensitivity","late") for pin in PINS])
    main(parser.parse_args().task)
