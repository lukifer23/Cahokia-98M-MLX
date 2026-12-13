"""Exclusive read-only qualification and paired review of the serialization window."""

import argparse
import json
import time

from cahokia.campaign import artifact_home, compute_session, previous_phase_seconds
from cahokia.runtime import ii22 as plan
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.runtime.supervisor import status, atomic_json


def main(mode, pin):
    home = artifact_home()
    phase = "ii22-post" if mode not in ("parent","repair") else "ii22-diagnostic"
    record = {"mode":mode, "commit":plan.revision(), "pin":pin}
    with compute_session(phase,receipt=record) as remaining:
        started = time.monotonic()
        budget = min(remaining,(600 if phase=="ii22-post" else 1800)-previous_phase_seconds(phase))
        if budget < 100 or status("cahokia-ii")["worker_lock_held"]:
            raise RuntimeError("insufficient review allowance or active worker")
        guard = ResourceGuard(home,power_telemetry_only=True)
        _,reason=guard.sample()
        if reason:
            raise RuntimeError(reason)
        import mlx.core as mx
        from mlx.utils import tree_unflatten
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.data.stream import read_parts
        from cahokia.data.tokenizer import load_tokenizer
        from cahokia.model.ii import CahokiaII, IIConfig
        from cahokia.optim import optimizer_for
        from cahokia.training.ii import state_digest
        from cahokia.training.checkpoint import verify_generation

        def check():
            _,reason=guard.sample(mx.get_active_memory())
            if reason or mx.get_peak_memory()>11*GIB or time.monotonic()-started>=budget-60:
                raise RuntimeError(reason or "II.2 time or memory limit")

        if not mx.metal.is_available():
            raise ValueError("requires local Metal")
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(2*GIB)
        dataset = home/"data/broad-v1"
        base = home/"milestones/cahokia-ii"/pin
        state = verify_generation(base)
        parent = plan.parent_state()
        if mode.endswith("post"):
            plan.check_sources(base,state,plan.SOURCE)
            plan.validate(state)
        elif state != parent or plan.sha(base/"complete.json") != plan.PARENT:
            raise ValueError("wrong calibration state")
        with plan.historical_sources() as src:
            from cahokia.runtime.ii_transition import check_sources
            check_sources(home/"milestones/cahokia-ii/ii-2h",parent,src)
        tok = load_tokenizer(dataset/"tokenizer.json")
        parts = read_parts(dataset)
        if ([p.digest for p in parts] != parent["dataset_prefix_sha256"] or
                plan.sha(dataset/"tokenizer.json") != parent["tokenizer_sha256"] or
                mx.__version__ != parent["mlx"] or plan.sha(plan.SOURCE/"compute/program.wat")!=parent["module_sha256"]):
            raise ValueError("source, module or tokenizer changed")
        engine = DecimalEngine()
        model = CahokiaII(IIConfig(**state["model"]))
        opt = optimizer_for(model,state["recipe"],state["ns_steps"])
        model.load_weights(str(base/"model.safetensors"))
        opt.state = tree_unflatten(list(mx.load(str(base/"optimizer.safetensors")).items()))
        if state_digest(model,opt) != state["state_digest"] or any(g.step.item()!=state["update"] for g in opt.optimizers):
            raise ArithmeticError("incorrect restored state")
        check()
        record.update(update=state["update"],state=state["state_digest"],manifest=plan.sha(base/"complete.json"),
                      tokenizer=state["tokenizer_sha256"],mlx=mx.__version__,size=plan.DELTA)
        if mode=="repair":
            from cahokia.eval.ii22_checks import qualify
            result = qualify(model,parts,tok,engine,check)
        elif mode.startswith("control-"):
            from cahokia.eval.ii22_review import controls
            model.set_delta_size(plan.DELTA)
            result = controls(model,tok,engine,check)
        else:
            from cahokia.eval.ii22_review import measure
            model.set_delta_size(plan.DELTA)
            result = measure(model,dataset,tok,engine,state,check)
        if state_digest(model,opt)!=record["state"] or plan.revision()!=record["commit"]:
            raise ArithmeticError("review mutated state or source")
        check()
        record.update(verified=True,peak=mx.get_peak_memory(),result=result)
        output = plan.directory()
        output.mkdir(parents=True,exist_ok=True)
        receipt = output/f"{record['ledger_row_id']}-{mode}.json"
        if receipt.exists():
            raise FileExistsError(receipt)
        atomic_json(receipt,record)
        print(receipt.name,plan.sha(receipt),time.monotonic()-started)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("repair","parent","post","control-parent","control-post"))
    args = parser.parse_args()
    main(args.mode,"ii22-screen" if args.mode.endswith("post") else "ii-2h")
