"""Identical native-gain checks before and after the authorized II.2 segment."""

import hashlib
from dataclasses import asdict, replace

from cahokia.compute.decimal import DecimalReturn
from cahokia.data.events import event
from cahokia.eval import ii_crossed, ii_readout_panel as panel, ii_supplement, ii_support, ii_transfer, temporal
from cahokia.eval.ii_diagnostics import forced_answer
from cahokia.eval.ii_readout import score, polarity
from cahokia.eval.language import language_documents, score_documents, summarize_language
from cahokia.runtime.ii22 import canonical


def measure(model,dataset,tok,engine,state,check):
    identity,trials = panel.panel(tok,check)
    if identity != panel.FROZEN:
        raise ValueError("changed readout panel")
    prompts = hashlib.sha256()
    results = {}
    start = language_documents(dataset)[:72]
    docs = []
    for row in score_documents(model,dataset,context=1024,depth=2,documents=start,record_windows=True):
        windows = row.pop("windows")
        prompts.update(canonical([w["token_sha256"] for w in windows]))
        docs.append(row)
        check()
    results.update(documents=docs,language=summarize_language(docs),
                   repositories=ii_supplement.repositories(model,state,check))
    print("language",results["language"]["bits_per_original_byte"],flush=True)

    def observe(case):
        prompts.update(canonical(asdict(case)))
        out = ii_supplement.observation(model,tok,engine,case)
        check()
        return dict(family=case.family,**out)

    results["original"] = [observe(event("development",i)) for i in range(32)]
    results["actions"] = [[observe(c) for c in pair] for _,pair in ii_support.action_pairs()]
    crossed = []
    for (_,family,_,_),group in ii_crossed.crossed():
        for c in group:
            r = observe(c)
            if family=="add":
                out = ii_crossed.checked(c,engine)
                _,(text,stop) = forced_answer(model,tok,c,2,out)
                r["supplied_exact"] = text==c.answer and stop=="turn"
            crossed.append(r)
    results["crossed"] = crossed
    print("actions and crossed",flush=True)
    transfer = ii_transfer.evaluate(model,tok,engine,2,check)
    prompts.update(canonical([item["identity"] for item in transfer["records"]]))
    results["transfer"] = transfer["scenario_metrics"]
    print("program transfer",flush=True)
    timing = temporal.evaluate(model,tok,engine,2,check)
    prompts.update(timing["sha256"].encode())
    results["temporal"] = timing["scenario_metrics"]
    print("temporal",flush=True)
    numbers = []
    for t in trials:
        c, foil = t.case, t.foil
        a,b = panel.verified(engine,c),panel.verified(engine,foil)
        if a.features()[32:] != b.features()[32:]:
            raise ValueError("metadata mismatch")
        for depth in ((2,1,3) if t.group=="novel" else (2,)):
            native = score(model,tok,c,foil,depth,a.features(),check_cache=True)
            swapped = score(model,tok,c,foil,depth,b.features())
            nll, generated = forced_answer(model,tok,c,depth,a)
            if (nll["nll"] != native["nll"] or (native["reply"],native["stop"]) != generated):
                raise ArithmeticError("native path differs")
            row = dict(root=t.root,group=t.group,depth=depth,native=native,swapped=swapped)
            if depth==2 and t.group=="novel":
                neutral = replace(c,text=panel.NEUTRAL)
                for key,payload in (("neutral",a.features()),("neutral_swap",b.features()),
                                    ("missing",DecimalReturn("unavailable").features())):
                    row[key] = score(model,tok,neutral,foil,depth,payload)
                row["copy"] = score(model,tok,replace(c,text=panel.visible(c.answer),program=()),foil,depth,None)
            numbers.append(row)
            check()
    results["numbers"] = numbers
    results["sign"] = polarity(model,tok,engine,[t.case for t in trials if t.group=="novel"],check)
    return dict(**results,inputs=prompts.hexdigest(),panel=identity)


def controls(model, tok, engine, check):
    """Supplementary A0 and wording contrasts. Never used to move a gate."""
    from cahokia.data.events import batch
    from cahokia.eval.ii_readout_cache import compare
    from cahokia.eval.ii_serialization import PROMPTS
    from cahokia.training.ii import check_causality

    identity,trials = panel.panel(tok,check)
    if identity!=panel.FROZEN:
        raise ValueError("unrecognized readout panel")
    novel = [t for t in trials if t.group=="novel"]
    probe = batch(tok,engine,[t.case for t in novel[:16]])
    cache = []
    for i in (0,1,7,15):
        for depth in (1,2,3):
            cache.append(compare(model,probe,i,depth,precision="bf16",sequential=False))
            check()
    rows = []
    for trial in novel:
        c,foil = trial.case,trial.foil
        a,b = panel.verified(engine,c), panel.verified(engine,foil)
        if panel.gain(a,0)!=panel.gain(b,0):
            raise ValueError("uncontrolled sign, zero or metadata")
        for i,text in enumerate((c.text,panel.NEUTRAL,*PROMPTS)):
            case = replace(c,text=text)
            result = dict(root=trial.root,wording=i)
            for label,vector in (("native",a.features()),("swapped",b.features()),("removed",panel.gain(a,0))):
                result[label] = score(model,tok,case,foil,2,vector)
                check()
            rows.append(result)
    return dict(panel=identity,wording=hashlib.sha256(canonical(PROMPTS)).hexdigest(),
                cache=cache,causal=check_causality(model,probe),rows=rows)
