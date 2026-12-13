"""Retained-weight diagnostics, using the actual vocabulary and both native decoders."""

from dataclasses import replace

import mlx.core as mx

from cahokia.data.chat import user_prompt_ids
from cahokia.data.tokenizer import encode_text
from cahokia.eval import ii_readout_panel as panel
from cahokia.eval.ii import generate
from cahokia.eval.ii23_audit import taxonomy
from cahokia.eval.ii_readout import decode_answer


class Vocabulary:
    def __init__(self,tok):
        self.names = taxonomy(tok)
        self.ids = {k:mx.array([i for i,name in enumerate(self.names) if name==k])
                    for k in sorted(set(self.names))}
        self.digits = mx.concatenate([self.ids[k] for k in ("single","multiple")])
        self.minus = self.names.index("minus")

    def first(self, scores, target):
        scores = scores.astype(mx.float32)
        if scores.shape != (len(self.names),):
            raise ValueError("need full first-token scores")
        p = mx.softmax(scores)
        gold = scores[target]
        digit = self.digits[mx.argmax(p[self.digits])]
        masses = {name:mx.sum(p[ids]) for name,ids in self.ids.items()}
        competitor = mx.argmax(mx.where(mx.arange(p.size)==target,-float("inf"),scores))
        values = dict(best=mx.argmax(scores),digit=digit,competitor=competitor,
                      competitor_p=p[competitor],digit_p=p[digit],gold=p[target],
                      entropy=-mx.sum(p*mx.log(mx.maximum(p,1e-35))),
                      rank=1+mx.sum(scores>gold)+mx.sum(scores[:target]==gold))
        mx.eval(masses,values)
        m = {k:v.item() for k,v in masses.items()}
        if abs(sum(m.values())-1)>1e-5:
            raise ArithmeticError("mass not conserved")
        d = {k:v.item() for k,v in values.items()}
        positive = m["single"]+m["multiple"]
        d.update(category=self.names[d["best"]],mass=m,positive=positive,
                 controls=p[:10].tolist(),digit_share=d["digit_p"]/max(positive,1e-30),
                 category_right=(positive>m["minus"])==(target!=self.minus),
                 category_token=d["digit"] if positive>m["minus"] else self.minus,
                 target=target)
        return d


class RecordTokens:
    """Observe calls verbatim, retaining the actual cached argmax even for invalid controls."""
    def __init__(self,model):
        self.model = model
        self.config = model.config
        self.new_cache = model.new_cache
        self.ids = []
        self.initial = None

    def __call__(self,*args,**kw):
        result = self.model(*args,**kw)
        if self.initial is None:
            self.initial = result[0,-1]
        self.ids.append(mx.argmax(result[0,-1]).item())
        return result


def copy(model,tok,engine,trials,history,check):
    vocab = Vocabulary(tok)
    out = []
    originals = {r["root"]:r["copy"] for r in history["numbers"] if "copy" in r}
    for t in trials:
        if t.group!="novel":
            continue
        case = t.case
        prompt = panel.visible(case.answer)
        ids = user_prompt_ids(tok,prompt)
        clock = mx.array([case.clock.features()])
        restricted = RecordTokens(model)
        text,stop,turns,_ = decode_answer(restricted,tok,ids,clock,None,2)
        tokens = restricted.ids
        if (text,stop)!=(originals[t.root]["reply"],originals[t.root]["stop"]) or len(turns)!=len(tokens):
            raise ValueError("copy replay differs")
        production = RecordTokens(model)
        full = generate(production,tok,engine,prompt,case.clock,2)
        if not mx.array_equal(production.initial,restricted.initial).item():
            raise ArithmeticError("first forward differs")
        invalid = stop=="invalid-control"
        if invalid and (tokens[-1]>=10 or tokens[-1]==5 or tok.decode(tokens[:-1])!=text):
            raise ValueError("incorrect stop classification")
        first = vocab.first(restricted.initial,encode_text(tok,case.answer)[0])
        if first["best"]!=tokens[0]:
            raise ArithmeticError("altered token")
        out.append(dict(root=t.root,negative=case.answer.startswith("-"),first=first,ids=tokens,
                        invalid=tokens[-1] if invalid else None,position=len(tokens)-1 if invalid else None,
                        digits=sum(c in "0123456789" for c in text),prefix_exact=text==case.answer,
                        contains=case.answer in text,stop=stop,exact=stop=="turn" and text==case.answer,
                        ordinary=dict(ids=production.ids,called=full["program"] is not None,
                                      stop=full["stop"],exact=full["stop"]=="turn" and full["answer"]==case.answer,
                                      status=full["execution"]["status"] if full["execution"] else "none")))
        check()
    if len(out)!=32:
        raise ValueError("missing cases")
    return out


def payloads(t,engine):
    from cahokia.compute.decimal import DecimalReturn
    a,b = (panel.verified(engine,c) for c in (t.case,t.foil))
    x,y = a.features(),b.features()
    if (t.case.clock!=t.foil.clock or x[30:]!=y[30:] or x==y or a.value==0
            or panel.gain(a,0)!=panel.gain(b,0)):
        raise ValueError("not a pure same-sign comparison")
    opposite = replace(a,value=-a.value).features()
    if [i for i in range(48) if opposite[i]!=x[i]]!=[31]:
        raise ArithmeticError("not an isolated sign coordinate")
    return dict(native=x,swap=y,removed=panel.gain(a,0),opposite=opposite,
                missing=DecimalReturn("unavailable").features(),zero=[0.]*48)


def contrast(x,y):
    p,q = mx.softmax(x,axis=-1),mx.softmax(y,axis=-1)
    mid = .5*(p+q)
    def kl(a):
        return mx.sum(a*(mx.log(mx.maximum(a,1e-35))-mx.log(mx.maximum(mid,1e-35))),axis=-1)
    return (.5*(kl(p)+kl(q))).tolist()


def trace_pair(a,b):
    # One value per queried position. Position zero predicts the first answer token.
    result = {}
    for key in a:
        x,y = a[key].astype(mx.float32),b[key].astype(mx.float32)
        rms = mx.sqrt(mx.mean(x*x,axis=-1))
        delta = mx.sqrt(mx.mean((x-y)**2,axis=-1))
        result[key] = mx.stack([rms,delta,delta/mx.maximum(rms,1e-12)],axis=1)
    mx.eval(result)
    return {k:v.tolist() for k,v in result.items()}


def rollout(model,tok,ids,clock,features,given):
    """Supply only an immutable token prefix. Count exclusively the generated suffix."""
    cache = model.new_cache(2,capacity=len(ids)+32)
    model.hidden(mx.array([ids]),2,cache=cache,clock=clock)
    logits = model(mx.array([[6]]),2,clock=clock,cache=cache,positions=mx.array([0]),
                   returns=mx.array([features]),last_only=True)
    for token in given:
        logits = model(mx.array([[token]]),2,clock=clock,cache=cache,last_only=True)
    seq = []
    stop = "budget"
    for _ in range(31-len(given)):
        token = mx.argmax(logits[0,-1]).item()
        if token<10:
            stop = "turn" if token==5 else "invalid-control"
            break
        seq.append(token)
        logits = model(mx.array([[token]]),2,clock=clock,cache=cache,last_only=True)
    return tok.decode(seq),stop


def prefix(model,tok,engine,trials,history,check):
    from cahokia.eval.ii_message import MessageView

    vocab = Vocabulary(tok)
    view = MessageView(model,"native")
    registered = {(r["root"],r["group"]):r for r in history["numbers"] if r["depth"]==2}
    out = []
    for t in trials:
        if t.group not in panel.PRIMARY:
            continue
        c = t.case
        ids = user_prompt_ids(tok,c.text)
        gold,foil = [encode_text(tok,item.answer)+[5] for item in (c,t.foil)]
        diff = next(i for i,(a,b) in enumerate(zip(gold,foil)) if a!=b)
        negative = int(c.answer.startswith("-"))
        if gold[:diff]!=foil[:diff] or diff<negative:
            raise ValueError("unmatched decision prefix")
        old = registered[t.root,t.group]
        xs = mx.array([ids+[6]+gold[:-1]])
        clock = mx.array([c.clock.features()])
        pos = mx.array([len(ids)])
        values = payloads(t,engine)
        conditions = {}
        scores = {}
        traces = {}
        first_hidden = first_writer = None
        for label,vector in values.items():
            args = dict(positions=pos,returns=mx.array([vector]),clock=clock)
            if label in ("native","swap","zero"):
                arms = (False,True)
            else:
                arms = (False,)
            for persistent in arms:
                k = "repeat_"+label if persistent else label
                trace = {}
                h,w = view.forward(xs,2,**args,trace=trace,repeat_return=persistent)
                if first_hidden is None:
                    first_hidden,first_writer = h,w
                if (not mx.array_equal(w,first_writer).item() or
                        not mx.array_equal(h[:,:len(ids)],first_hidden[:,:len(ids)]).item()):
                    raise ArithmeticError("intervention influenced prompt or writer")
                if not persistent:
                    actual,writer = model.forward(xs,2,**args)
                    if not mx.array_equal(actual,h).item() or not mx.array_equal(w,writer).item():
                        raise ArithmeticError("instrumentation changed native state")
                # Match the production teacher-forced GEMM shape before slicing.
                z = model.logits(h)[0,len(ids):].astype(mx.float32)
                h = h[:,len(ids):]
                if persistent and (not mx.array_equal(z[0],scores[label][0]).item()
                                   or (label=="zero" and not mx.array_equal(z,scores[label]).item())):
                    raise ArithmeticError("persistence changed marker or zero input")
                p = mx.softmax(z,axis=-1)
                targets = p[mx.arange(len(gold)),mx.array(gold)]
                greedy = mx.argmax(z,axis=-1)
                mx.eval(z,targets,greedy)
                scores[k] = z
                record = dict(first=vocab.first(z[0],gold[0]),gold=targets.tolist(),
                              stop=p[:,5].tolist(),tool=p[:,6].tolist(),choices=greedy.tolist(),
                              diff_margin=(z[diff,gold[diff]]-z[diff,foil[diff]]).item())
                if label in ("native","swap"):
                    stages = {key:x[0,len(ids):] for key,x in trace.items() if key in
                              ("anchor","pass_1_input","pass_1_hidden","pass_2_message",
                               "pass_2_input","pass_2_hidden","suffix_output")}
                    projected = model.reader(args["returns"])
                    stages.update(projection=projected,bf16=projected.astype(mx.bfloat16),
                                  final=h[0],logits=z)
                    traces[k] = stages
                if not persistent:
                    cache = model.new_cache(2,capacity=xs.shape[1])
                    model.hidden(mx.array([ids]),2,cache=cache,clock=clock)
                    states = [model.hidden(mx.array([[6]]),2,cache=cache,clock=clock,
                                           returns=args["returns"],positions=mx.array([0]))]
                    for token in gold[:-1]:
                        states.append(model.hidden(mx.array([[token]]),2,cache=cache,clock=clock))
                    cached = mx.concatenate(states,axis=1)
                    rel = mx.linalg.norm(h.astype(mx.float32)-cached.astype(mx.float32),axis=-1)
                    rel = rel/mx.linalg.norm(h.astype(mx.float32),axis=-1)
                    if not mx.max(rel).item()<.05:
                        raise ArithmeticError("cache error exceeds original limit")
                    record.update(cache=rel[0].tolist(),cache_flips=mx.sum(
                        mx.argmax(model.logits(cached)[0],axis=-1)!=greedy).item())
                    if label in ("native","swap"):
                        original = old["native" if label=="native" else "swapped"]
                        if max(abs(a-b) for a,b in zip(original["prob"],record["gold"],strict=True))>1e-6:
                            raise ArithmeticError("historical likelihood disagreement")
                        short = mx.softmax(model.logits(h)[0].astype(mx.float32),axis=-1)
                        record["short_error"] = mx.max(mx.abs(short[mx.arange(len(gold)),mx.array(gold)]-targets)).item()
                        forced = {}
                        for j in sorted({0,negative,negative+1,diff}):
                            reply,stop = rollout(model,tok,ids,clock,vector,gold[:j])
                            if j==0 and (reply,stop)!=(original["reply"],original["stop"]):
                                raise ArithmeticError("historical output changed")
                            suffix = tok.decode(gold[j:-1])
                            if tok.decode(gold[:j])+suffix!=c.answer:
                                raise ArithmeticError("unusable target boundary")
                            generated_exact = reply==suffix and stop=="turn"
                            if j==0:
                                suffix = suffix.lstrip("-")
                                reply = reply.lstrip("-")
                            digit_hits = sum(a==b for a,b in zip(reversed(reply),reversed(suffix))) if reply.isascii() and reply.isdigit() else 0
                            forced[j] = dict(exact=generated_exact,digits=len(suffix),
                                             hits=digit_hits,stop=stop,reply=reply)
                        record["forced"] = forced
                conditions[k] = record
                check()
        ordinary = generate(model,tok,engine,c.text,c.clock,2)
        run = ordinary["execution"]
        correct = bool(run and run["status"]=="ok" and str(run["value"])==c.answer)
        exact = ordinary["answer"]==c.answer and ordinary["stop"]=="turn"
        out.append(dict(root=t.root,group=t.group,negative=negative,gold=gold,foil=foil,diff=diff,
                        conditions=conditions,ordinary=dict(call=ordinary["program"] is not None,
                            correct=correct,exact=exact,joint=correct and exact),
                        js={k:contrast(scores[k+"native"],scores[k+"swap"]) for k in ("","repeat_")},
                        geometry={k:trace_pair(traces[k+"native"],traces[k+"swap"]) for k in ("","repeat_")}))
    if len(out)!=96:
        raise ValueError("incomplete numerical sample")
    return out


def programs(model,tok,engine,trials,history,check):
    """Replay real calls before testing predicted tapes with changed literal inputs."""
    import re
    from collections import defaultdict
    from cahokia.compute.integers import strict_literals
    from cahokia.eval import ii_support, ii_transfer
    from cahokia.eval.ii_diagnostics import marker_metrics
    from cahokia.eval.ii_supervision import shorter

    identity = ii_transfer.identity(tok,engine)
    groups = defaultdict(list)
    for variants in ii_transfer.scenarios():
        for label in ("base","edit"):
            c = variants[label]
            key = c.family+"_"+label
            old = history["transfer"][c.family][len(groups[key])]
            result = generate(model,tok,engine,c.text,c.clock,2)
            tape = result["program"]
            xs = strict_literals(c.text)
            ref = panel.verified(engine,c)
            score = ii_transfer.score(c,result,c.program,ref)
            if any(old[label+"_"+k]!=v for k,v in score.items() if not k.startswith("supplied")):
                raise ArithmeticError("transfer replay differs")
            outcome = dict(called=score["call"], value=score["value"], joint=score["joint"],
                           exact=score["exact"],ops=[op for op,_,_ in tape or ()],
                           reference=len(c.program),status="none",relation="miss")
            if tape is not None:
                observed = engine.run(tape,xs)
                if vars(observed)!=result["execution"]:
                    raise ArithmeticError("execution mismatch")
                outcome.update(status=observed.status)
            if score["value"]:
                # Test semantic inputs, preserving the explicit *2 and the time threshold.
                positions = {"registers":range(2),"expired":range(1,4),"chain":range(len(xs))}[c.family]
                failures = 0
                for j in positions:
                    for v in {0,xs[j]+1,-xs[j]-1}-{xs[j]}:
                        ys = (*xs[:j],v,*xs[j+1:])
                        actual,target = engine.run(tape,ys),engine.run(c.program,ys)
                        if target.status!="ok":
                            raise ArithmeticError("invalid reference")
                        failures += actual.status!="ok" or actual.value!=target.value
                proven = tape==c.program or (key=="chain_edit" and tape==shorter(len(xs)))
                if proven and failures:
                    raise ArithmeticError("structural match failed")
                outcome["relation"] = ("reference" if tape==c.program else "shorter_min" if proven else
                                       "coincidence" if failures else "finite_only")
            groups[key].append(outcome)
            check()
    actions = []
    for ((i,layout,j),pair),previous in zip(ii_support.action_pairs(),history["actions"],strict=True):
        if j:
            continue
        for role,(case,old) in enumerate(zip(pair,previous,strict=True)):
            def signed(match):
                return str(-int(match[0]))
            def grow(match):
                n = int(match[0])
                return str(n+(1 if n>0 else -1))
            text = case.text
            edits = dict(native=text,lexical=text.replace(" selects "," means "),
                         magnitude=re.sub(r"-?\d+",grow,text),sign=re.sub(r"-?\d+",signed,text),
                         names=text.replace("lime","pine").replace("navy","oak"),
                         operation=text.replace(" plus "," minus ") if " plus " in text
                         else text.replace(" minus "," plus "))
            if len(set(edits.values()))!=len(edits):
                raise ValueError("missing action contrast")
            stats = {}
            for k,question in edits.items():
                ids = user_prompt_ids(tok,question)
                cache = model.new_cache(2,capacity=len(ids)+32)
                logits = model(mx.array([ids]),2,cache=cache,clock=mx.array([case.clock.features()]),
                               last_only=True)
                metrics = marker_metrics(logits)
                if k=="native" and abs(metrics["marker_p"]-old["probability"])>1e-6:
                    raise ArithmeticError("marker preference differs")
                stats[k] = (metrics["marker_p"],metrics["first"]==6)
            actions.append(dict(root=i,layout=layout,role=role,stats=stats))
            check()
    return dict(transfer=identity,groups=groups,actions=actions)


def sensitivity(model,tok,engine,trials,history,check):
    """Local linearized displacement to tie the best rival. Never apply a perturbation."""
    import math
    from cahokia.eval.ii23_pairs import ReaderView

    columns = model.reader.weight[:,:32]
    out = []
    for t in trials:
        if t.group not in panel.PRIMARY:
            continue
        c = t.case
        ids = user_prompt_ids(tok,c.text)
        gold,foil = [encode_text(tok,q.answer)+[5] for q in (c,t.foil)]
        diff = next(j for j,(x,y) in enumerate(zip(gold,foil)) if x!=y)
        data = mx.array([ids+[6]+gold[:-1]])
        v = mx.array([panel.verified(engine,c).features()])
        args = dict(clock=mx.array([c.clock.features()]),positions=mx.array([len(ids)]),returns=v)
        observed = model.logits(model.hidden(data,2,**args))[0].astype(mx.float32)
        direct,_ = ReaderView(model,columns).forward(data,2,**args)
        if not mx.array_equal(observed,model.logits(direct)[0].astype(mx.float32)).item():
            raise ArithmeticError("reader view changed inference")
        for j in sorted({0,diff}):
            i = len(ids)+j
            target = gold[j]
            rival = mx.argmax(mx.where(mx.arange(observed.shape[1])==target,-float("inf"),observed[i])).item()
            def margin(w):
                hidden,_ = ReaderView(model,w).forward(data,2,**args)
                z = model.logits(hidden)[0,i].astype(mx.float32)
                return z[target]-z[rival]
            gap,g = mx.value_and_grad(margin)(columns)
            # Autodiff can select a different SDPA path. Independently require
            # exact agreement with the real model differentiated through v.
            def native(features):
                z = model.logits(model.hidden(data,2,**dict(args,returns=features)))[0,i].astype(mx.float32)
                return z[target]-z[rival]
            reference,_ = mx.value_and_grad(native)(v)
            inference = (observed[i,target]-observed[i,rival]).item()
            if gap.item()!=reference.item():
                raise ArithmeticError(f"traced gap mismatch {gap.item()} vs {reference.item()}")
            n = mx.linalg.norm(g).item()
            # Gradient of adding W @ phi immediately after final norm at W=0.
            # BF16 casts are differentiated like MLX, not modeled as a smooth device.
            rows = model.embedding[mx.array([target,rival])].astype(mx.bfloat16).astype(mx.float32)
            late = mx.linalg.norm(rows[0]-rows[1]).item()*mx.linalg.norm(v[0,:32]).item()
            if not (0<n<math.inf and 0<late<math.inf):
                raise ArithmeticError("singular local sensitivity")
            out.append(dict(root=t.root,group=t.group,negative=c.answer.startswith("-"),
                            first=j==0,difference=j==diff,inference=inference,margin=gap.item(),gradient=n,
                            local_tie=max(-gap.item(),0.)/n,late_norm=late,late_tie=max(-gap.item(),0.)/late))
            check()
    return out
