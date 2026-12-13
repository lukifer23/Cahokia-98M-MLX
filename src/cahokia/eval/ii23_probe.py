"""Retained-weight diagnostics, using the actual vocabulary and both native decoders."""

from collections import Counter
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
