"""Unregistered numerical pairs. No optimizer, runtime admission or inference path."""

import hashlib
import random
from collections import Counter
from dataclasses import asdict

from cahokia.compute.integers import strict_literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.ii_places import readings
from cahokia.data.tokenizer import encode_text
from cahokia.eval import ii_serialization as serial
from cahokia.eval.ii23_audit import candidate_depth
from cahokia.runtime.ii22 import canonical

VERSION = "ii23-first-divergence-v1"
MAX_BATCHES = 1536
KINDS = ("sign",)*2+("magnitude",)*4+("stop",)*2


def decision(left,right):
    # Targets include turn so a complete prefix is also a supervised contrast.
    if not left or not right or left[-1]!=5 or right[-1]!=5 or left==right:
        raise ValueError("expected distinct terminated targets")
    return next(j for j,(a,b) in enumerate(zip(left,right)) if a!=b)


def pairs(i,tokenizer,blocked):
    if type(i) is not int or not 0<=i<MAX_BATCHES:
        raise ValueError("outside offline screen")
    rows,decisions = [],[]
    for j,kind in enumerate(KINDS):
        rng = random.Random(f"{VERSION}/data/{i}/{j}")
        clock = rng.choice(readings(rng))
        text,op = rng.choice(serial.PROMPTS),rng.choice((2,3))
        for _ in range(256):
            # More practice on short strings, while spanning all five lengths.
            length = rng.choice((1,2,2,3,3,4) if kind=="stop" else (1,2,2,3,3,4,5))
            n = rng.randint(10**(length-1),min(6999 if kind=="stop" else 69998,10**length-1))
            s = rng.choice((-1,1))
            x = s*n
            if kind=="sign":
                y = -x
            elif kind=="stop":
                y = s*(10*n+rng.randrange(10))
            else:
                y = s*(n+1) if rng.randrange(2) else s*rng.randint(0,10**length-1)
            if x==y or max(abs(x),abs(y))>=70000 or x in blocked or y in blocked:
                continue
            a,b = (encode_text(tokenizer,str(t))+[5] for t in (x,y))
            k = decision(a,b)
            if (5 in (a[k],b[k]))!=(kind=="stop"):
                continue
            break
        else:
            raise ValueError("exhausted pair search")
        decisions.append(k)
        for v in (x,y):
            rows.append(serial.Presentation(serial.decomposition(v,op,rng,clock),text))
    return tuple(rows),decisions


def support(tokenizer,engine,held,check):
    blocked,forbidden = held
    digest = hashlib.sha256(VERSION.encode())
    windows = {}
    values,contexts,examples = set(),set(),set()
    counts,lengths,classes = Counter(),Counter(),Counter()
    for i in range(MAX_BATCHES):
        rows,offsets = pairs(i,tokenizer,blocked)
        depth = candidate_depth(i)
        for j,row in enumerate(rows):
            c = row.case
            xs = strict_literals(c.text)
            result = serial.verified(engine,c)
            v = result.value
            if v!=(xs[0]+xs[1] if c.program[0][0]==2 else xs[0]-xs[1]):
                raise ArithmeticError("reference disagrees with verified execution")
            ids = tuple(user_prompt_ids(tokenizer,row.neutral))
            answer = encode_text(tokenizer,c.answer)+[5]
            if (ids in forbidden or tuple(user_prompt_ids(tokenizer,c.text)) in forbidden or
                    len(ids)+len(answer)>128 or v in blocked or abs(v)>=70000 or strict_literals(row.neutral)):
                raise ValueError("overlap, leakage or capacity")
            context = (ids,c.clock,tuple(result.features()))
            if j%2:
                k = offsets[j//2]
                if (context[:2]!=previous[:2] or context[2][32:]!=previous[2][32:]
                        or decision(other,answer)!=k):
                    raise ArithmeticError("uncontrolled contrast")
            previous,other = context,answer
            contexts.add(context)
            examples.add((xs,c.program))
            values.add(v)
            lengths[len(str(abs(v)))]+=1
            classes[f"{depth}_{KINDS[j//2]}"]+=1
            counts["negative" if v<0 else "positive" if v>0 else "zero"]+=1
            counts["tokens"]+=len(answer)
            digest.update(canonical([depth,asdict(row),ids,answer,offsets[j//2],result.features()]))
        if i+1 in (512,1024,1536):
            windows[i+1]=dict(rows=16*(i+1),distinct=len(values),contexts=len(contexts),
                              computations=len(examples),lengths=dict(lengths),counts=dict(counts),
                              depth_task=dict(classes),sha256=digest.hexdigest())
        if i%16==0:
            check()
    return windows


class ReaderView:
    """Run the unmodified forward with a single explicit differentiation argument."""

    def __init__(self,model,columns):
        import mlx.core as mx
        if columns.shape!=(768,32) or columns.dtype!=mx.float32:
            raise ValueError("unexpected numerical columns")
        self.model = model
        self.weight = mx.concatenate([columns,model.reader.weight[:,32:]],axis=1)

    def __getattr__(self,key):
        return getattr(self.model,key)

    def reader(self,x):
        from cahokia.model import Linear
        return Linear.__call__(self,x)

    def forward(self,*args,**kwargs):
        from cahokia.model.ii import CahokiaII
        return CahokiaII.forward(self,*args,**kwargs)


def inputs(tokenizer,engine,index,blocked):
    import mlx.core as mx
    rows,offsets = pairs(index,tokenizer,blocked)
    x,y,mask,clock,pos,payload,labels,_ = serial.materialize(tokenizer,engine,rows)
    at = pos+mx.array([j for j in offsets for _ in range(2)])
    order = mx.arange(16)
    peer = order^1
    # Verify identical causal histories through the input to the decision.
    mismatched = (x!=x[peer]) & (mx.arange(x.shape[1])[None,:]<=at[:,None])
    if (mx.any(mismatched).item() or not mx.array_equal(clock,clock[peer]).item()
            or not mx.array_equal(payload[:,32:],payload[peer,32:]).item()
            or mx.any(pos!=pos[peer]).item() or mx.any(x[order,pos]!=6).item()
            or mx.any(labels!=-1).item() or mx.any(~mask[order,at]).item()
            or mx.any(y[order,at]==y[peer,at]).item()):
        raise ArithmeticError("mismatched paired decision")
    return x,y,mask,clock,pos,payload,at


def losses(model,depth,data):
    """Standard tied vocabulary CE plus a balanced two-token decision at the divergence."""
    x,y,mask,clock,pos,payload,at = data
    h,_ = model.forward(x,depth,clock=clock,positions=pos,returns=payload)
    return score(model.logits(h),y,mask,at)


def score(z,y,mask,at):
    import mlx.core as mx
    nll = mx.fast.cross_entropy(z,y)
    ce = mx.sum(mx.where(mask,nll,0.))/mx.sum(mask)
    i = mx.arange(16)
    own,other = y[i,at],y[i^1,at]
    gap = z[i,at,own].astype(mx.float32)-z[i,at,other].astype(mx.float32)
    return ce,mx.mean(mx.logaddexp(0.,-gap))


def qualify(model,tok,engine,check,parent):
    """Read-only gradient checks. Test all depths and replay four historical minibatches."""
    import math
    import time
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten,tree_unflatten
    from cahokia.eval.ii_readout_gradient import groups
    from cahokia.runtime import ii22
    from cahokia.training.ii import objective

    held = serial.exclusions(tok,check)
    statistics = {}
    if parent:
        previous = mx.load(str(parent/"model.safetensors"))
        leaves = dict(tree_flatten(model.parameters()))
        if previous.keys()!=leaves.keys():
            raise ValueError("different parameter inventories")
        delta = tree_unflatten([(k,leaves[k]-p) for k,p in previous.items()])
        _,by_group,individual = groups(model,delta)
        # groups() uses the current weights. Recover prior norms explicitly.
        statistics["movement"] = {}
        for k,r in by_group.items():
            keys = [name for name in previous if (("shared" if name.startswith(("blocks.5.","blocks.6."))
                    else "unshared") if name.startswith("blocks.") else name.split(".")[0])==k]
            start = math.sqrt(sum(mx.sum(previous[name]**2).item() for name in keys))
            statistics["movement"][k] = dict(n=r["n"],initial=start,delta=r["norm"],relative=r["norm"]/start)
        statistics["reader_delta"] = individual["reader.weight"]["norm"]
        del delta,previous,leaves
        check()
        statistics["batches"] = []
        for i in range(156,160):
            rows = serial.examples(i,held[0])
            batch = serial.materialize(tok,engine,rows)
            depth = ii22.stream(ii22.BASE+5*i+4)[2]
            def measured():
                return objective(model,depth)(*batch)
            loss,grad = nn.value_and_grad(model,measured)()
            mx.eval(loss,grad)
            total,partition,_ = groups(model,grad)
            statistics["batches"].append(dict(batch=i,depth=depth,nll=loss.item(),total=total,groups=partition))
            del grad
            check()
    columns = model.reader.weight[:,:32]
    statistics["timing"] = []
    statistics["agreement"] = []
    for i,depth in enumerate((1,2,3,3,2,1,1,2,3,3,2,1)):
        before = time.monotonic()
        data = inputs(tok,engine,i,held[0])
        mx.eval(data)
        start = time.monotonic()
        def selective(w):
            return sum(losses(ReaderView(model,w),depth,data))
        value,g = mx.value_and_grad(selective)(columns)
        mx.eval(value,g)
        duration = time.monotonic()-start
        if not (math.isfinite(value.item()) and 0<mx.linalg.norm(g).item()<math.inf):
            raise ArithmeticError("invalid selected gradient")
        statistics["timing"].append(dict(depth=depth,warm=i<3,prepare=start-before,seconds=duration,
                                        loss=value.item(),norm=mx.linalg.norm(g).item()))
        check()
        if i>=3:
            continue
        x,_,_,clock,pos,payload,_ = data
        def forward(m,features):
            return m.forward(x,depth,positions=pos,clock=clock,returns=features)
        view = ReaderView(model,columns)
        expected,w = forward(model,payload)
        actual,writer = forward(view,payload)
        swapped,other = forward(view,payload[mx.arange(16)^1])
        if (not mx.array_equal(expected,actual).item() or not mx.array_equal(w,writer).item()
                or not mx.array_equal(w,other).item() or mx.any((mx.arange(x.shape[1])<pos[:,None])
                & mx.any(swapped!=actual,axis=-1)).item()):
            raise ArithmeticError("causal or writer mismatch")
        def reference():
            return sum(losses(model,depth,data))
        original,grad = nn.value_and_grad(model,reference)()
        target = grad["reader"]["weight"][:,:32]
        if (not mx.array_equal(value,original).item() or not mx.array_equal(g,target).item()
                or mx.linalg.norm(grad["writer"]["weight"]).item()!=0.):
            raise ArithmeticError("selective differentiation changed loss or gradient")
        del grad
        ce_grad = mx.grad(lambda a:losses(ReaderView(model,a),depth,data)[0])(columns)
        pair_grad = mx.grad(lambda a:losses(ReaderView(model,a),depth,data)[1])(columns)
        dot = mx.sum(ce_grad*pair_grad)/(mx.linalg.norm(ce_grad)*mx.linalg.norm(pair_grad))
        statistics["agreement"].append(dict(depth=depth,ce=mx.linalg.norm(ce_grad).item(),
            pair=mx.linalg.norm(pair_grad).item(),cosine=dot.item(),exact=True))
        check()
    return statistics
