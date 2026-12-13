"""Offline late numerical conditioning. Pure functions, no model or optimizer registration."""

import math
import time

import mlx.core as mx

from cahokia.eval import ii23_pairs as pairs, ii_serialization as serial

SEED = 20261213
PARAMETERS = 36*128+128*768


def initialize():
    # Zero residual at entry. Only the output receives a gradient on the first batch.
    return (mx.random.normal((36,128),key=mx.random.key(SEED))/math.sqrt(6),
            mx.zeros((128,768)))


def positions(tokens,marker,payload):
    """One causal call per example. Turn, padding and any other control close the gate."""
    if tokens.ndim!=2 or marker.shape!=(tokens.shape[0],) or payload.shape!=(tokens.shape[0],48):
        raise ValueError("invalid numerical request")
    t = mx.arange(tokens.shape[1])[None,:]-marker[:,None]
    valid = ((payload[:,40]==1) & mx.all(payload[:,41:44]==0,axis=-1)
             & (payload[:,10]==1) & (mx.sum(payload[:,32:40],axis=-1)==1))
    started = mx.cumsum(((t==0)&(tokens==6)).astype(mx.int32),axis=1)>0
    ended = mx.cumsum(((t>0)&(tokens<10)).astype(mx.int32),axis=1)>0
    return mx.where(valid[:,None]&started&~ended,t,-1)


def condition(weights,h,payload,step):
    """Same function for one answer position and a full sequence. No target inputs."""
    a,b = weights
    if (a.shape!=(36,128) or b.shape!=(128,768) or h.shape!=(*step.shape,768)
            or payload.shape!=(h.shape[0],48)):
        raise ValueError("invalid adapter dimensions")
    t = mx.maximum(step,0).astype(mx.float32)
    phase = mx.stack([mx.ones_like(t),mx.sin(t),mx.cos(t),mx.log1p(t)],axis=-1)
    digits = mx.broadcast_to(payload[:,None,:32],(*step.shape,32))
    features = mx.concatenate([digits,phase],axis=-1)
    residual = .25*mx.tanh(4*(mx.tanh(features@a)@b))
    return mx.where(step[...,None]>=0,h+residual.astype(h.dtype),h)


def check_controls(model,weights,x,h,pos,payload,steps):
    """Exercise closed and open paths with a nonzero direction from the tied vocabulary."""
    a,_ = weights
    test = (a,model.embedding[:128])
    active = condition(test,h,payload,steps)
    if (mx.any((steps<0)&mx.any(h!=active,axis=-1)).item()
            or not mx.all(mx.any(h[mx.arange(16),pos]!=active[mx.arange(16),pos],axis=-1)).item()):
        raise ArithmeticError("noncausal or disconnected return")
    # Incremental execution supplies only the current prefix. Check at every answer offset.
    for k in range(mx.max(steps).item()+1):
        t = pos+k
        i = mx.arange(16)
        current = steps[i,t][:,None]
        single = condition(test,h[i,t][:,None,:],payload,current)
        if not mx.array_equal(single[:,0],active[i,t]).item():
            raise ArithmeticError("position-dependent execution mismatch")
    for code in (0,1,2,3):
        bad = mx.concatenate([payload[:,:40],mx.broadcast_to(mx.eye(4)[code],(16,4)),
                              payload[:,44:]],axis=1)
        tokens = mx.where(x==6,5,x) if not code else x
        if mx.max(positions(tokens,pos,bad)).item()!=-1:
            raise ArithmeticError("invalid or absent marker reached decoder")


def qualify(model,tok,engine,trials,history,check):
    """Differentiate only the candidate tensors on authentic, frozen hidden states."""
    blocked,_ = serial.exclusions(tok,check)
    weights = initialize()
    if sum(w.size for w in weights)!=PARAMETERS or not all(
            mx.array_equal(x,y).item() for x,y in zip(weights,initialize(),strict=True)):
        raise ArithmeticError("nondeterministic adapter")
    samples = []
    for index,depth in enumerate((1,2,3,3,2,1,1,2,3,3,2,1)):
        start = time.monotonic()
        data = pairs.inputs(tok,engine,index,blocked)
        x,y,mask,clock,pos,payload,at = data
        steps = positions(x,pos,payload)
        mx.eval(data,steps)
        ready = time.monotonic()
        h,_ = model.forward(x,depth,clock=clock,positions=pos,returns=payload)
        mx.eval(h)
        forward = time.monotonic()
        def loss(params):
            z = model.logits(condition(params,h,payload,steps))
            return sum(pairs.score(z,y,mask,at))
        value,(da,db) = mx.value_and_grad(loss)(weights)
        mx.eval(value,da,db)
        end = time.monotonic()
        if (not mx.array_equal(mask,steps>=0).item() or not mx.array_equal(condition(weights,h,payload,steps),h).item()
                or mx.linalg.norm(da).item()!=0 or not 0<mx.linalg.norm(db).item()<math.inf
                or value.item()!=sum(pairs.score(model.logits(h),y,mask,at)).item()):
            raise ArithmeticError("adapter identity, gradient or mask failure")
        if index<3:
            check_controls(model,weights,x,h,pos,payload,steps)
        samples.append(dict(depth=depth,warm=index<3,prepare=ready-start,forward=forward-ready,
                            backward_with_logits=end-forward,seconds=end-start,
                            norm=mx.linalg.norm(db).item(),loss=value.item()))
        check()
    return dict(parameters=PARAMETERS,samples=samples,seed=SEED)
