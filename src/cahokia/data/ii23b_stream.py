"""Private, deterministic materialization. Run the full audit only inside an approved session."""

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from struct import pack

from cahokia.compute.integers import strict_literals
from cahokia.data import ii23b as target
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event
from cahokia.data.ii_places import readings
from cahokia.eval import ii23_pairs as source, ii_serialization as serial, ii_readout_panel as panel
from cahokia.eval.ii23_audit import candidate_depth
from cahokia.eval.ii_supervision import availability
from cahokia.runtime.ii22 import canonical, fingerprint

VERSION = "ii23b-paired-v1"
COUNT = 512


def depth(index):
    if type(index) is not int or not 0<=index<COUNT:
        raise ValueError("outside frozen prefix")
    return candidate_depth(index)


def computation(c):
    return c.program, strict_literals(c.text)


def identities(tok, engine, presentation):
    c = presentation.case
    program, operands = computation(c)
    if program not in (((2,0,1),), ((3,0,1),)) or len(operands)!=2:
        raise ValueError("unexpected serialization program")
    value = serial.verified(engine,c)
    x,y = operands
    if value.value != (x+y if program[0][0]==2 else x-y):
        raise ArithmeticError("reference mismatch")
    ids = tuple(user_prompt_ids(tok,presentation.neutral))
    clock = c.clock.features()
    context = (ids,pack("<12f",*clock),tuple(value.features()))
    return context, (program,operands)


def shape(pair):
    return tuple((len(r.case.answer.lstrip("-")), (int(r.case.answer)>0)-(int(r.case.answer)<0))
                 for r in pair)


def reserve(engine, excluded, used):
    """Freeze a distinct transfer set before reading the prospective training interval."""
    values = set(excluded)
    trials = []
    for i in range(64):
        rng = random.Random(f"{VERSION}/transfer/{i}")
        sign = (-1)**(i%2)
        op = 2 + i//2%2
        lo,hi = ((4000,9998),(10000,69998))[i//4%2]
        clock = readings(rng)[i//8%4]
        for _ in range(1000):
            n = rng.randint(lo,hi)
            pair = (sign*n,sign*(n+1))
            if values.intersection(pair):
                continue
            cases = []
            for v in pair:
                c = serial.decomposition(v,op,rng,clock)
                x,y = strict_literals(c.text)
                word = "sum" if op==2 else "difference in order"
                c = replace(c,text=f"Entries {x} and {y}. Give their {word} as an integer.")
                serial.verified(engine,c)
                cases.append(c)
            if all(computation(c) not in used for c in cases):
                break
        else:
            raise ValueError("transfer reservation exhausted")
        values.update(pair)
        trials.append(panel.Trial(i,"held",*cases))
    return tuple(trials)


def fit_indices(batches):
    """Four presentations from every length × training depth × chronological quarter."""
    groups = defaultdict(list)
    for i,batch in enumerate(batches):
        for j,row in enumerate(batch):
            groups[i//128,depth(i),len(row.case.answer.lstrip("-"))].append((i,j))
    if len(batches)!=COUNT or len(groups)!=60 or min(map(len,groups.values()))<4:
        raise ValueError("insufficient fit coverage")
    return [item for key in sorted(groups)
            for item in random.Random(f"{VERSION}/fit/{key}").sample(groups[key],4)]


def replace_pair(tok, engine, original, slot, kind, contexts, programs, forbidden, protected, donors):
    """Reject both members. Preserve the clock stratum, question, operation and signed lengths."""
    def reasons(rows):
        reasons = set()
        keys = []
        for r in rows:
            context, tape = identities(tok,engine,r)
            keys.append((context,tape))
            if context in contexts:
                reasons.add("context")
            if tape in programs:
                reasons.add("computation")
            if int(r.case.answer) in protected or abs(int(r.case.answer))>=70000:
                reasons.add("protected")
            if context[0] in forbidden or tuple(user_prompt_ids(tok,r.case.text)) in forbidden:
                reasons.add("prompt")
        if any(a==b for a,b in zip(*keys,strict=True)):
            raise ValueError("identical pair")
        return reasons,keys

    rejected, keys = reasons(original)
    attempts = 0
    rows = original
    if rejected:
        rng = random.Random(f"{VERSION}/replace/{slot}")
        op = original[0].case.program[0][0]
        for attempts in range(1,257):
            numbers = original
            if "protected" in rejected:
                pool = donors.get((kind,shape(original)))
                if not pool:
                    raise ValueError("no eligible same-stratum replacement")
                numbers = rng.choice(pool)
            clock, = (c for c in readings(rng) if availability(c)==availability(original[0].case.clock))
            rows = tuple(serial.Presentation(serial.decomposition(int(r.case.answer),op,rng,clock),
                                             original[0].neutral) for r in numbers)
            errors,keys = reasons(rows)
            if not errors:
                break
        else:
            raise ValueError("pair replenishment exhausted")
    for context,tape in keys:
        contexts.add(context)
        programs.add(tape)
    return rows,rejected,attempts


def inspect_pair(targets, engine, pair, kind, counts):
    rendered = [target.render_pair(targets,engine,pair,v) for v in target.POLICIES.values()]
    left,right = (rows[0] for rows in rendered)
    offsets = [r.decision-r.marker for r in (left,right)]
    stops = [any(r.turn==r.decision for r in rows) for rows in rendered]
    if stops[0]!=(kind=="stop"):
        raise ValueError("semantic selection no longer agrees with BPE")
    counts["contrasts"][kind]+=1
    counts["offsets"][f"{offsets[0]}_{offsets[1]}"]+=1
    counts["stop_change"][f"{int(stops[0])}_{int(stops[1])}"]+=1
    for a,b in zip(*rendered,strict=True):
        if (a.inputs[:a.marker+1],a.clock,a.payload)!=(b.inputs[:b.marker+1],b.clock,b.payload):
            raise ValueError("unmatched arms")
        for arm,row in zip(("A","B"),(a,b),strict=True):
            counts["labels"][arm]+=sum(row.active)
            counts[arm+"_tokens"][str(sum(row.active)-1)]+=1
            counts[arm+"_padding"][str(len(row.inputs)-row.turn-1)]+=1


def build(tok, engine, check, expected):
    """Reproduce both historical fingerprints and replace collisions before training either arm."""
    from cahokia.eval import ii_support
    targets = target.Targets(tok)
    held = serial.exclusions(tok,check)
    # Check the existing release over the unchanged generator before adding exclusions.
    audit = source.support(tok,engine,held,check)
    for n in (512,1024):
        if canonical(audit[n])!=canonical(expected[str(n)]):
            raise ValueError("unrecognized historical stream")
    blocked,forbidden = held
    _,records,seen,_,_ = ii_support.consumed(tok,panel.CURSOR,check)
    from cahokia.data import events, ii_mix, ii_places
    programs = {(c.program,xs) for c,xs,_ in records}
    for i in range(ii_mix.START+16):
        c = events.event("train",i)
        if c.program:
            programs.add(computation(c))
        if i%1024==0:
            check()
    for cursor in range(ii_mix.START,ii_places.START,16):
        programs.update(computation(c) for c in ii_mix.mixed_batch(cursor,tok,engine).cases if c.program)
        check()
    contexts = set()
    seen_at_base = seen.copy()
    for i in range(160):
        for row in serial.examples(i,blocked):
            c = row.case
            if c.answer.lstrip("-").isdigit():
                seen.add(int(c.answer))
            if c.program:
                programs.add(computation(c))
            if row.neutral:
                contexts.add(identities(tok,engine,row)[0])
        check()
    # Keep the historical raw Clock key separate from the model-visible FP32 key.
    def legacy_keys(row, keys):
        context,tape = keys
        return (context[0],row.case.clock,context[2]),tape

    legacy = [set(),set()]
    for i in range(COUNT):
        for row in source.pairs(i,tok,blocked)[0]:
            seen.add(int(row.case.answer))
            a,b = identities(tok,engine,row)
            for pool,key in zip(legacy,legacy_keys(row,(a,b)),strict=True):
                pool.add(key)
            contexts.add(a)
            programs.add(b)
        if i%16==0:
            check()
    prior_contexts,prior_programs = contexts.copy(),programs.copy()
    protocol,trials = panel.panel(tok,check)
    if protocol!=panel.FROZEN:
        raise ValueError("unrecognized panel")
    protected = set(blocked)
    for _,pair in ii_support.value_pairs(records,seen_at_base):
        programs.update(computation(c) for c in pair if c.program)
    for t in trials:
        for c in (t.case,t.foil):
            programs.add(computation(c))
            seen.add(int(c.answer))
            if t.group in ("novel","reserved"):
                protected.add(int(c.answer))
    for _,pair in (*ii_support.action_pairs(),*serial.transfer()):
        programs.update(computation(c) for c in pair if c.program)
    transfer = reserve(engine,seen|protected,programs)
    for t in transfer:
        for c in (t.case,t.foil):
            ids = tuple(user_prompt_ids(tok,c.text))
            if ids in forbidden:
                raise ValueError("transfer collision")
            forbidden.add(ids)
            programs.add(computation(c))
            protected.add(int(c.answer))
    donors = defaultdict(list)
    for i in range(1024,source.MAX_BATCHES):
        rows,_ = source.pairs(i,tok,blocked)
        for j,kind in enumerate(source.KINDS):
            pair = rows[2*j:2*j+2]
            if all(int(r.case.answer) not in protected for r in pair):
                donors[kind,shape(pair)].append(pair)
        if i%16==0:
            check()
    counts = defaultdict(Counter)
    raw = [set(),set()]
    nominal_keys = [set(),set()]
    digest = hashlib.sha256(VERSION.encode())
    values = set()
    batches = []
    replaced = []
    initial = len(contexts),len(programs)
    for i in range(COUNT):
        nominal,_ = source.pairs(i+COUNT,tok,blocked)
        batch = []
        for j,kind in enumerate(source.KINDS):
            pair = nominal[2*j:2*j+2]
            for row in pair:
                keys = identities(tok,engine,row)
                for k,key in enumerate(legacy_keys(row,keys)):
                    label = ("context","computation")[k]
                    if key in legacy[k]:
                        counts["legacy_cross"][label]+=1
                    elif key in nominal_keys[k]:
                        counts["legacy_within_only"][label]+=1
                    nominal_keys[k].add(key)
                for k,(key,past) in enumerate(zip(keys,(prior_contexts,prior_programs),strict=True)):
                    label = ("context","computation")[k]
                    if key in past:
                        counts["prior_overlap"][label]+=1
                    if key in raw[k]:
                        counts["within_overlap"][label]+=1
                    raw[k].add(key)
            pair,errors,tries = replace_pair(tok,engine,pair,(i,j),kind,contexts,programs,
                                             forbidden,protected,donors)
            if errors:
                replaced.append((i,j,tries,sorted(errors)))
                counts["rejected"].update(errors)
            inspect_pair(targets,engine,pair,kind,counts)
            for row in pair:
                c = row.case
                v = int(c.answer)
                values.add(v)
                s = str(abs(v))
                counts["places"][str(len(s))]+=1
                counts["sign"]["negative" if v<0 else "positive" if v else "zero"]+=1
                counts["opcode"][str(c.program[0][0])]+=1
                counts["clock"][availability(c.clock)]+=1
                counts["depth"][str(depth(i))]+=1
                counts["digits"].update(k for k,yes in (
                    ("boundary",abs(v) in {10**p+x for p in range(1,6) for x in (-1,0,1)}),
                    ("internal_zero","0" in s[1:-1]),("trailing_zero",len(s)>1 and s.endswith("0")),
                    ("repeated",len(set(s))<len(s))) if yes)
                digest.update(canonical([i,depth(i),asdict(row),serial.verified(engine,c).features()]))
            batch.extend(pair)
        batches.append(tuple(batch))
        check()
    if (len(contexts)-initial[0],len(programs)-initial[1])!=(8192,8192) or values & protected:
        raise ArithmeticError("nonunique or protected exposure")
    for label,key in (("context","contexts"),("computation","computations")):
        if counts["legacy_cross"][label]+counts["legacy_within_only"][label]!=16384-audit[1024][key]:
            raise ValueError("cumulative overlap mismatch")
    if counts["labels"]["B"]!=36123:
        raise ValueError("signed length balance changed")
    fit = fit_indices(batches)
    public = dict(version=VERSION, counts=dict(counts), pairs_replaced=len(replaced),
                  contexts=8192, computations=8192, distinct=len(values),
                  semantic=digest.hexdigest(), transfer=fingerprint([asdict(t) for t in transfer]),
                  fit=fingerprint(fit), replacements=fingerprint(replaced))
    return dict(public=public,batches=[[asdict(r) for r in batch] for batch in batches],
                transfer=[asdict(t) for t in transfer],fit=fit,replaced=replaced)


def event(raw):
    return Event(raw["family"],raw["text"],Clock(**raw["clock"]),raw["answer"],
                 tuple(tuple(step) for step in raw["program"]))


def examples(data,i):
    depth(i)
    return tuple(serial.Presentation(event(r["case"]),r["neutral"]) for r in data["batches"][i])


def batch(targets,engine,rows,arm):
    if len(rows)!=16:
        raise ValueError("wrong batch size")
    return tuple(r for i in range(0,16,2) for r in target.render_pair(
        targets,engine,rows[i:i+2],target.POLICIES[arm]))
