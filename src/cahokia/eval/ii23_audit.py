"""Replay admitted II.2 examples. The proposed depth assignment is offline only."""

import json
import math
import random
import re
from collections import Counter, defaultdict
from statistics import mean

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.data.tokenizer import CONTROLS, encode_text
from cahokia.eval import ii_serialization as serial, ii_support
from cahokia.runtime import ii22

SEED = "ii23-independent-depth-v1"


def candidate_depth(i):
    """Each mod-eight stratum gets one Fast, two Standard and one Deep per 32 batches."""
    if type(i) is not int or i<0:
        raise ValueError("expected event ordinal")
    block,slot = divmod(i,32)
    rng = random.Random(f"{SEED}/{block}/{slot%8}")
    # For a fixed residue the neutral zero clocks alternate every eight
    # batches. Cross both pairs and reverse Fast/Deep in the next block.
    parity = random.Random(f"{SEED}/pair/{block//2}/{slot%8}").randrange(2)
    depths = [2]*4
    for side in range(2):
        depths[side+2*rng.randrange(2)] = 1 if (parity+side+block)%2 else 3
    return depths[slot//8]


def taxonomy(tok):
    """ByteLevel vocabulary, decoded one token at a time. No UTF-8 replacement is a digit."""
    out = []
    for i in range(tok.get_vocab_size()):
        text = tok.decode([i],skip_special_tokens=False)
        if i<len(CONTROLS):
            if text!=CONTROLS[i]:
                raise ValueError("wrong control vocabulary")
            kind = {5:"turn",6:"tool"}.get(i,"control")
        elif text in ("-","+"):
            kind = "minus" if text=="-" else "plus"
        elif re.fullmatch("[0-9]+",text):
            kind = "single" if len(text)==1 else "leading_zero" if text.startswith("0") else "multiple"
        elif re.fullmatch(r"[ \t\n\r]+[0-9]+",text):
            kind = "space_number"
        elif re.fullmatch(r"[-+][0-9]+",text):
            kind = "signed_number"
        else:
            kind = "fragment" if "\ufffd" in text else "ordinary"
        out.append(kind)
    if (out.count("single")!=10 or out.count("minus")!=1 or out.count("signed_number")
            or [out[i] for i in encode_text(tok,"-8")]!=["minus","single"]):
        raise ValueError("unexpected numerical vocabulary")
    return out


def dependence(table):
    """Rows are depth classes. Cramér's V describes exposure, not significance."""
    totals = sum(table.values(),Counter())
    n = totals.total()
    chi = 0.
    for row in table.values():
        for key,count in totals.items():
            expected = row.total()*count/n
            chi += (row[key]-expected)**2/expected
    return dict(n=n, counts=table, v=math.sqrt(chi/(n*min(len(table)-1,len(totals)-1))) if min(len(table),len(totals))>1 else 0.)


def arithmetic(case):
    if len(case.program)!=1:
        return None
    op,i,j = case.program[0]
    if op not in (2,3) or max(i,j)>=32:
        return None
    xs = strict_literals(case.text)
    x,y = xs[i],xs[j]*(1 if op==2 else -1)
    if x+y!=int(case.answer):
        raise ValueError("incorrect arithmetic")
    a,b = sorted((abs(x),abs(y)),reverse=True)
    addition = x*y>=0
    while a:
        if (a%10+b%10>=10 if addition else a%10<b%10):
            return "carry" if addition else "borrow"
        a,b = a//10,b//10
    return "plain"


def attributes(i,j,r,tok):
    c = r.case
    v = None if c.answer=="unknown" else int(c.answer)
    sign = "unknown" if v is None else "zero" if not v else "positive" if v>0 else "negative"
    family = "neutral" if r.neutral else "threshold" if j>=12 else "structured" if i%2 else "action"
    clock = f"{int(c.clock.utc is not None)}{int(c.clock.elapsed is not None)}"
    features = dict(family=family, sign=sign, length=len(str(abs(v))) if v is not None else "missing",
                    clock=clock, opcode=c.program[0][0] if c.program else "none",
                    final_op=c.program[-1][0] if c.program else "none", instructions=len(c.program),
                    tokens=len(encode_text(tok,c.answer)), role="supplied" if r.neutral else
                    "call" if c.program else "unknown" if v is None else "read")
    if r.neutral:
        features.update(neutral_zero=int(not v), neutral_sign=sign, neutral_clock=clock, neutral_length=features["length"],
                        format=serial.PROMPTS.index(r.neutral))
        if not v:
            features.update(zero_clock=clock)
    else:
        features["template"] = c.text.split()[0]
        if family=="threshold":
            features["direction"] = "below" if "below" in c.text else "at_least"
            features["threshold_role"] = features["role"]
        elif family=="structured":
            features["structured_kind"] = i//2%5
    kind = arithmetic(c)
    if kind:
        features["decimal"] = kind
    return features


def selection(actions,examples):
    rows = defaultdict(list)
    patterns = Counter()
    for ((i,layout,j),pair),answers in zip(ii_support.action_pairs(),actions,strict=True):
        a,b = answers
        if a["required"] or not b["required"]:
            raise ValueError("action order")
        patterns[("both" if b["called"] else "wrong") if a["called"] else
                 ("correct" if b["called"] else "neither")] += 1
        text = pair[0].text
        keys = ["overall",f"clock_{j}",f"root_{i}",f"operation_{pair[1].program[0][0]}",
                "intro_"+text.split()[0],"verb_"+text.split()[-2],f"compute_first_{int(layout>=2)}",
                "read_key_"+text.split()[-1].strip("."),f"negative_{int(int(pair[0].answer)<0)}",
                f"large_{int(abs(int(pair[0].answer))>=45)}"]
        for k in keys:
            rows[k].append((a,b))
    def summarize(pairs):
        x,y = zip(*pairs)
        def stats(g):
            return dict(p=mean(r["probability"] for r in g),calls=sum(r["called"] for r in g),
                        valid=sum(r["ok"] for r in g),correct=sum(r["correct"] for r in g),
                        exact=sum(r["exact"] for r in g),
                        joint=sum(r["called"] and r["correct"] and r["exact"] and r["terminated"] for r in g))
        return dict(n=len(x),read=stats(x),compute=stats(y),contrast=mean(
            b["probability"]-a["probability"] for a,b in pairs))
    def words(text):
        return set(re.findall("[a-z]+",text.lower()))
    support = [words(c.text) for c in examples]
    def closest(s):
        return max(len(s&t)/len(s|t) for t in support)
    for (_,pair),ab in zip(ii_support.action_pairs(),actions,strict=True):
        ratio = closest(words(pair[0].text))
        rows[f"similarity_{int(ratio*10)}"].append(ab)
    return dict(patterns=patterns,groups={k:summarize(v) for k,v in rows.items()})


def audit(old,pairs,check):
    tok = pairs[0][2]
    data = json.loads((ii22.ROOT/"docs/figures/ii-serialization.json").read_bytes())
    engine = DecimalEngine()
    held = serial.exclusions(tok,check)
    if serial.inspect(tok,engine,held,check)["windows"][160]["sha256"]!=ii22.PREFIX:
        raise ValueError("prefix mismatch")
    events = []
    logs = {r["log_sha256"]:r for r in data["training"]["sessions"]}
    for path in sorted((ii22.artifact_home()/"runs/managed/cahokia-ii").glob("*-hybrid.jsonl")):
        with path.open() as f:
            h = json.loads(f.readline())
            if h.get("events")!=ii22.VERSION:
                continue
            if h["ledger_row_id"]!=logs.pop(ii22.sha(path))["ledger"]:
                raise ValueError("unrecognized log")
            for row in map(json.loads,f):
                if row.get("stream")=="events":
                    events.append(row)
    if logs or len(events)!=160:
        raise ValueError("missing sessions")
    tables = {name:defaultdict(lambda:defaultdict(Counter)) for name in ("applied","candidate")}
    rules, retry = [],Counter()
    for i,row in enumerate(events):
        if ((True,row["cursor"],row["depth"])!=ii22.stream(row["update"]-1)
                or row["cursor"]*16!=ii22.EVENT+16*i or row["update"]!=ii22.BASE+5*(i+1)):
            raise ValueError("schedule discrepancy")
        batch = serial.examples(i,held[0])
        rng = random.Random(f"{serial.SEED}/train/integrated/{i}")
        for attempt in range(128):
            cases = list(serial.integrated(i,rng))
            if all(c.answer=="unknown" or int(c.answer) not in held[0] for c in cases):
                break
        if cases!=[r.case for r in batch[8:]]:
            raise ValueError("retry mismatch")
        retry[attempt]+=1
        if i%2==0:
            rules += cases[:4]
        targets = sum(len(encode_text(tok,r.case.answer))+1+int(bool(r.case.program and not r.neutral)) for r in batch)
        fields = sum(sum(1 for _ in serial.labels(c.program)) for c in cases)
        if (targets,fields)!=(row["useful_targets"],row["program_fields"]):
            raise ValueError("supervision mismatch")
        for j,r in enumerate(batch):
            for key,value in attributes(i,j,r,tok).items():
                for name,d in (("applied",row["depth"]),("candidate",candidate_depth(i))):
                    tables[name][key][d][str(value)]+=1
        check()
    return dict(vocab=Counter(taxonomy(tok)),retries=retry,
                exposure={k:{f:dependence(t) for f,t in v.items()} for k,v in tables.items()},
                actions=[selection(r["result"]["actions"],rules) for r in old],
                copy=[Counter(x["copy"]["stop"] for x in r["result"]["numbers"] if "copy" in x) for r in old])
