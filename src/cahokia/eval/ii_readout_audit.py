"""Tokenizer support, operand shortcuts and deterministic checks of the consumed II.1 prefix."""

from array import array
from collections import Counter, defaultdict
import hashlib
import re
import sys

from cahokia.campaign import artifact_home
from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import OPS
from cahokia.data.chat import user_prompt_ids
from cahokia.data.ii_places import START, verified_batch
from cahokia.data.stream import open_tokens, read_parts
from cahokia.data.tokenizer import encode_text, load_tokenizer
from cahokia.eval.ii_exposure import cues, diversity
from cahokia.eval.ii_readout_panel import CURSOR, verified
from cahokia.eval.ii_supervision import availability

TEXT = 298_795_008
PRIOR = 278_163_456


def encoding(tok):
    vocab = Counter()
    for i in range(10, tok.get_vocab_size()):
        s = tok.decode([i])
        if re.fullmatch("[0-9]+", s):
            vocab[len(s)] += 1
    lengths = defaultdict(Counter)
    for x in range(-99999,100000):
        ids = encode_text(tok, str(x))
        if tok.decode(ids) != str(x):
            raise ValueError("failed integer round trip")
        info = lengths[("negative" if x<0 else "positive_or_zero")+f"/{len(str(abs(x)))}"]
        info["numbers"] += 1
        info[str(len(ids))] += 1
        info["tokens"] += len(ids)
        info["minus_separate"] += x<0 and tok.decode(ids[:1]) == "-"
        if x < 0 and x > -99999:
            info["neighbor_length_changed"] += len(ids) != len(encode_text(tok,str(x-1)))
        if 0 <= x < 99999:
            info["neighbor_length_changed"] += len(ids) != len(encode_text(tok,str(x+1)))
    return dict(decoded_digits=vocab, lengths=lengths)


def distribution(tok, counts):
    summary = Counter()
    for token, n in counts.items():
        value = tok.decode([token])
        summary["total"] += n
        if re.fullmatch("[0-9]+", value):
            summary["digits_"+str(len(value))] += n
            summary["numeric"] += n
        elif re.search("[0-9]", value):
            summary["other_with_digit"] += n
        elif value == "-":
            summary["minus_token"] += n
    return summary


def operand_baselines(cases):
    scores = defaultdict(Counter)
    position = defaultdict(Counter)
    for case in cases:
        if not case.program:
            continue
        xs, v = strict_literals(case.text), int(case.answer)
        for j, (op, a, b) in enumerate(case.program):
            for x in ([a] if op == 1 else [a,b]):
                kind = f"literal_{x}" if x<32 else "intermediate" if x<32+j else "constant"
                position[f"{j}/{OPS[op]}"][kind] += 1
        for name in ("all", "digits_"+str(len(str(abs(v)))), "family_"+case.family):
            r = scores[name]
            r["n"] += 1
            r["literal"] += v in xs
            r["absolute_gap_le_100"] += any(abs(abs(x)-abs(v)) <= 100 for x in xs)
            r["signed_gap_le_100"] += any(abs(x-v) <= 100 for x in xs)
            r["absolute_gap_lt_100"] += any(abs(abs(x)-abs(v)) < 100 for x in xs)
            for key, p in (("first",xs[0]), ("last",xs[-1]), ("largest",max(xs,key=abs))):
                r[key+"_exact"] += p==v
                r[key+"_sign"] += (p<0)==(v<0)
                r[key+"_length"] += len(str(abs(p)))==len(str(abs(v)))
                r[key+"_units"] += abs(p)%10 == abs(v)%10
                s, t = str(abs(p)), str(abs(v))
                r[key+"_leading"] += s[0]==t[0]
                r[key+"_prefix3"] += len(t)>=3 and s[:3]==t[:3]
    # Choose frequent labels on earlier complete batches only.
    split = len(cases)//32 * 16
    base = {}
    for k, fn in (("answer", lambda x:x), ("length",lambda x:len(x.lstrip("-"))),
                  ("negative", lambda x:x.startswith("-"))):
        common = Counter(fn(c.answer) for c in cases[:split] if c.program).most_common(1)[0][0]
        trials = [fn(c.answer)==common for c in cases[split:] if c.program]
        base[k] = dict(n=len(trials), correct=sum(trials))
    return dict(operands=scores, address=position, majority=base, lexical=cues(cases),
                always_call=sum(bool(c.program) for c in cases), never_call=sum(not c.program for c in cases))


def audit(check):
    import json

    home = artifact_home()
    data = home/"data/broad-v1"
    state = json.loads((home/"milestones/cahokia-ii/ii-2h/state.json").read_bytes())
    tok = load_tokenizer(data/"tokenizer.json")
    parts = read_parts(data)
    if (state["next_event_cursor"] != CURSOR or state["next_source_cursor"] != TEXT
            or [p.digest for p in parts] != state["dataset_prefix_sha256"]
            or hashlib.sha256((data/"tokenizer.json").read_bytes()).hexdigest() != state["tokenizer_sha256"]
            or sys.byteorder != "little"):
        raise ValueError("incorrect source or cursor")
    natural = {}
    with open_tokens(parts) as stream:
        all_tokens, last = Counter(), Counter()
        for left, right, counts in [(0,PRIOR,all_tokens), (PRIOR,TEXT,last)]:
            for start in range(left,right,1<<20):
                counts.update(array("H", stream.take(start+1, min(right-start,1<<20))))
                check()
        natural["ii1"] = distribution(tok,last)
        natural["all"] = distribution(tok,all_tokens+last)
    engine = DecimalEngine()
    cases = []
    for j in range(START, CURSOR,16):
        cases.extend(verified_batch(j,tok,engine).cases)
        check()
    counts, clocks, lengths = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for c in cases:
        group = "program" if c.program else "direct"
        clocks[group][availability(c.clock)] += 1
        counts["prompts"].update(user_prompt_ids(tok,c.text))
        ids = encode_text(tok,c.answer)
        counts[group].update(ids)
        if c.program:
            target = verified(engine,c).value
            lengths[str(len(str(abs(target))))][len(ids)] += 1
    return dict(tokenizer=state["tokenizer_sha256"], natural=natural, vocabulary=encoding(tok),
                procedural={k:distribution(tok,v) for k,v in counts.items()}, clocks=clocks,
                lengths=lengths, diversity=diversity(cases), **operand_baselines(cases))
