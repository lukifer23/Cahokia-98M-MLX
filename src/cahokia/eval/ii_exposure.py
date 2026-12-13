"""CPU-only replay of reference labels. No model outputs are imputed from training targets."""

import math
import re
from collections import Counter, defaultdict

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import OPS, literals
from cahokia.data.events import BATCH, event
from cahokia.data.ii_mix import START, mixed_batch
from cahokia.data.tokenizer import encode_text
from cahokia.eval.ii_probes import numbers
from cahokia.eval.ii_transfer import labels, scenarios
from cahokia.eval.ii_writer import bit_profile


def diversity(cases):
    programs = Counter(c.program for c in cases if c.program)
    n = programs.total()
    if not n:
        return dict(rows=len(cases), calls=0)
    weights = [x/n for x in sorted(programs.values(), reverse=True)]
    slots = defaultdict(Counter)
    lengths = Counter()
    for p, count in programs.items():
        lengths[len(p)] += count
        for slot, head, op in labels(p):
            if head == 0:
                slots[slot][OPS[op]] += count
    return dict(rows=len(cases), calls=n, programs=len(programs),
                opcode_sequences=len({tuple(op for op, _, _ in p) for p in programs}),
                top1=weights[0], top10=sum(weights[:10]),
                effective_shannon=math.exp(-sum(w*math.log(w) for w in weights)),
                inverse_simpson=1/sum(w*w for w in weights), lengths=lengths, by_slot=slots)


def cues(cases):
    """Chronological split at whole-batch boundaries. No numbers, clock, punctuation or entity IDs with digits."""
    cut = len(cases)//(2*BATCH)*BATCH
    if not cut:
        return None
    rows = []
    for c in cases:
        words = tuple(w for w in re.findall(r"\w+", c.text.lower()) if w.isalpha())
        op = next((o for o, _, _ in c.program if o != 1), None)
        rows.append((words, (bool(c.program), op, c.answer)))
    result = {}
    for i, key in enumerate(("call", "first_nonload_given_call", "answer")):
        majority = Counter()
        table = defaultdict(Counter)
        for words, y in rows[:cut]:
            if y[i] is not None:
                table[words][y[i]] += 1
                majority[y[i]] += 1
        if not majority:
            continue
        fixed = majority.most_common(1)[0][0]
        n = base = hit = seen = 0
        for words, y in rows[cut:]:
            if y[i] is not None:
                seen += words in table
                guess = table[words].most_common(1)[0][0] if words in table else fixed
                n += 1
                base += fixed == y[i]
                hit += guess == y[i]
        result[key] = dict(test=n, seen=seen, majority=base, words=hit)
    return result


def support(cases):
    programs, sequences, addresses, fields = (Counter() for _ in range(4))

    def keys(p):
        return tuple(op for op, _, _ in p), tuple((i, j, x) for i, j, x in labels(p) if j)

    for c in cases:
        if c.program:
            seq, addr = keys(c.program)
            programs[c.program] += 1
            sequences[seq] += 1
            addresses[addr] += 1
            fields.update(labels(c.program))

    groups = defaultdict(Counter)
    original = [event("development", i) for i in range(32)]
    panel = [("original", c) for c in original if c.program]
    panel.extend((k, c) for group in scenarios() for k, c in group.items())
    for label, c in panel:
        p = c.program
        seq, addr = keys(p)
        counts = groups[f"{c.family}/{label}"]
        counts["cases"] += 1
        counts["sequence_seen"] += bool(sequences[seq])
        counts["address_pattern_seen"] += bool(addresses[addr])
        counts["exact_training_occurrences"] += programs[p]
        counts["sequence_training_occurrences"] += sequences[seq]
        counts["address_training_occurrences"] += addresses[addr]
        missing = False
        for field in labels(p):
            name = ("opcode", "left", "right")[field[1]] if field[1:] != (0, 0) else "halt"
            counts[name] += 1
            counts[name+"_seen"] += bool(fields[field])
            counts[name+"_occurrences"] += fields[field]
            missing |= not fields[field]
        counts["familiar" if programs[p] else "unsupported" if missing else "recombined"] += 1
    return groups


def distribution(cases):
    values = [(c.family, int(c.answer)) for c in cases if c.program]
    if not values:
        return {"n": 0}
    results = [x for _, x in values]
    return dict(**bit_profile(values), minimum=min(results), maximum=max(results),
                by_family={k: bit_profile([pair for pair in values if pair[0] == k])
                           for k in sorted({k for k, _ in values})})


def groups(cases):
    return {name: diversity([case for i, case in enumerate(cases) if a <= i % BATCH < b])
            for name, a, b in (("retained", 0, 8), ("focused", 8, 12), ("paired", 12, 16))}


def verify(cases, engine):
    for case in cases:
        if case.program:
            args = strict_literals(case.text)
            result = engine.run(case.program, args)
            if args != literals(case.text) or result.status != "ok" or str(result.value) != case.answer:
                raise ArithmeticError("training reference failed independent execution")


def prospective(tokenizer, engine, batches=4096):
    cases = []
    rejected = longest = 0
    for i in range(batches):
        group = mixed_batch(START+BATCH*i, tokenizer, engine)
        verify(group.cases, engine)
        cases.extend(group.cases)
        rejected += group.rejected_pairs
        longest = max(longest, group.longest)
    return dict(batches=batches, rejected=rejected, longest=longest, all=diversity(cases), groups=groups(cases),
                cues=cues(cases), support=support(cases))


def replay(rows, saved, tokenizer, engine, *, observe=None):
    """Cumulative weighted exposure, including repeated mastery. Separate fresh-only shortcut estimates."""
    from cahokia.data.ii_places import START as origin, verified_batch
    all_cases, canonical, mixed, fresh = [], [], [], []
    return_schedules = {"canonical": Counter(), "predicted": Counter()}
    results = []
    targets = fields = text = 0
    for r in rows:
        if r["stream"] == "text":
            text += r["useful_targets"]
        else:
            mastery = r["stream"] == "mastery"
            if ((not mastery and BATCH*r["cursor"] != len(fresh))
                    or r["predicted_programs"] != bool(not mastery and len(fresh) < origin and r["cursor"] % 2)):
                raise ValueError("event index or return schedule mismatch")
            if not mastery and len(fresh) >= START:
                factory = verified_batch if len(fresh) >= origin else mixed_batch
                group = factory(len(fresh), tokenizer, engine)
                cases = group.cases
                if ((group.longest, group.rejected_pairs, sum(bool(c.program) for c in cases)) !=
                        (r["longest"], r["rejected_pairs"], r["required_calls"])):
                    raise ValueError("mixed receipt mismatch")
                mixed.extend(cases)
            else:
                start = 0 if mastery else len(fresh) + BATCH
                cases = [event("train", start+i) for i in range(BATCH)]
            verify(cases, engine)
            nf = sum(1 for c in cases for _ in labels(c.program))
            nt = sum(len(encode_text(tokenizer, c.answer))+1+bool(c.program) for c in cases)
            if (nf, nt) != (r["program_fields"], r["useful_targets"]):
                raise ValueError("target exposure mismatch")
            if observe is not None:
                observe(r, cases)
            targets += nt
            fields += nf
            all_cases.extend(cases)
            schedule = return_schedules["predicted" if r["predicted_programs"] else "canonical"]
            schedule.update(c.family for c in cases if c.program)
            if not mastery:
                fresh.extend(cases)
            if not r["predicted_programs"]:
                canonical.extend(cases)
        if state := saved.get(r["update"]):
            if ((text, len(fresh), text+targets, fields) !=
                    (state["next_source_cursor"], state["next_event_cursor"], state["targets_seen"],
                     state["event_fields_seen"])):
                raise ValueError("checkpoint exposure mismatch")
            supplied = Counter(int(c.answer) for c in canonical if c.program)
            probes = [int(c.answer) for _, _, pair in numbers() for c in pair]
            results.append(dict(checkpoint=state, all=diversity(all_cases), fresh_cues=cues(fresh),
                                required_by_schedule={k: v.copy() for k, v in return_schedules.items()},
                                probe_values=dict(rows=len(probes), seen=sum(v in supplied for v in probes),
                                                  least_exposure=min(supplied[v] for v in probes)),
                                mixed=diversity(mixed), mixed_groups=groups(mixed), mixed_cues=cues(mixed),
                                support=support(all_cases), references=distribution(all_cases),
                                canonical_returns=distribution(canonical)))
    return results
