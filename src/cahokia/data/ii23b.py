"""Answer serialization for the proposed II.3b comparison. Never used by generation."""

import re
from dataclasses import dataclass

from cahokia.compute import MAX_I32, MIN_I32
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, LENGTH
from cahokia.data.tokenizer import CONTROLS, encode_text
from cahokia.eval import ii23_pairs as legacy

BPE = "ii23b-bpe-v1"
DIGITS = "ii23b-digits-v1"
POLICIES = {"A": BPE, "B": DIGITS}
# Observed literal IDs, checked independently against the registered vocabulary at admission.
ALPHABET = dict(zip("-0123456789", (22, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34), strict=True))
TURN, CALL, PAD = 5, 6, 1


def digit_ids(text):
    if (not isinstance(text, str) or len(text)>11 or
            not re.fullmatch(r"0|-?[1-9][0-9]{0,9}", text) or not MIN_I32 <= int(text) <= MAX_I32):
        raise ValueError("expected a canonical signed 32-bit integer")
    return tuple(ALPHABET[c] for c in text) + (TURN,)


class Targets:
    def __init__(self, tok):
        self.tok = tok
        for i, special in enumerate(CONTROLS):
            if tok.token_to_id(special)!=i or tok.decode([i], skip_special_tokens=False)!=special:
                raise ValueError("changed control vocabulary")
        for c, i in ALPHABET.items():
            if tok.token_to_id(c)!=i or encode_text(tok,c)!=[i] or tok.decode([i])!=c:
                raise ValueError("changed signed decimal alphabet")

    def render(self, text, policy):
        individual = digit_ids(text)
        if policy == DIGITS:
            ids = individual
        elif policy == BPE:
            ids = (*encode_text(self.tok, text), TURN)
        else:
            raise ValueError("unknown target policy")
        if (ids[0] == ALPHABET["-"]) != text.startswith("-") or any(
                x < len(CONTROLS) for x in ids[:-1]) or self.tok.decode(
                    list(ids[:-1]), skip_special_tokens=False).encode() != text.encode("ascii"):
            raise ValueError("lossy target")
        return ids


@dataclass(frozen=True)
class Row:
    inputs: tuple
    labels: tuple
    active: tuple
    marker: int
    clock: tuple
    payload: tuple
    decision: int

    @property
    def turn(self):
        return self.labels.index(TURN, self.marker)


def align(prompt, answer, clock, payload, offset):
    """Position m consumes the marker and predicts the first numerical token."""
    if (len(prompt)<3 or prompt[0]!=3 or tuple(prompt[-2:])!=(TURN,4)
            or any(x<10 for x in prompt[1:-2]) or len(answer)<2 or answer[-1]!=TURN
            or any(x<10 for x in answer[:-1]) or not 0<=offset<len(answer)
            or len(payload)!=48 or len(clock)!=12 or payload[40]!=1 or payload[10]!=1):
        raise ValueError("malformed supplied-result example")
    m = len(prompt)
    pad = LENGTH-m-len(answer)
    if pad < 0:
        raise ValueError("overlong answer")
    seq = (*prompt, CALL, *answer)
    # Turn is the last label. No marker prediction, program fields or second turn.
    return Row(seq[:-1]+(PAD,)*pad, seq[1:]+(PAD,)*pad,
               (False,)*m+(True,)*len(answer)+(False,)*pad, m, tuple(clock),
               tuple(payload), m+offset)


def check_pair(a, b):
    k = a.decision
    if (k != b.decision or a.marker != b.marker or a.clock != b.clock or
            a.payload[32:] != b.payload[32:] or a.payload[:32] == b.payload[:32] or
            a.inputs[:k+1] != b.inputs[:k+1] or a.labels[k] == b.labels[k] or
            not a.active[k] or not b.active[k]):
        raise ValueError("unmatched causal decision")


def render_pair(targets, engine, pair, policy):
    left, right = pair
    if any(r.neutral not in legacy.serial.PROMPTS or r.case.family!="payload" for r in pair):
        raise ValueError("unapproved prompt")
    answers = [targets.render(r.case.answer,policy) for r in pair]
    k = legacy.decision(*answers)
    rows = []
    for row, ids in zip((left,right),answers,strict=True):
        result = legacy.serial.verified(engine,row.case)
        rows.append(align(user_prompt_ids(targets.tok,row.neutral),ids,
                          row.case.clock.features(),result.features(),k))
    check_pair(*rows)
    return tuple(rows)


def tensors(batch):
    import mlx.core as mx
    if len(batch)!=BATCH:
        raise ValueError("incomplete batch")
    return tuple(mx.array([getattr(row,k) for row in batch])
                 for k in ("inputs","labels","active","clock","marker","payload","decision"))
