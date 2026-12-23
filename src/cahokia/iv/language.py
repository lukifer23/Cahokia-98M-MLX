"""Per-domain NLL on fixed, freshly held-out bytes. Document controls are never scored."""

import math
import time
import mlx.core as mx
import numpy as np

from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.config import DOC

from .corpus import DOMAINS


def byte_lengths(tokenizer):
    # Every character of the byte-level BPE vocabulary is one original byte,
    # including pieces of a Unicode scalar that cross a context boundary.
    lengths = np.zeros(tokenizer.get_vocab_size(), np.int64)
    for word, k in tokenizer.get_vocab().items():
        if k >= len(CONTROLS):
            lengths[k] = len(word)
    return lengths


def measure(model, corpus, tick, *, split="dev", steps=1, context=1024, depth=2):
    if split not in ("dev", "blind") or steps <= 0 or context < 32:
        raise ValueError("invalid evaluation partition")
    start = time.monotonic()
    size = byte_lengths(corpus.tokenizer)
    values = {}
    for name in DOMAINS:
        page = corpus.page(name, split)
        n = min(steps, (len(page) - 1) // context)
        if n == 0:
            raise ValueError("empty language sample")
        nll = 0.0
        nbytes = labels = 0
        for j in range(n):
            tick()
            body = np.array(page[j * context : (j + 1) * context + 1], np.int32)
            mask = body[1:] != DOC
            x = mx.array(body[None, :-1])
            y = mx.array(body[None, 1:])
            raw = mx.fast.cross_entropy(model(x, depth), y)
            nll += mx.sum(mx.where(y != DOC, raw.astype(mx.float32), 0)).item()
            labels += int(mask.sum())
            nbytes += int(size[body[1:]].sum())
        if not math.isfinite(nll) or nll <= 0 or not nbytes:
            raise ArithmeticError("invalid language loss")
        values[name] = dict(labels=labels, bytes=nbytes, nll=nll, bpb=nll / (math.log(2) * nbytes))
    total_bytes = sum(k["bytes"] for k in values.values())
    return dict(
        split=split,
        context=context,
        depth=depth,
        domains=values,
        bytes=total_bytes,
        bpb=sum(k["nll"] for k in values.values()) / (math.log(2) * total_bytes),
        seconds=time.monotonic() - start,
    )
