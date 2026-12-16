"""Exact completion overlap in the accepted stream, with independent exposure boundaries."""

from collections import Counter, defaultdict
from hashlib import sha256

from cahokia.iii.corpus import as_bytes
from .completion import LENGTH, MINIMUM, check_counts, positions

VERSION = "confluence-completion-overlap-v1"
PARENT = 94466048
MATCHED = 106000384
END = 944656384


def scope(corpus):
    if corpus.targets != END:
        raise ValueError("different accepted corpus")
    return dict(
        version=VERSION,
        train=corpus.receipt["files"]["train.bin"],
        ends=[PARENT, MATCHED, END],
    )


def occurrences(handle, pairs, ends, digest, guard, *, chunk=2**20):
    """Count a match once, when its final ID enters the consumed prefix."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if not pairs or not 0 < ends[0] < ends[1] < ends[2] or chunk < 1:
        raise ValueError("incomplete exposure boundaries")
    lookup = defaultdict(list)
    results = []
    for i, (prefix, target) in enumerate(pairs):
        if len(prefix) != 2 * MINIMUM or len(target) != 2 * LENGTH:
            raise ValueError("wrong overlap width")
        lookup[target].append((i, prefix))
        results.append(dict(target=[0] * 3, context=[0] * 3))
    width = 2 * LENGTH
    dtype = pa.binary(width)
    needles = pa.array(list(lookup), type=dtype)
    sha = sha256()
    total = 0
    tail = b""
    while block := handle.read(chunk * 2):
        guard()
        if len(block) % 2:
            raise ValueError("truncated packed token")
        sha.update(block)
        start = total - len(tail) // 2
        total += len(block) // 2
        data = tail + block
        lo = max(0, len(tail) // 2 - LENGTH + 1)
        stop = len(data) // 2 - LENGTH + 1
        # Each fixed-width binary column covers one alignment in the ID stream.
        for offset in range(lo, min(lo + LENGTH, stop)):
            n = 1 + (stop - offset - 1) // LENGTH
            view = memoryview(data)[2 * offset : 2 * offset + n * width]
            column = pa.Array.from_buffers(dtype, n, [None, pa.py_buffer(view)])
            hits = pc.indices_nonzero(pc.is_in(column, value_set=needles))
            for k in hits.to_pylist():
                pos = offset + LENGTH * k
                last = start + pos + LENGTH - 1
                slot = int(last > ends[0]) + int(last > ends[1])
                token = 2 * pos
                for i, context in lookup[data[token : token + width]]:
                    results[i]["target"][slot] += 1
                    if pos >= MINIMUM and data[token - 2 * MINIMUM : token] == context:
                        results[i]["context"][slot] += 1
        tail = data[-2 * (MINIMUM + LENGTH - 1) :]
    if total != ends[-1] + 1 or sha.hexdigest() != digest:
        raise ValueError("changed packed stream")
    return results


def measure(corpus, expected, guard):
    if expected != scope(corpus):
        raise ValueError("unmatched packed stream")
    pairs = []
    order = []
    for d, g, doc, _, ids in corpus.documents():
        for p in positions(len(ids)):
            order.append((d, g, doc, p))
            pairs.append(
                (as_bytes(ids[p - MINIMUM : p]), as_bytes(ids[p : p + LENGTH]))
            )
    with (corpus.path / "train.bin").open("rb") as f:
        hits = occurrences(f, pairs, expected["ends"], expected["train"], guard)
    return [
        dict(domain=d, group=g, document=doc, position=p, **r)
        for (d, g, doc, p), r in zip(order, hits, strict=True)
    ]


def stratified(records, observations):
    """Keep reference cut counts fixed and distinguish repeats from full context overlap."""
    table = defaultdict(Counter)
    samples = [(r, i) for r in observations for i in r["cuts"]]
    for x, (row, cut) in zip(records, samples, strict=True):
        if (
            any(row[k] != x[k] for k in ("domain", "group", "document"))
            or cut["position"] != x["position"]
            or cut["score"]["n"] != 1
            or len(x["context"]) != 3
            or len(x["target"]) != 3
            or any(
                not 0 <= a <= b for a, b in zip(x["context"], x["target"], strict=True)
            )
        ):
            raise ValueError("changed overlap evidence")
        check_counts(cut["score"])
        for key in ("target", "context"):
            phase = next(
                (
                    k
                    for k, n in zip(("parent", "matched", "later"), x[key], strict=True)
                    if n
                ),
                "absent",
            )
            for d in ("pooled", row["domain"]):
                table[d + "/" + key + "/" + phase].update(cut["score"])
    return {k: dict(v) for k, v in table.items()}
