"""Check packed labels and price a source rebalance by index, without copying any text."""

from array import array
from collections import Counter, defaultdict, deque
from hashlib import sha256
from mmap import mmap, ACCESS_READ
import sqlite3
import sys

from cahokia.data.mixture import UniqueDocuments, signature
from cahokia.iii.artifacts import root, sha
from cahokia.iii.config import DOC
from cahokia.iii.corpus import index_entries
from cahokia.iii.sources import checked_path, split

VERSION = "iii-tail-index-v1"
REWEIGHT = dict(
    educational=40, encyclopedic=15, python=16, math=13, science=7, records=6, dialogue=3
)
HORIZON = 240_000_000


def alternative(documents, guard, mix=REWEIGHT, horizon=HORIZON):
    """Stable per-domain FIFO. Use every whole unconsumed document exactly once."""
    queues = {d: deque() for d in mix}
    if sum(mix.values()) != 100 or min(mix.values()) <= 0:
        raise ValueError("invalid proposal")
    for i, (d, n) in enumerate(documents):
        queues[d].append((i, n))
    if min(map(len, queues.values())) < 1:
        raise ValueError("missing domain")
    written = Counter()
    total = 0
    order = array("I")
    while total < horizon:
        if len(order) % 4096 == 0:
            guard()
        d = max(sorted(mix), key=lambda x: mix[x] * (total + 1) - 100 * written[x])
        if not queues[d]:
            raise ValueError("insufficient distinct admission")
        index, n = queues[d].popleft()
        order.append(index)
        written[d] += n
        total += n
    mid = len(order)
    order.extend(sorted(i for q in queues.values() for i, _ in q))
    if len(order) != len(documents) or set(order) != set(range(len(documents))):
        raise ArithmeticError("not a permutation")
    tail = Counter()
    for index in order[mid:]:
        d, n = documents[index]
        tail[d] += n
    if sys.byteorder != "little":
        order.byteswap()
    return dict(
        version=VERSION,
        index_sha256=sha256(order).hexdigest(),
        index_bytes=len(order) * 4,
        first_documents=mid,
        documents=len(documents),
        first=written,
        remainder=tail,
    )


def audit(cfg, corpus, name, guard, foundation, endpoint):
    target = corpus.targets
    if not 0 < foundation < endpoint < target - HORIZON:
        raise ValueError("invalid analysis range")
    cuts = {
        "foundation": (0, foundation),
        "matched": (foundation, endpoint),
        "ramp": (0, (target + 1) // 6),
        "next_120m": (foundation, foundation + 120000000),
        "next_240m": (foundation, foundation + HORIZON),
        "all": (0, target),
        "post_ramp": ((target + 1) // 6, target),
        "last_120m": (target - 120000000, target),
    }
    windows = {k: Counter() for k in cuts}
    counts = defaultdict(Counter)
    shard_counts = defaultdict(Counter)
    groups = defaultdict(Counter)
    train_hashes = set()
    dev_hashes = set()
    dev_groups = set()
    future = []
    db = sqlite3.connect(":memory:")
    seen = UniqueDocuments(db)
    for domain, g, h, _, ids in corpus.documents():
        sig = signature(corpus.tokenizer.decode(ids[1:]))
        if sig[0].hex() != h or not seen.consider(sig):
            raise ValueError("duplicate development record")
        dev_hashes.add(bytes.fromhex(h))
        dev_groups.add(bytes.fromhex(g))
        counts[domain]["dev"] += 1
    excluded = {k: {bytes.fromhex(x) for x in v} for k, v in corpus.spec["exclude"].items()}
    archive = 0
    for sh in corpus.spec["shards"]:
        guard()
        file = checked_path(root("input", name), sh)
        if sha(file, tick=guard) != sh["sha256"]:
            raise ValueError("staged input changed")
        archive += file.stat().st_size
    marker = DOC.to_bytes(2, "little")
    expected = 0
    truncated = False
    with (
        (corpus.path / "train.bin").open("rb") as handle,
        mmap(handle.fileno(), 0, access=ACCESS_READ) as data,
    ):
        for ix, (start, n, raw, shard, row, _, group, digest) in enumerate(
            index_entries(corpus.path / "train.idx")
        ):
            if ix % 2048 == 0:
                guard()
            end = start + n
            if (
                start != expected
                or n < 1
                or data[2 * start : 2 * start + 2] != marker
                or split(corpus.spec["seed"], group.hex()) != "train"
                or group in dev_groups
                or group in excluded["groups"]
                or digest in dev_hashes
                or digest in train_hashes
                or digest in excluded["documents"]
            ):
                raise ValueError("packed record overlap, boundary or grouping")
            expected = end
            train_hashes.add(digest)
            sh = corpus.spec["shards"][shard]
            d = sh["domain"]
            stats = counts[d]
            if not 1 <= row <= corpus.meta["sources"][sh["name"]]["rows"]:
                raise ValueError("absent source row")
            groups[d][group] += n - int(start == 0)
            shard_counts[sh["name"]]["all"] += n - int(start == 0)
            shard_counts[sh["name"]]["foundation"] += max(
                0, min(end, foundation + 1) - max(1, start)
            )
            stats["documents"] += 1
            stats["over_context"] += n > cfg.training.context
            stats["cross_context"] += (
                start // cfg.training.context != (end - 1) // cfg.training.context
            )
            for k, (a, b) in cuts.items():
                windows[k][d] += max(0, min(b + 1, end) - max(a + 1, start))
            if start >= endpoint + 1 and end <= target:
                if not future:
                    tail_start = ix
                    tail_offset = start
                future.append((d, n))
            # Uniform digest sample of complete documents, plus the only possible truncation.
            if digest[0] == 0 or end == target + 1:
                ids = array("H", data[2 * (start + 1) : 2 * end])
                if sys.byteorder != "little":
                    ids.byteswap()
                text = corpus.tokenizer.decode(list(ids))
                if end == target + 1 and len(text.encode()) != raw:
                    truncated = True
                    continue
                sig = signature(text)
                if (
                    len(text.encode()) != raw
                    or sig[0] != digest
                    or any(a in excluded["anchors"] for a in sig[1])
                    or not seen.consider(sig)
                ):
                    raise ValueError("sampled text failed content integrity")
                stats.update(
                    sample=1,
                    sample_question="?" in text,
                    sample_steps="step" in text.lower(),
                    sample_multiline="\n" in text,
                )
    db.close()
    if (
        expected != target + 1
        or windows["all"] != corpus.meta["target_counts"]
        or any(sum(windows[k].values()) != b - a for k, (a, b) in cuts.items())
    ):
        raise ValueError("natural denominator")
    for d, c in groups.items():
        counts[d].update(
            groups=len(c),
            top_group=max(c.values()),
            top_ten=sum(v for _, v in c.most_common(10)),
        )
    alternative_index = alternative(future, guard)
    return dict(
        windows=windows,
        shards=shard_counts,
        domains=counts,
        train_documents=len(train_hashes),
        original_mix=corpus.spec["mix"],
        dev_groups=len(dev_groups),
        archive=archive,
        final_truncated=truncated,
        proposal=dict(
            alternative_index, first_row=tail_start, offset=tail_offset, mix=REWEIGHT
        ),
    )
