"""Fit IV BPE only on fresh train records, pack bounded shards, then shuffle whole documents."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import os
import re
import struct

import numpy as np
import tokenizers

from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.config import ASSISTANT, DOC, TURN, USER, fingerprint, DIGITS, MINUS

from .acquire import catalog
from .campaign import GIB, file_hash, home, put, read, session, sync
from .curate import checked_blocks, partition, records, verify
from .sources import DOMAINS, RATIO
from .spec import SEED, VOCAB
from .tokenizer import fit, load, POLICY

FORMAT = "assembly-u16-1"
SPLITS = ("train", "dev", "blind")
NATURAL = 4096
TARGET = 1_200_000_000
# Every entry identifies a private attributed parent record. Sizes count controls as well.
INDEX = np.dtype(
    [
        ("start", "<u8"),
        ("length", "<u4"),
        ("bytes", "<u4"),
        ("part", "<u2"),
        ("record", "<u4"),
        ("source", "<u2"),
        ("split", "u1"),
        ("boundary", "<u2"),
        ("root", "V32"),
        ("exact", "V32"),
    ]
)
WIDTHS = tuple(p * 4 // 5 for p in RATIO)  # 80 batches, balanced at depths 1:2:1 in each domain.
TILE = sum(WIDTHS)
LANGUAGES = (*DOMAINS, "instruction")
SIGNALS = {
    "revision": re.compile(
        r"\b(?:corrected|correction|revised|updated|previously|instead of)\b", re.I
    ),
    "chronology": re.compile(
        r"\b(?:earlier|subsequently|before|after|elapsed|yesterday|tomorrow)\b", re.I
    ),
    "record": re.compile(
        r"\b(?:stock|inventory|quantity|count|balance|units|records?|receipts?)\b", re.I
    ),
    "number": re.compile(r"\b[0-9]+\b"),
    "instructions": re.compile(r"(?m)^(?:[1-9][.)] |Step [1-9]|How to )"),
    "test": re.compile(r"(?m)^\s*(?:def test_|class Test|assert )"),
    "docstring": re.compile(r"""(?m)^\s*(?:"{3}|'{3})"""),
}


def directory():
    return home() / "corpus"


def private_folder(path):
    if path.resolve() != path:
        raise ValueError("redirected corpus path")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def commit(tmp, dst):
    if dst.is_symlink() or tmp.resolve() != tmp or dst.resolve() != dst:
        raise ValueError("redirected pack file")
    sync(tmp)
    os.replace(tmp, dst)
    sync(dst.parent)


def sample(meta, counts, tick):
    # Spread the fit across early, middle and late material in each natural domain.
    for domain, pct in zip(DOMAINS, RATIO, strict=True):
        blocks = [b for b in meta["blocks"] if b["domain"] == domain and b["documents"]]
        if not blocks:
            raise ValueError("empty natural domain")
        picks = np.linspace(0, len(blocks) - 1, num=min(8, len(blocks)), dtype=int)
        budget = (48 << 20) * pct // (100 * len(picks))
        for i in picks:
            used = 0
            for r in records(home() / "curated" / blocks[i]["name"]):
                if r["split"] != "train" or r["reply"]:
                    continue
                yield r["text"]
                tick()
                used += len(r["text"].encode())
                if used >= budget:
                    break
            counts[domain] += used


def tokenizer_for(meta, root, tick):
    identity = fingerprint(meta)
    path = root / "tokenizer.json"
    receipt = root / "bpe.json"
    if receipt.exists():
        doc = read(receipt)
        if doc["source"] != identity or doc["policy"] != POLICY:
            raise ValueError("BPE was fit on different input")
        verify(path, doc["sha256"], tick)
        return load(path), doc
    counts = Counter()
    t, digest = fit(sample(meta, counts, tick))
    tmp = root / ".bpe"
    if tmp.is_symlink():
        raise ValueError("unsafe tokenizer stage")
    t.save(str(tmp))
    commit(tmp, path)
    persisted = load(path)
    if t.get_vocab() != persisted.get_vocab():
        raise ValueError("BPE persistence changed its vocabulary")
    doc = dict(
        policy=POLICY,
        source=identity,
        sha256=file_hash(path),
        training_sample=digest,
        training_bytes=counts,
        tokenizers=tokenizers.__version__,
        vocab=VOCAB,
        controls=list(CONTROLS),
        minus=MINUS,
        digits=list(DIGITS),
    )
    put(receipt, doc)
    return persisted, doc


def batches(path):
    pack = []
    size = 0
    for n, row in enumerate(records(path)):
        pack.append((n, row))
        size += len(row["text"]) + len(row["reply"])
        if size >= 384 * 1024 or len(pack) >= 256:
            yield pack
            size = 0
            pack = []
    if pack:
        yield pack


def tokens(t, texts):
    seqs = [row.ids for row in t.encode_batch_fast(texts, add_special_tokens=False)]
    if t.decode_batch(seqs, skip_special_tokens=False) != texts:
        raise ValueError("IV text byte round trip")
    if any(not ids or min(ids) < len(CONTROLS) or max(ids) >= VOCAB for ids in seqs):
        raise ValueError("untrusted control or empty document")
    return seqs


def encoded(t, part, sources, batch, dialogue, stats, signals):
    seqs = tokens(t, [r["text"] for _, r in batch])
    if dialogue:
        replies = tokens(t, [r["reply"] for _, r in batch])
    for j, (record, r) in enumerate(batch):
        if partition(r["root"]) != r["split"] or bool(r["reply"]) != dialogue:
            raise ValueError("wrong group partition or stream")
        text = r["text"]
        body = seqs[j]
        boundary = 0
        if dialogue:
            # Index of assistant boundary. Call decision and first answer use this position.
            boundary = len(body) + 2
            ids = [USER, *body, TURN, ASSISTANT, *replies[j], TURN]
            if len(ids) > 1025:
                stats["over_context"] += 1
                continue
            text += r["reply"]
        else:
            ids = [DOC, *body]
        n = len(ids)
        size = len(text.encode())
        split = r["split"]
        stats[f"{split}_positions"] += n
        stats[f"{split}_documents"] += 1
        stats[f"{split}_bytes"] += size
        if split == "train":
            stats[r["source"]] += n
            if dialogue:
                stats["assistant_targets"] += n - boundary - 1
            for name, pattern in SIGNALS.items():
                if pattern.search(text):
                    signals[name] += 1
        yield (
            (
                n,
                size,
                part,
                record,
                sources[r["source"]],
                SPLITS.index(split),
                boundary,
                bytes.fromhex(r["root"]),
                bytes.fromhex(r["exact"]),
            ),
            ids,
        )


def to_shard(t, root, i, block, sources, tick):
    tag = f"shard-{i:04}"
    path = root / (tag + ".json")
    if path.exists():
        doc = read(path)
        if doc["parent"] != block["sha256"] or doc["bpe"] != file_hash(
            root.parent / "tokenizer.json"
        ):
            raise ValueError("changed encoding source")
        for name, digest in doc["files"].items():
            verify(root / name, digest, tick)
        return doc
    stats = Counter()
    signals = Counter()
    index = []
    total = 0
    out = root / (tag + ".bin")
    idx = root / (tag + ".idx")
    tmp = out.with_suffix(".packing")
    if tmp.is_symlink():
        raise ValueError("redirected shard")
    with tmp.open("wb") as f:
        for batch in batches(home() / "curated" / block["name"]):
            tick()
            for entry, ids in encoded(
                t, i, sources, batch, block["domain"] == "instruction", stats, signals
            ):
                f.write(np.asarray(ids, dtype="<u2").tobytes())
                index.append((total, *entry))
                total += len(ids)
    commit(tmp, out)
    tmp.write_bytes(np.array(index, dtype=INDEX).tobytes())
    commit(tmp, idx)
    if total * 2 != out.stat().st_size or len(index) + stats["over_context"] != block["documents"]:
        raise ValueError("incomplete encoding")
    doc = dict(
        domain=block["domain"],
        parent=block["sha256"],
        bpe=file_hash(root.parent / "tokenizer.json"),
        counts=stats,
        signals=signals,
        files={p.name: file_hash(p) for p in (out, idx)},
    )
    put(path, doc)
    return doc


def merged(root, domain, parts, tick):
    """Keep each split on its own files, with deterministic whole-document order."""
    raw = root / "shards"
    arrays = []
    pages = {}
    for i in parts:
        idx = np.fromfile(raw / f"shard-{i:04}.idx", dtype=INDEX)
        if not len(idx):
            continue
        page = np.memmap(raw / f"shard-{i:04}.bin", mode="r", dtype="<u2")
        if (
            np.any(idx["part"] != i)
            or np.any(idx["start"] + idx["length"] != np.cumsum(idx["length"], dtype=np.uint64))
            or int(idx[-1]["start"]) + int(idx[-1]["length"]) != len(page)
        ):
            raise ValueError("shard boundaries")
        pages[i] = page
        arrays.append(idx)
    indices = np.concatenate(arrays)
    info = {}
    for k, name in enumerate(SPLITS):
        records = indices[indices["split"] == k].copy()
        if not len(records):
            raise ValueError(f"no {domain} documents for {name}")
        rng = np.random.default_rng([SEED, LANGUAGES.index(domain), k])
        rng.shuffle(records)
        tokens = root / (domain + "-" + name + ".bin")
        index = tokens.with_suffix(".idx")
        tmp = tokens.with_suffix(".merge")
        if tmp.is_symlink():
            raise ValueError("redirected merge")
        at = 0
        with tmp.open("wb", buffering=2 << 20) as f:
            for number, row in enumerate(records):
                lo = int(row["start"])
                n = int(row["length"])
                piece = pages[int(row["part"])][lo : lo + n]
                if len(piece) != n or piece[0] != (USER if domain == "instruction" else DOC):
                    raise ValueError("wrong document control")
                f.write(piece.tobytes())
                records["start"][number] = at
                at += n
                if number % 2048 == 0:
                    tick()
        if at * 2 != tmp.stat().st_size:
            raise ValueError("wrong physical stream length")
        commit(tmp, tokens)
        tmp.write_bytes(records.tobytes())
        commit(tmp, index)
        info[name] = dict(
            positions=at,
            documents=len(records),
            groups=len(np.unique(records["root"])),
            bytes=int(records["bytes"].sum()),
            targets=int((records["length"] - records["boundary"] - 1).sum()),
            files={p.name: file_hash(p, tick) for p in (tokens, index)},
        )
    return info, indices


@lru_cache(128)
def tile(tile_id):
    """An independent permutation per 80 applications. Local offsets never skip or repeat."""
    if type(tile_id) is not int or tile_id < 0:
        raise ValueError("invalid tile")
    schedule = []
    for d, n in enumerate(WIDTHS):
        schedule.extend((d, depth) for depth in (1, 2, 2, 3) for _ in range(n // 4))
    rng = np.random.default_rng([SEED, 0x7574, tile_id])
    order = rng.permutation(len(schedule))
    previous = Counter()
    plan = []
    for j in order:
        d, depth = schedule[j]
        plan.append((DOMAINS[d], tile_id * WIDTHS[d] + previous[d], depth))
        previous[d] += 1
    return tuple(plan)


def work(index):
    if type(index) is not int or index < 0:
        raise ValueError("invalid text index")
    return tile(index // TILE)[index % TILE]


def coverage(files, applications):
    """Verify every work item, shifted coverage, source composition and the final five percent."""
    at = Counter()
    depths = Counter()
    tail = Counter()
    digest = sha256()
    for i in range(applications):
        domain, offset, depth = work(i)
        if at[domain] != offset:
            raise ValueError("discontinuous natural stream")
        at[domain] += 1
        depths[depth] += 1
        if i >= applications * 95 // 100:
            tail[domain] += NATURAL
        digest.update(struct.pack("<IBB", offset, DOMAINS.index(domain), depth))
    if any(n * NATURAL + 1 > files[d]["train"]["positions"] for d, n in at.items()):
        raise ValueError("insufficient stream coverage")
    return dict(
        batches=applications,
        depths=dict(depths),
        order=digest.hexdigest(),
        targets={d: n * NATURAL for d, n in at.items()},
        tail=tail,
    )


def prepare(s):
    def tick():
        if s.tick():
            raise InterruptedError(s.pause)

    root = private_folder(directory())
    if (root / "manifest.json").exists():
        return verify_corpus(tick)
    s.tick(growth=11 * GIB)
    meta = checked_blocks(tick)
    s.show(state="fitting fresh BPE", blocks=len(meta["blocks"]))
    t, bpe = tokenizer_for(meta, root, tick)
    shards = private_folder(root / "shards")
    print(
        "BPE", bpe["sha256"], sum(bpe["training_bytes"].values()), round(s.elapsed, 2), flush=True
    )
    sources = {n: i for i, n in enumerate(catalog())}
    descriptions = []
    signals = {d: Counter() for d in LANGUAGES}
    counts = {d: Counter() for d in LANGUAGES}
    for i, b in enumerate(meta["blocks"]):
        tick()
        doc = to_shard(t, shards, i, b, sources, tick)
        domain = doc["domain"]
        descriptions.append(doc)
        signals[domain].update(doc["signals"])
        counts[domain].update(doc["counts"])
        if i % 4 == 0 or i == len(meta["blocks"]) - 1:
            n = sum(c["train_positions"] for c in counts.values())
            print(round(s.elapsed, 2), i, domain, n, flush=True)
            s.show(
                state="encoding",
                domain=domain,
                shards=i + 1,
                total=len(meta["blocks"]),
                positions=n,
            )
    result = {}
    all_hashes = []
    for domain in LANGUAGES:
        s.show(state="ordering", domain=domain)
        info, idx = merged(
            root, domain, [i for i, r in enumerate(descriptions) if r["domain"] == domain], tick
        )
        for name in SPLITS:
            if info[name]["positions"] != counts[domain][name + "_positions"]:
                raise ValueError("encoding count")
        result[domain] = info
        all_hashes.append(idx[["root", "exact", "split"]].copy())
    all_ids = np.concatenate(all_hashes)
    if len(np.unique(all_ids["exact"])) != len(all_ids):
        raise ValueError("duplicate document")
    order = np.argsort(all_ids["root"])
    sorted_ids = all_ids[order]
    if np.any(
        (sorted_ids[1:]["root"] == sorted_ids[:-1]["root"])
        & (sorted_ids[1:]["split"] != sorted_ids[:-1]["split"])
    ):
        raise ValueError("work crossed partitions")
    upper = min(
        (result[d]["train"]["positions"] - 1) // (n * NATURAL)
        for d, n in zip(DOMAINS, WIDTHS, strict=True)
    )
    applications = min(upper, TARGET // (TILE * NATURAL)) * TILE
    plan = coverage(result, applications)
    spec = dict(
        version=FORMAT,
        curation=fingerprint(meta),
        catalog=meta["catalog"],
        sources=sources,
        bpe=bpe,
        ratios=list(RATIO),
        corpora=result,
        order=plan,
        counts=counts,
        signals=signals,
        shards=fingerprint(descriptions),
    )
    put(root / "manifest.json", dict(spec, identity=fingerprint(spec)))
    receipt = verify_corpus(tick)
    s.show(
        state="verified",
        corpus=receipt["identity"],
        natural=applications * NATURAL,
        instruction=counts["instruction"]["train_positions"],
    )
    print(
        receipt["identity"],
        applications * NATURAL,
        counts["instruction"]["train_positions"],
        flush=True,
    )
    return receipt


def verify_corpus(tick, expected=None):
    root = directory()
    doc = read(root / "manifest.json")
    identity = doc.pop("identity")
    if (
        identity != fingerprint(doc)
        or (expected and expected != identity)
        or doc["version"] != FORMAT
        or doc["catalog"] != fingerprint(catalog())
        or doc["bpe"]["policy"] != POLICY
    ):
        raise ValueError("corpus identity changed")
    verify(root / "tokenizer.json", doc["bpe"]["sha256"], tick)
    load(root / "tokenizer.json")
    for domain, entries in doc["corpora"].items():
        for name, rec in entries.items():
            for path, h in rec["files"].items():
                verify(root / path, h, tick)
    plan = coverage(doc["corpora"], doc["order"]["batches"])
    if fingerprint(plan) != fingerprint(doc["order"]):
        raise ValueError("schedule or exposure changed")
    return dict(doc, identity=identity)


class Corpus:
    def __init__(self, receipt):
        self.receipt = receipt
        self.root = directory()
        self.tokenizer = load(self.root / "tokenizer.json")
        self.pages = {d: self.page(d) for d in DOMAINS}

    def page(self, domain, split="train"):
        return np.memmap(self.root / f"{domain}-{split}.bin", mode="r", dtype="<u2")

    def entries(self, domain, split="train"):
        return np.memmap(self.root / f"{domain}-{split}.idx", mode="r", dtype=INDEX)

    def batch(self, index, context):
        if context not in (1024, 2048, 4096) or not 0 <= index < self.receipt["order"]["batches"]:
            raise ValueError("unavailable training work")
        domain, offset, depth = work(index)
        start = offset * NATURAL
        body = np.array(self.pages[domain][start : start + NATURAL + 1], dtype=np.int32)
        shape = (NATURAL // context, context)
        return body[:-1].reshape(shape), body[1:].reshape(shape), depth


if __name__ == "__main__":
    with session("bpe-pack", reserve=26 * 3600, seconds=12 * 3600) as owner:
        prepare(owner)
