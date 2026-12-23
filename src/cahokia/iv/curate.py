"""Build a resumable private, attributed, cross-split deduplicated stream from fresh sources."""

from collections import Counter, defaultdict
import contextlib
import gzip
from hashlib import sha256
import json
import os
import warnings

from cahokia.iii.config import fingerprint
from cahokia.iii.sources import group_digest, split
from cahokia.data.mixture import signature

from .acquire import catalog
from .campaign import home, session, file_hash, put, read, sync, GIB
from .sources import DOMAINS, exclusions, stream, POLICY_ID

# Byte ceilings leave room for rejecting long or unsuitable documents after BPE.
VOLUME = dict(
    instruction=45_000_000,
    prose=1_728_000_000,
    narrative=1_200_000_000,
    technical=810_000_000,
    python=936_000_000,
    science=792_000_000,
)
BAND = 24 << 20
DENY = "5143debba477b97cccb9618ed5abc34c8f531021935f707ba8e5f63cd4223f79"


def partition(group):
    key = int(sha256(b"iv-work-1/" + bytes.fromhex(group)).hexdigest()[:8], 16) % 100
    return "blind" if key == 0 else "dev" if key < 3 else "train"


class Clusters:
    """Reject common-body mirrors across domains, including held out and instruction pairs."""

    def __init__(self):
        self.exact = set()
        self.indices = {}
        self.prompts = set()
        self.serial = 0

    def duplicate(self, exact, shingles):
        if exact in self.exact:
            return "exact_duplicate"
        hits = {}
        for key in shingles:
            posting = self.indices.get(key)
            if posting is None:
                continue
            for prior in posting if isinstance(posting, list) else (posting,):
                hits[prior] = hits.get(prior, 0) + 1
                if hits[prior] >= 8:
                    return "near_duplicate"
        return None

    def add(self, exact, shingles, prompt=None):
        self.serial += 1
        self.exact.add(exact)
        if prompt:
            self.prompts.add(prompt)
        for key in shingles:
            prior = self.indices.get(key)
            if prior is None:
                self.indices[key] = self.serial
            elif isinstance(prior, int):
                self.indices[key] = [prior, self.serial]
            else:
                prior.append(self.serial)


def tag(d, source, index, deny, seen, counts):
    group = group_digest(d.root)
    if group in deny["groups"] or split(20261214, group) != "train":
        counts["reserved_group"] += 1
        return None
    prompt = group_digest(d.text) if d.reply else None
    if prompt and prompt in seen.prompts:
        counts["duplicate_question"] += 1
        return None
    text = d.text + ("\n" + d.reply if d.reply else "")
    exact, anchors = signature(text)
    if exact in deny["documents"] or not deny["anchors"].isdisjoint(anchors):
        counts["reserved_content"] += 1
        return None
    duplicate = seen.duplicate(exact, anchors)
    if duplicate:
        counts[duplicate] += 1
        return None
    seen.add(exact, anchors, prompt)
    return dict(
        root=group,
        split=partition(group),
        source=source,
        row=index,
        attribution=d.attribution,
        exact=exact.hex(),
        anchors=b"".join(anchors).hex(),
        question=prompt,
        text=d.text,
        reply=d.reply,
    )


def records(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            yield json.loads(line)


def verify(path, h, tick):
    if path.is_symlink() or path.resolve() != path or file_hash(path, tick) != h:
        raise ValueError(f"corrupt IV material {path.name}")


def checked_blocks(tick):
    folder = home() / "curated"
    doc = read(folder / "manifest.json")
    if (
        not doc["complete"]
        or doc["catalog"] != fingerprint(catalog())
        or doc["deny"] != DENY
        or doc["policy"] != POLICY_ID
    ):
        raise ValueError("curation incomplete or changed")
    for row in doc["blocks"]:
        verify(folder / row["name"], row["sha256"], tick)
    return doc


def build(s):
    files = catalog()
    exclusion = exclusions()
    if fingerprint(exclusion) != DENY:
        raise ValueError("historical exclusion hashes differ")
    deny = {
        k: set(v) if k == "groups" else set(map(bytes.fromhex, v))
        for k, v in exclusion["hashes"].items()
    }
    folder = home() / "curated"
    if folder.resolve() != folder:
        raise ValueError("redirected curation")
    folder.mkdir(exist_ok=True)
    manifest = folder / "manifest.json"
    plan = dict(policy=POLICY_ID, deny=DENY, catalog=fingerprint(files), byte_limits=VOLUME)
    meta = dict(plan, blocks=[], complete=False, consumed={}, exhausted=[], bytes={}, metrics={})
    if manifest.exists():
        meta = read(manifest)
        # Extra public shards may fill an exhausted domain only before the BPE is sealed.
        base = {n: r for n, r in files.items() if not r.get("supplement")}
        if len(base) < len(files) and meta["catalog"] == fingerprint(base):
            if (home() / "corpus" / "bpe.json").exists() or not meta["complete"]:
                raise ValueError("cannot extend a bound or incomplete corpus")
            if any(meta[k] != v for k, v in plan.items() if k != "catalog"):
                raise ValueError("supplement would change curation")
            put(folder / "initial.json", meta)
            meta.update(catalog=plan["catalog"], complete=False)
        if any(meta[k] != v for k, v in plan.items()):
            raise ValueError("changed curation plan")
        if meta["complete"]:
            return checked_blocks(s.tick)
    s.tick(growth=8 * GIB)
    for index, (name, spec) in enumerate(files.items()):
        if index % 5 == 0:
            s.show(state="checking snapshots", checked=index, total=len(files))
        verify(home() / "input" / spec["local"], spec["sha256"], s.tick)
    seen = Clusters()
    for row in meta["blocks"]:
        path = folder / row["name"]
        verify(path, row["sha256"], s.tick)
        for i, r in enumerate(records(path)):
            if i % 128 == 0:
                s.tick()
            packed = bytes.fromhex(r["anchors"])
            seen.add(
                bytes.fromhex(r["exact"]),
                [packed[j : j + 8] for j in range(0, len(packed), 8)],
                r["question"],
            )
    admitted = Counter(meta["bytes"])
    consumed = Counter(meta["consumed"])
    metrics = defaultdict(Counter, {n: Counter(v) for n, v in meta["metrics"].items()})

    def tick():
        if s.tick():
            raise InterruptedError(s.pause)

    def source(n):
        # Replay just the input adapters to the committed block boundary on interruption.
        work = Counter()
        scan = stream(n, files[n], work, tick)
        try:
            for _ in range(consumed[n]):
                next(scan)
            while True:
                row = next(scan, None)
                metrics[n].update({k: v - metrics[n][k] for k, v in work.items()})
                if row is None:
                    return
                consumed[n] += 1
                yield row
        finally:
            scan.close()

    # Prioritize supervised questions during deduplication, before the BPE sample.
    jobs = [(domain, False) for domain in ("instruction", *DOMAINS)]
    jobs.extend(
        (d, True) for d in sorted({r["domain"] for r in files.values() if r.get("supplement")})
    )
    for domain, supplement in jobs:
        eligible = [
            n
            for n, r in files.items()
            if r["domain"] == domain
            and bool(r.get("supplement")) == supplement
            and (domain != "instruction" or n.startswith("qa") or n == "oasst")
        ]

        def volume():
            return sum(admitted[n] for n, r in files.items() if r["domain"] == domain)

        if volume() >= VOLUME[domain]:
            continue
        with contextlib.ExitStack() as stack:
            readers = {
                n: stack.enter_context(contextlib.closing(source(n)))
                for n in eligible
                if n not in meta["exhausted"]
            }
            while readers and volume() < VOLUME[domain]:
                counter = Counter()
                file = f"part-{len(meta['blocks']):04d}.json.gz"
                path = folder / file
                tmp = folder / f".part-{s.id}-{len(meta['blocks'])}"
                count = 0
                with tmp.open("xb") as f:
                    with gzip.GzipFile(
                        filename="", mode="wb", fileobj=f, compresslevel=1, mtime=0
                    ) as out:
                        while readers and volume() < VOLUME[domain] and counter["bytes"] < BAND:
                            n = min(readers, key=lambda x: admitted[x])
                            row = next(readers[n], None)
                            if row is None:
                                del readers[n]
                                meta["exhausted"].append(n)
                                continue
                            i, d = row
                            record = tag(d, n, i, deny, seen, metrics[n])
                            if not record:
                                continue
                            size = len(d.text.encode()) + len(d.reply.encode())
                            where = record["split"]
                            metrics[n][where] += 1
                            counter[where] += size
                            counter["bytes"] += size
                            if where == "train":
                                admitted[n] += size
                            count += 1
                            out.write(
                                json.dumps(
                                    record, ensure_ascii=False, separators=(",", ":")
                                ).encode()
                                + b"\n"
                            )
                            if count % 128 == 0:
                                tick()
                    f.flush()
                    os.fsync(f.fileno())
                # An unlisted orphan can only be an uncommitted write of this exact block.
                digest = file_hash(tmp, tick)
                if path.exists() and file_hash(path, tick) != digest:
                    raise ValueError("differing orphan in curation")
                os.replace(tmp, path)
                sync(folder)
                meta.update(consumed=consumed, bytes=admitted, metrics=metrics)
                meta["blocks"].append(
                    dict(name=file, domain=domain, documents=count, sha256=digest, counts=counter)
                )
                put(manifest, meta)
                s.show(
                    state="curating",
                    domain=domain,
                    blocks=len(meta["blocks"]),
                    documents=seen.serial,
                    train_bytes=sum(admitted.values()),
                    current_bytes=volume(),
                    target_bytes=VOLUME[domain],
                )
                print(
                    round(s.elapsed, 2),
                    domain,
                    volume(),
                    seen.serial,
                    len(meta["blocks"]),
                    flush=True,
                )
    for spec in files.values():
        verify(home() / "input" / spec["local"], spec["sha256"], tick)
    meta["complete"] = True
    put(manifest, meta)
    s.show(
        state="curated",
        documents=seen.serial,
        train_bytes=sum(admitted.values()),
        manifest=file_hash(manifest),
    )
    return meta


if __name__ == "__main__":
    with (
        session("curation", reserve=26 * 3600, seconds=12 * 3600) as owner,
        warnings.catch_warnings(),
    ):
        # Avoid logging untrusted Python source snippets emitted as syntax warnings by ast.parse.
        warnings.simplefilter("ignore", SyntaxWarning)
        build(owner)
