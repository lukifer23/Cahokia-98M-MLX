"""Deterministic, streaming packing with distinct training and document-review streams."""

from array import array
from collections import Counter, deque
from contextlib import ExitStack, closing
from pathlib import Path
import sqlite3
import struct
import sys

from cahokia.data.mixture import UniqueDocuments

from .artifacts import publication, seal, verify, write_json, read_json
from .config import DOC, fingerprint
from .sources import Sources, catalog
from .tokenizer import POLICY, PRODUCTION, REFERENCE, compression, exact, fit_comparison, load

FORMAT = "iii-packed-u16-v1"
# Start, ID count, original UTF-8 bytes, source, physical row, attribution, group, document.
INDEX = struct.Struct("<QIIIQ32s32s32s")
REQUIRED = {"train.bin", "dev.bin", "train.idx", "dev.idx", PRODUCTION, REFERENCE, "catalog.json"}


def choose(mix, written, total):
    """Track a target-weighted ramp. Switch only at whole-document boundaries."""
    old = {"educational": 70, "encyclopedic": 20, "python": 10}
    next_position = sum(written.values()) + 1
    width = total / 6
    r = min(width, next_position)

    def debt(domain):
        share = mix[domain]
        start = 0.8 * old.get(domain, 0) + 0.2 * share if old.keys() <= mix.keys() else share
        requested = share * next_position + (start - share) * (r - r * r / (2 * width))
        return requested / 100 - written[domain]

    return max(sorted(mix), key=debt)


def as_bytes(ids):
    a = array("H", ids)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def read_ids(handle, start, size):
    if type(start) is not int or type(size) is not int or min(start, size) < 0:
        raise ValueError("invalid text cursor")
    handle.seek(2 * start)
    ids = array("H")
    ids.frombytes(handle.read(2 * size))
    if len(ids) != size:
        raise EOFError("insufficient distinct natural targets")
    if sys.byteorder != "little":
        ids.byteswap()
    return ids.tolist()


def build(folder, destination, *, expected, tick=None):
    """Build exactly one pinned tranche including the tokenizer and control comparison."""
    spec = catalog(folder)
    if fingerprint(spec) != expected:
        raise ValueError("catalog changed")
    if destination.exists():
        raise FileExistsError(destination.name)
    with publication(destination) as stage:
        peak = spec["peak_bytes"]
        staged = 0

        def check():
            nonlocal staged
            staged = max(staged, sum(p.stat().st_size for p in stage.iterdir()))
            if staged > peak:
                raise RuntimeError("data staging limit exceeded")
            if tick is not None:
                tick()

        index = stage / "dedup.sqlite"
        with closing(sqlite3.connect(index)) as db:
            # The index only lives until this atomic publication.
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA cache_size=-32768")
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            db.execute(f"PRAGMA max_page_count={max(1,peak//page_size)}")
            sources = Sources(folder, spec, UniqueDocuments(db), check)
            metadata = pack(stage, spec, sources, check)
            sources.verify_files()
            check()
        index.unlink()
        write_json(stage / "catalog.json", spec)
        metadata["observed_staging_bytes"] = staged
        receipt = seal(stage, FORMAT, metadata)
        check()
    return receipt


def pack(stage, spec, sources, check):
    domains = sorted(spec["mix"])
    target = spec["train_targets"] + 1
    ndev = spec["development_groups"]
    held = {d: {} for d in domains}
    groups = set()

    def stream(domain):
        for doc in sources.documents(domain):
            if doc.split == "dev":
                if doc.group not in groups and len(held[domain]) < ndev:
                    held[domain][doc.group] = doc
                    groups.add(doc.group)
            else:
                yield doc

    queues = {d: deque() for d in domains}
    streams = {d: stream(d) for d in domains}

    def take(d):
        try:
            return next(streams[d])
        except StopIteration:
            raise ValueError(f"insufficient distinct eligible {d} documents") from None

    try:
        sample = []
        for d in domains:
            size = 0
            while size < spec["sample_bytes"]:
                doc = take(d)
                sample.append((doc.source, doc.text))
                queues[d].append(doc)
                size += len(doc.text.encode())
        check()
        tokenizer, reference, tokenizer_report = fit_comparison(sample, stage, tick=check)
        sample.clear()
        check()
        counts = Counter()
        train_totals = Counter()
        development = {}
        positions = Counter()
        comparison = {}
        with ExitStack() as handles:
            data = {
                s: handles.enter_context((stage / f"{s}.bin").open("xb")) for s in ("train", "dev")
            }
            entries = {s: handles.enter_context((stage / f"{s}.idx").open("xb")) for s in data}

            written = 0

            def write(doc):
                nonlocal written
                if written % 64 == 0:
                    check()
                written += 1
                ids = [DOC, *exact(tokenizer, doc.text)]
                s = doc.split
                raw = len(doc.text.encode())
                start = positions[s]
                if s == "train":
                    ids = ids[: target - start]
                    counts[doc.domain] += len(ids)
                    supervised = len(ids) - int(start == 0)
                    train_totals[doc.domain] += supervised
                    metrics = sources.metrics[doc.source]
                    metrics["shifted_targets"] += supervised
                    metrics["written_documents"] += 1
                    metrics["source_bytes"] += raw
                else:
                    row = comparison.setdefault(
                        doc.source, dict(documents=0, bytes=0, digit=0, bpe=0)
                    )
                    row["documents"] += 1
                    row["digit"] += len(ids) - 1
                    row["bytes"] += raw
                    row["bpe"] += len(exact(reference, doc.text))
                if (
                    2 * (sum(positions.values()) + len(ids)) + written * INDEX.size
                    > spec["peak_bytes"]
                ):
                    raise RuntimeError("packed documents exceed data staging limit")
                data[s].write(as_bytes(ids))
                entries[s].write(
                    INDEX.pack(
                        start,
                        len(ids),
                        raw,
                        doc.shard,
                        doc.row,
                        *(bytes.fromhex(x) for x in (doc.attribution, doc.group, doc.exact)),
                    )
                )
                positions[s] += len(ids)

            while positions["train"] < target:
                d = choose(spec["mix"], counts, target)
                write(queues[d].popleft() if queues[d] else take(d))
            if any(queues.values()):
                raise ValueError("training budget would leave tokenizer-only source documents")
            for d in domains:
                # Continue until the requested number of independent held-out groups exists.
                while len(held[d]) < ndev:
                    if next(streams[d], None) is None and len(held[d]) < ndev:
                        raise ValueError(f"insufficient {d} validation groups")
                for doc in held[d].values():
                    write(doc)
                development[d] = len(held[d])
        if sum(train_totals.values()) != target - 1 or set(train_totals) != set(domains):
            raise ArithmeticError("packing denominator mismatch")
        measured = compression(comparison)
        inflation = (
            sum(row["digit"] for row in comparison.values())
            / sum(row["bpe"] for row in comparison.values())
            - 1
        )
        return dict(
            catalog=fingerprint(spec),
            tokenizer=tokenizer_report,
            development_compression=measured,
            pooled_inflation=inflation,
            inflation_gate=inflation <= 0.1 + 1e-12,
            target_counts=dict(train_totals),
            dev_groups=development,
            sources={k: dict(v) for k, v in sources.metrics.items()},
            streams=dict(positions),
        )
    finally:
        for it in streams.values():
            it.close()


def index_entries(path):
    with path.open("rb") as f:
        while b := f.read(INDEX.size):
            if len(b) != INDEX.size:
                raise ValueError("truncated document index")
            yield INDEX.unpack(b)


class Corpus:
    def __init__(self, path, expected=None):
        self.path = Path(path)
        self.receipt = verify(self.path, FORMAT, expected)
        self.meta = self.receipt["meta"]
        self.spec = read_json(self.path / "catalog.json")
        if (
            set(self.receipt["files"]) != REQUIRED
            or fingerprint(self.spec) != self.meta["catalog"]
            or self.meta["tokenizer"]["policy"] != POLICY
        ):
            raise ValueError("unexpected corpus inventory")
        self.tokenizer = load(self.path / PRODUCTION)
        self.targets = self.spec["train_targets"]
        for s in ("train", "dev"):
            if (self.path / f"{s}.bin").stat().st_size != 2 * self.meta["streams"][s]:
                raise ValueError("packed length mismatch")
        if (
            self.meta["streams"]["train"] != self.targets + 1
            or sum(self.meta["target_counts"].values()) != self.targets
        ):
            raise ValueError("natural denominator mismatch")

    def batch(self, cursor, targets, context):
        if (
            type(context) is not int
            or context < 1
            or type(targets) is not int
            or targets <= 0
            or targets % context
        ):
            raise ValueError("bad text batch geometry")
        with (self.path / "train.bin").open("rb") as f:
            ids = read_ids(f, cursor, targets + 1)
        return (
            [ids[j : j + context] for j in range(0, targets, context)],
            [ids[j + 1 : j + context + 1] for j in range(0, targets, context)],
        )

    def documents(self):
        with (self.path / "dev.bin").open("rb") as data:
            start = 0
            seen = set()
            for offset, n, size, shard, _, _, group, digest in index_entries(self.path / "dev.idx"):
                if offset != start or group in seen or n < 2:
                    raise ValueError("broken validation index")
                seen.add(group)
                ids = read_ids(data, offset, n)
                if ids[0] != DOC or len(self.tokenizer.decode(ids[1:]).encode()) != size:
                    raise ValueError("validation text encoding mismatch")
                yield self.spec["shards"][shard]["domain"], group.hex(), digest.hex(), size, ids
                start += n
            if start != self.meta["streams"]["dev"] or len(seen) != sum(
                self.meta["dev_groups"].values()
            ):
                raise ValueError("missing validation evidence")

    def exposure(self, cursor):
        if type(cursor) is not int or not 0 <= cursor <= self.targets:
            raise ValueError("text cursor beyond approved corpus")
        start = 0
        out = Counter()
        for offset, n, _, shard, *rest in index_entries(self.path / "train.idx"):
            if offset != start or n < 1:
                raise ValueError("training index discontinuity")
            end = offset + n
            domain = self.spec["shards"][shard]["domain"]
            out[domain] += max(0, min(end, cursor + 1) - max(1, offset))
            start = end
            if end > cursor:
                break
        if sum(out.values()) != cursor:
            raise ValueError("text cursor coverage mismatch")
        return dict(out)


def proposal(name, seconds):
    from .artifacts import root, sign, space
    from .accounting import admit_time
    from .provenance import clean_revision, packages, sources

    from .sources import checked_path

    directory = root("input", name)
    spec = catalog(directory)
    if any("policy" in s for s in spec["shards"]):
        from .intake import authenticate

        authenticate(name, spec)
    if root("data", name).exists():
        raise FileExistsError("data name already published")
    space(spec["peak_bytes"])
    return sign(
        dict(
            action="iii-build",
            name=name,
            seconds=seconds,
            catalog=fingerprint(spec),
            peak_bytes=spec["peak_bytes"],
            input_bytes=sum(checked_path(directory, s).stat().st_size for s in spec["shards"]),
            domains=len(spec["mix"]),
            sample_bytes_per_domain=spec["sample_bytes"],
            validation_groups_per_domain=spec["development_groups"],
            final_committed="final_commitment" in spec,
            budget=admit_time("data", seconds),
            revision=clean_revision(),
            implementation=fingerprint([sources(), packages()]),
            targets=spec["train_targets"],
            mix=spec["mix"],
        )
    )


def prepare(name, seconds, approval):
    from time import monotonic
    from cahokia.campaign import compute_session
    from .limits import Limits
    from .artifacts import root, space, sign
    from .provenance import clean_revision
    from .admission import run_path
    from .accounting import exclusive

    decision = proposal(name, seconds)
    if decision["identity"] != approval:
        raise PermissionError("operator approval must bind the current data proposal")
    started = monotonic()
    row = {}
    with exclusive(run_path() / "run.lock"), compute_session("iii-data", receipt=row) as left:
        if left < seconds or row["ledger_row_id"] != decision["budget"]["tail"] + 1:
            raise RuntimeError("campaign advanced before admission")
        limits = Limits(started + seconds)
        limits.check()
        space(decision["peak_bytes"])
        receipt = build(
            root("input", name), root("data", name), expected=decision["catalog"], tick=limits.check
        )
        limits.check()
        if clean_revision() != decision["revision"]:
            raise RuntimeError("data release changed during preparation")
        result = dict(identity=receipt["identity"], **receipt["meta"])
        write_json(
            root("decisions", name) / "data.json",
            sign(dict(decision=decision, ledger=row, artifact=receipt["identity"])),
        )
        return result


def preparation(name, corpus):
    """A packed directory alone cannot qualify a run. Require the approved, charged build."""
    from .artifacts import root, check
    from .accounting import require_completed

    record = check(read_json(root("decisions", name) / "data.json"))
    decision = check(record["decision"])
    row = record["ledger"]
    ledger = require_completed(row["ledger_row_id"], "iii-data")
    if (
        record["artifact"] != corpus.receipt["identity"]
        or decision["name"] != name
        or decision["action"] != "iii-build"
        or decision["targets"] != corpus.targets
        or decision["mix"] != corpus.spec["mix"]
        or decision["catalog"] != corpus.meta["catalog"]
        or ledger["id"] != decision["budget"]["tail"] + 1
        or row["ledger_phase"] != ledger["phase"]
        or row["ledger_start_utc"] != ledger["start_utc"]
        or ledger["seconds"] > decision["seconds"]
    ):
        raise ValueError("packed corpus has no matching completed preparation")
    return record["identity"]
