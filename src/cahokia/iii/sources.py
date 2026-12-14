"""Pinned local source catalog, eligibility and group-independent deduplication."""

import ast
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
import re

from cahokia.data.mixture import CODE_LICENSES, signature

from .artifacts import SHA, SLUG, distinct_keys, read_json, sha
from .config import fingerprint
from .eligibility import BOUND, POLICY, source_row

CATALOG = "iii-sources-v1"
DOMAINS = ("educational", "encyclopedic", "python", "math", "science", "records", "dialogue")
FIELDS = {
    "name",
    "domain",
    "path",
    "uri",
    "revision",
    "license",
    "allow_training",
    "sha256",
    "fields",
}
SECRET = re.compile(
    r"(?i)-----BEGIN[ ][A-Z ]*PRIVATE KEY|\b(?:gh[pousr]_[\w]{25,}|hf_[\w]{25,}|AKIA[A-Z0-9]{16})\b"
    r"|\b(?:password|api[_-]?key|secret[_-]?key)\s*[:=]\s*['\"][^'\"]{8,}['\"]"
)


def checked_path(folder, shard):
    folder = folder.resolve()
    if Path(shard["path"]).is_absolute():
        raise ValueError("use only catalog-relative paths")
    path = folder / shard["path"]
    if (
        path.resolve() != path
        or folder not in path.parents
        or not path.is_file()
        or (
            path.suffix not in {".jsonl", ".parquet"}
            and not (path.suffix == ".gz" and shard.get("policy") == POLICY)
        )
    ):
        raise ValueError("shard must be a reviewed local regular file under the input catalog")
    return path


def catalog(folder):
    path = folder / "catalog.json"
    spec = read_json(path)
    keys = {
        "version",
        "seed",
        "train_targets",
        "sample_bytes",
        "development_groups",
        "peak_bytes",
        "mix",
        "shards",
        "exclude",
    }
    if set(spec) - {"final_commitment"} != keys or spec["version"] != CATALOG:
        raise ValueError("unrecognized source catalog")
    for k in ("seed", "train_targets", "sample_bytes", "development_groups", "peak_bytes"):
        if type(spec[k]) is not int or not 0 < spec[k] < 2**63:
            raise ValueError("expected positive source limits")
    mix = spec["mix"]
    if (
        not set(mix) <= set(DOMAINS)
        or "python" not in mix
        or "educational" not in mix
        or sum(mix.values()) != 100
        or any(type(v) is not int or v < 1 for v in mix.values())
        or spec["peak_bytes"] < 2 * (spec["train_targets"] + 1)
        or spec["sample_bytes"] * len(mix) > 256 * 1024**2
    ):
        raise ValueError("invalid source mixture, staging limit or sample bound")
    x = spec["exclude"]
    if (
        set(x) != {"groups", "documents", "anchors"}
        or any(not isinstance(v, list) for v in x.values())
        or any(not SHA.fullmatch(s) for k in ("groups", "documents") for s in x[k])
        or any(not re.fullmatch("[a-f0-9]{16}", s) for s in x["anchors"])
    ):
        raise ValueError("invalid protected fingerprints")
    if "final_commitment" in spec and (
        not isinstance(spec["final_commitment"], str)
        or not SHA.fullmatch(spec["final_commitment"])
        or min(len(set(x[k])) for k in x) < 24 * len(mix)
    ):
        raise ValueError("a protected release requires precommitted content and exclusions")
    names = set()
    for shard in spec["shards"]:
        if (
            set(shard) - {"policy"} != FIELDS
            or ("policy" in shard and shard["policy"] != POLICY)
            or shard["domain"] not in mix
            or shard["allow_training"] is not True
            or not SLUG.fullmatch(shard["name"])
            or shard["name"] in names
            or not SHA.fullmatch(shard["sha256"])
            or not all(
                isinstance(shard[k], str) and shard[k].strip()
                for k in ("uri", "revision", "license", "path")
            )
            or shard["revision"].strip().casefold() in ("main", "head", "latest")
            or shard["license"].strip().casefold() in ("none", "unknown", "unlicensed")
        ):
            raise ValueError("missing pinned source identity, rights or digest")
        uri = urlsplit(shard["uri"])
        if (
            not uri.scheme
            or uri.username is not None
            or uri.password is not None
            or uri.query
            or SECRET.search(shard["uri"])
        ):
            raise ValueError("expected a credential-free persistent attribution URI")
        required = {"id", "group", "text"}
        if shard["domain"] == "python":
            required.update(("license", "generated"))
        if set(shard["fields"]) != required or not all(
            isinstance(v, str) and v for v in shard["fields"].values()
        ):
            raise ValueError("missing source attribution fields")
        checked_path(folder, shard)
        names.add(shard["name"])
    if {s["domain"] for s in spec["shards"]} != set(mix):
        raise ValueError("every mixture domain needs an approved shard")
    return spec


def raw_records(path, fields, tick=None):
    if path.suffix == ".parquet":
        import pyarrow.parquet as parquet

        with parquet.ParquetFile(path) as source:
            columns = sorted(set(fields.values()))
            if any(source.schema_arrow.names.count(column) != 1 for column in columns):
                raise ValueError("missing or ambiguous Parquet column")
            for batch in source.iter_batches(batch_size=64, columns=columns):
                yield from batch.to_pylist()
        return
    # One rejected row still occupies one physical cursor, even if it is
    # much larger than the allowed record. Never allocate the whole line.
    limit = 8 * BOUND
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as source:
        while line := source.readline(limit + 1):
            if len(line) > limit:
                while line and not line.endswith(b"\n"):
                    if tick is not None:
                        tick()
                    line = source.readline(limit)
                yield None
                continue
            record = json.loads(line, object_pairs_hook=distinct_keys)
            if not isinstance(record, dict):
                raise ValueError("each JSONL record must be an object")
            yield record


def group_digest(group):
    return hashlib.sha256(" ".join(str(group).casefold().split()).encode()).hexdigest()


def split(seed, group):
    bucket = int(fingerprint([CATALOG, seed, group])[:16], 16) % 100
    return "sealed" if bucket == 0 else "dev" if bucket == 1 else "train"


def rejected(row, domain):
    if any(type(row[k]) not in (int, str) or not str(row[k]).strip() for k in ("group", "id")):
        return "no_attribution"
    text = row["text"]
    if not isinstance(text, str) or not 128 <= len(text.encode()) <= BOUND:
        return "size"
    if "\0" in text or "\ufffd" in text or SECRET.search(text):
        return "unsafe"
    words = text.split()
    if len(set(words)) < 8 or len(set(words)) / len(words) < 0.025 or max(map(len, words)) > 4096:
        return "low_diversity"
    if domain == "python":
        if row["generated"] is not False or str(row["license"]).lower() not in CODE_LICENSES:
            return "code_license_or_generated"
        try:
            ast.parse(text)
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return "syntax"
    elif sum(text.casefold().count(x) for x in ("<div", "<a href", "</li>")) > 8:
        return "markup"
    return None


@dataclass(frozen=True)
class Document:
    text: str
    domain: str
    source: str
    shard: int
    row: int
    attribution: str
    group: str
    exact: str
    split: str


class Sources:
    def __init__(self, folder, spec, seen, check):
        self.folder, self.spec, self.seen, self.check = folder, spec, seen, check
        self.metrics = {s["name"]: Counter() for s in spec["shards"]}
        self.exclusions = {k: set(v) for k, v in spec["exclude"].items()}
        self.opened = set()

    def verify_files(self):
        for index in sorted(self.opened):
            shard = self.spec["shards"][index]
            if sha(checked_path(self.folder, shard), tick=self.check) != shard["sha256"]:
                raise ValueError("shard changed during preparation")

    def documents(self, domain):
        parts = [(i, s) for i, s in enumerate(self.spec["shards"]) if s["domain"] == domain]
        if not any("policy" in s for i, s in parts):
            for i, s in parts:
                yield from self.shard_documents(i, s)
            return
        # Keep sources within one domain interleaved, including BPE fit and held-out draws.
        # Balance accepted bytes, then drain whichever shards still have eligible material.
        streams = {i: self.shard_documents(i, s) for i, s in parts}
        cumulative = Counter()
        try:
            while streams:
                i = min(streams, key=cumulative.__getitem__)
                doc = next(streams[i], None)
                if doc is None:
                    del streams[i]
                else:
                    cumulative[i] += len(doc.text.encode())
                    yield doc
        finally:
            for stream in streams.values():
                stream.close()

    def shard_documents(self, index, shard):
        domain = shard["domain"]
        path = checked_path(self.folder, shard)
        if sha(path, tick=self.check) != shard["sha256"]:
            raise ValueError("source file checksum mismatch")
        self.opened.add(index)
        metric = self.metrics[shard["name"]]
        for cursor, r in enumerate(raw_records(path, shard["fields"], self.check), 1):
            metric["rows"] = cursor
            if cursor % 64 == 1:
                self.check()
            if r is None:
                metric["oversize_record"] += 1
                continue
            row, failure = source_row(shard, r)
            failure = failure or rejected(row, domain)
            if failure:
                metric[failure] += 1
                continue
            group = group_digest(row["group"])
            key = split(self.spec["seed"], group)
            sig = signature(row["text"])
            exact = sig[0].hex()
            if (
                group in self.exclusions["groups"]
                or exact in self.exclusions["documents"]
                or any(a.hex() in self.exclusions["anchors"] for a in sig[1])
            ):
                metric["protected"] += 1
                continue
            # The first representative owns its cluster, including withheld groups.
            if not self.seen.consider(sig):
                metric["duplicate"] += 1
                metric[
                    "exact_duplicate" if self.seen.contains((sig[0], ())) else "near_duplicate"
                ] += 1
                continue
            metric[key] += 1
            if key != "sealed":
                yield Document(
                    row["text"],
                    domain,
                    shard["name"],
                    index,
                    cursor,
                    fingerprint([row["id"], row.get("license", shard["license"])]),
                    group,
                    exact,
                    key,
                )
