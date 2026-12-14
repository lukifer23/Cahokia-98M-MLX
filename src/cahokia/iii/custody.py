"""One-use III evaluation. Only the charged final worker can release the committed inputs."""

from collections import Counter
from contextlib import closing
import hashlib
import json
import sqlite3

from cahokia.data.mixture import UniqueDocuments, signature

from .artifacts import SHA, check, read_json, root, write_json
from .batch import group, operands
from .config import DOC
from .protocol import ROOTS, FAMILIES, Review, arrange
from .sources import group_digest, rejected
from .tokenizer import exact

VERSION = "iii-final-v1"
MAX_BYTES = 16 * 1024**2
GROUPS = 24
USE = "final-use.json"


def commitment(spec, reference):
    digest = spec.get("final_commitment")
    if not digest or not SHA.fullmatch(digest) or not SHA.fullmatch(reference or ""):
        raise PermissionError("need prior protected input commitment and completed science review")
    return dict(
        version=VERSION,
        commitment=digest,
        reference=reference,
        groups={k: GROUPS for k in spec["mix"]},
        roots=len(FAMILIES) * ROOTS,
        # Copy, echo, binding, action, edit, conditional, invariance (three of four
        # roots use a tool), registers, reduction, records, time and integrated.
        presentations=ROOTS * (1 + 4 + 4 + 8 + 12 + 4 + 10 + 12 + 12 + 8 + 4 + 10),
        protocol=Review(split="protected").identity,
    )


def spend(path, plan, ticket):
    check(ticket)
    if plan["request"]["action"] != "final" or ticket["decision"] != check(plan)["identity"]:
        raise ValueError("invalid one-use decision")
    write_json(path / USE, ticket)


def verify_use(path, plan):
    ticket = check(read_json(path / USE))
    digest = ticket["decision"]
    if (
        not SHA.fullmatch(digest)
        or digest != plan["identity"]
        or plan["request"]["action"] != "final"
        or ticket != read_json(path / "authorizations" / (digest + ".json"))
    ):
        raise ValueError("missing or inconsistent protected authorization")


def verify_final(record, scope):
    settings = Review(split="protected")
    summary = record["summary"]
    if (
        record["binding"]["commitment"] != scope["commitment"]
        or record["protocol"] != settings.identity
        or record["protocol"] != scope["protocol"]
        or record["gate_protocol"]
        or len(record["roots"]) != scope["roots"]
        or summary["presentations"] != scope["presentations"]
        or {k: v["groups"] for k, v in summary["language"].items() if k != "pooled"}
        != scope["groups"]
    ):
        raise ValueError("protected evidence disagrees with its commitment")


def documents(tokenizer, spec, rows, guard):
    """Require exclusion of every protected group, exact document and similarity anchor."""
    expected = {k: GROUPS for k in spec["mix"]}
    if not isinstance(rows, list) or len(rows) != sum(expected.values()):
        raise ValueError("protected document denominator")
    excluded = {k: set(v) for k, v in spec["exclude"].items()}
    counts = Counter()
    groups = set()
    with closing(sqlite3.connect(":memory:")) as memory:
        unique = UniqueDocuments(memory)
        for row in rows:
            guard()
            domain = row["domain"]
            if (
                set(row)
                != {"domain", "id", "group", "text", "license", "generated", "uri", "revision"}
                or domain not in expected
                or row["generated"] is not False
                or any(
                    not isinstance(row[k], str) or not row[k].strip()
                    for k in ("license", "uri", "revision")
                )
                or row["license"].lower() in ("none", "unknown", "unlicensed")
                or rejected(row, domain)
            ):
                raise ValueError("ineligible protected document")
            key = group_digest(row["group"])
            sig = signature(row["text"])
            doc = sig[0].hex()
            if (
                key in groups
                or key not in excluded["groups"]
                or doc not in excluded["documents"]
                or any(x.hex() not in excluded["anchors"] for x in sig[1])
                or not unique.consider(sig)
            ):
                raise ValueError("duplicate or unprotected final document")
            groups.add(key)
            counts[domain] += 1
            yield (
                domain,
                key,
                doc,
                len(row["text"].encode()),
                [DOC, *exact(tokenizer, row["text"])],
            )
    if counts != expected:
        raise ValueError("protected domain counts")


def values(events):
    return {abs(int(e.answer)) for e in events}


def pair(events):
    return tuple(sorted(operands(events[1])))


class Exclusions:
    def __init__(self):
        self.numbers = set()
        self.pairs = set()

    def collides(self, events):
        family = events[0].family
        if family in ("copy", "echo"):
            return bool(values(events) & self.numbers)
        return family == "action" and pair(events) in self.pairs

    def include(self, events):
        family = events[0].family
        if family in ("copy", "echo"):
            self.numbers.update(values(events))
        elif family == "action":
            self.pairs.add(pair(events))


class Release(Exclusions):
    def __init__(self, job):
        import os
        from .accounting import entries, locked
        from cahokia.campaign import artifact_home

        super().__init__()
        verify_use(job.home, job.plan)
        leg = read_json(job.home / "leg-0" / (job.key + ".json"))
        ledger = entries()
        if (
            leg["pid"] != os.getpid()
            or not locked(job.home / "run.lock")
            or not locked(artifact_home() / "compute.lock")
            or not ledger
            or ledger[-1]["id"] != job.row
            or ledger[-1]["phase"] != "iii-final"
            or ledger[-1]["finish_utc"] is not None
        ):
            raise PermissionError("protected inputs require an active charged final worker")
        scope = job.plan["scope"]
        corpus = job.data
        if scope != commitment(corpus.spec, job.request["reference"]):
            raise ValueError("stale input commitment")
        job.guard()
        path = root("protected", job.run["data_name"]) / "release.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
            raise ValueError("invalid protected input file")
        with path.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != scope["commitment"]:
            raise ValueError("protected inputs changed")
        record = json.loads(raw)
        if (
            set(record) != {"version", "key", "documents"}
            or record["version"] != VERSION
            or not SHA.fullmatch(record["key"])
        ):
            raise ValueError("invalid protected input version or key")
        self.key = record["key"]
        self.tokenizer = corpus.tokenizer
        self.rows = tuple(documents(self.tokenizer, corpus.spec, record["documents"], job.guard))

    def documents(self):
        return iter(self.rows)

    def plans(self, config, engine, review, guard):
        if review != Review(split="protected") or self.numbers or self.pairs:
            raise ValueError("invalid or repeated protected selection")
        for family in ("copy", "echo", "action"):
            for i in range(ROOTS):
                guard()
                batch, _ = group(config, self.tokenizer, engine, "transfer", family, i)
                self.include(tuple(ex.event for ex in batch))
        output = []
        for family in FAMILIES:
            for i in range(ROOTS):
                guard()
                batch, _ = group(
                    config, self.tokenizer, engine, review.split, family, i, release=self
                )
                events = tuple(ex.event for ex in batch)
                self.include(events)
                output.append(arrange(config, review, family, i, events, release=self))
        return tuple(output)
