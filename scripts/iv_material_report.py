"""Reconcile public IV material aggregates. Rebuilding requires the private campaign home."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

from cahokia.iii.config import fingerprint
from cahokia.iv.acquire import catalog
from cahokia.iv.corpus import DOMAINS, NATURAL, RATIO, SPLITS, TILE, Corpus, verify_corpus, work
from cahokia.iv.spec import VOCAB

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"
CORPUS = FIGURES / "iv-corpus.json"
EVENTS = FIGURES / "iv-events.json"


def natural_report(corpus, tick):
    from cahokia.iv.campaign import read, home
    from cahokia.iv.instruction import verify

    doc = corpus.receipt
    bpe = doc["bpe"]
    raw = read(home() / "curated" / "manifest.json")
    if fingerprint(raw) != doc["curation"]:
        raise ValueError("curation identity")
    totals = Counter()
    for counts in raw["metrics"].values():
        totals.update(counts)
    collections = {}
    for domain, parts in doc["corpora"].items():
        collections[domain] = {
            name: {k: row[k] for k in ("positions", "documents", "bytes", "groups", "targets")}
            for name, row in parts.items()
        }
    sft = verify(corpus, tick)
    data = dict(
        format=doc["version"],
        identity=doc["identity"],
        catalog=doc["catalog"],
        downloaded_bytes=sum(r["size"] for r in catalog().values()),
        files=len(catalog()),
        curation=doc["curation"],
        blocks=len(raw["blocks"]),
        curated=sum(x["documents"] for x in raw["blocks"]),
        dispositions=dict(totals),
        instruction_excluded=doc["counts"]["instruction"].get("over_context", 0),
        bpe={
            k: bpe[k]
            for k in (
                "vocab",
                "policy",
                "sha256",
                "digits",
                "minus",
                "training_bytes",
                "training_sample",
                "tokenizers",
            )
        },
        collections=collections,
        signals=doc["signals"],
        mix=dict(zip(DOMAINS, doc["ratios"], strict=True)),
        sources={
            d: {k: n for k, n in v.items() if k in catalog()} for d, v in doc["counts"].items()
        },
        balanced=doc["order"],
        instruction=dict(identity=sft["identity"], batches=len(sft["units"]), totals=sft["totals"]),
    )
    return data


def check_natural(data):
    def require(test):
        if not test:
            raise ValueError("inconsistent natural report")

    require(data["catalog"] == fingerprint(catalog()))
    require(
        data["files"] == len(catalog())
        and sum(r["size"] for r in catalog().values()) == data["downloaded_bytes"]
    )
    require(data["bpe"]["vocab"] == VOCAB and len(set(data["bpe"]["digits"])) == 10)
    require(data["mix"] == dict(zip(DOMAINS, RATIO, strict=True)))
    total = 0
    for name, d in data["collections"].items():
        require(set(d) == set(SPLITS))
        require(sum(data["sources"][name].values()) == d["train"]["positions"])
        require(
            all(
                0 < x["groups"] <= x["documents"] < x["targets"] < x["positions"]
                for x in d.values()
            )
        )
        total += sum(x["documents"] for x in d.values())
    require(total + data["instruction_excluded"] == data["curated"])
    plan = data["balanced"]
    n = plan["batches"]
    require(n % TILE == 0)
    depth = Counter()
    domain = Counter()
    tail = Counter()
    h = sha256()
    for i in range(n):
        name, offset, level = work(i)
        require(offset * NATURAL == domain[name])
        depth[str(level)] += 1
        domain[name] += NATURAL
        if i >= n * 95 // 100:
            tail[name] += NATURAL
        h.update(struct.pack("<IBB", offset, DOMAINS.index(name), level))
    require(
        h.hexdigest() == plan["order"]
        and plan["targets"] == domain
        and plan["depths"] == depth
        and plan["tail"] == tail
    )
    require(
        all(
            count * 100 == data["mix"][name] * NATURAL * n
            and data["collections"][name]["train"]["positions"] > count
            for name, count in domain.items()
        )
    )
    t = data["instruction"]["totals"]
    i = data["collections"]["instruction"]["train"]
    require(
        t["targets"] == i["targets"]
        and t["pairs"] == i["documents"] == sum(t.get(str(j), 0) for j in (128, 256, 512, 1024))
    )
    return n * NATURAL


def structured_report(corpus, tick):
    from cahokia.iv.material import verify_material

    meta = verify_material(tick, corpus.receipt["identity"])
    return {
        k: meta[k]
        for k in (
            "version",
            "identity",
            "corpus",
            "panels",
            "limit",
            "events",
            "coverage",
            "practical",
        )
    }


def check_events(data, corpus):
    from cahokia.iv.material import PANELS
    from cahokia.iv.schedule import MAX_TEXT, phases

    if (
        data["corpus"] != corpus["identity"]
        or data["limit"] != MAX_TEXT
        or data["events"] != list(phases(MAX_TEXT))
    ):
        raise ValueError("event plan")
    for name, n in PANELS.items():
        r = data["panels"][name]
        if r["roots"] != n or r["requests"] != 4 * n:
            raise ValueError("panel counts")
    report = data["coverage"]
    exposure = report["exposure"]
    t = report["tables"]
    n = exposure["presentations"]
    if (
        n != 16 * sum(data["events"])
        or n != exposure["route"] + exposure["supplied"]
        or any(
            sum(t[k].values()) != n
            for k in ("context", "depth", "families", "availability", "prompt_bins")
        )
        or set(t["length"]) != set("12345678")
        or t["length"]["8"] != exposure["eighth"]
        or exposure["action"] != sum(int(k) * v for k, v in t["length"].items())
        or exposure["halt"] != exposure["action"] - exposure["eighth"]
        or any(
            sum(t[k].values()) != exposure["calls"]
            for k in ("initial_op", "length", "length_depth", "length_phase")
        )
        or any(
            sum(t[k].values()) != exposure["route"]
            for k in ("keyword", "calls_by_count", "calls_by_directive")
        )
        or set(t["time_op"]) != set("23467")
        or set(t["initial_op"]) != set("1234567")
    ):
        raise ValueError("event exposures")
    for k, r in report["cross_validation"].items():
        if not 0 <= r["correct"] <= r["denominator"] <= exposure["route"]:
            raise ValueError(k)
    return n


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", choices=["corpus", "events"])
    args = cli.parse_args()
    if args.build:
        from cahokia.iv.campaign import session

        with session("material-report", reserve=34 * 3600, seconds=600) as owner:
            corpus = Corpus(verify_corpus(owner.tick))
            data = natural_report(corpus, owner.tick)
            check_natural(data)
            if args.build == "corpus":
                write(CORPUS, data)
            else:
                if data != json.loads(CORPUS.read_bytes()):
                    raise ValueError("published corpus differs")
                events = structured_report(corpus, owner.tick)
                check_events(events, data)
                write(EVENTS, events)
            owner.show(state="material aggregates verified")
    data = json.loads(CORPUS.read_bytes())
    print("Natural labels available in matched proportions", check_natural(data))
    if EVENTS.exists():
        print(
            "Structured presentations available",
            check_events(json.loads(EVENTS.read_bytes()), data),
        )


if __name__ == "__main__":
    main()
