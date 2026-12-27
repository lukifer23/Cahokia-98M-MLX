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
    return check_coverage(data["coverage"], sum(data["events"]))


def check_coverage(report, applications):
    exposure = report["exposure"]
    t = report["tables"]
    n = exposure["presentations"]
    if (
        n != 16 * applications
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


def check_repair(report, progress):
    """Reconcile a single prospective change against the old schedule and actual exposure."""
    from cahokia.iv.batch import AUX
    from cahokia.iv.repair_material import BOUNDARY, ORIGINAL, start
    from cahokia.iv.instruction import rehearsals
    from scripts.iv_progress import CHANGE

    base = json.loads(EVENTS.read_bytes())
    incoming = report["incoming"]
    if (
        progress["treatment"] != report["change"]
        or report["change"] != CHANGE
        or progress["lineage"] != report["lineage"]
        or incoming["clocks"] != BOUNDARY.clocks
        or incoming["revision"] != ORIGINAL
        or incoming["totals"]["natural"] != BOUNDARY.labels
        or base["identity"] != progress["material"]
        or base["identity"] != report["base"]
        or report["remaining"] + BOUNDARY.events != sum(base["events"])
    ):
        raise ValueError("wrong incoming history")
    future = report["coverage"]
    n = check_coverage(future, report["remaining"])
    table = future["tables"]
    old = table["original_labels"]
    labels = future["exposure"]
    kept = incoming["totals"]
    actual = progress["grounded_events"]["counts"]
    if (
        old.keys() != base["coverage"]["exposure"].keys()
        or any(kept[k] + old[k] != v for k, v in base["coverage"]["exposure"].items())
        or any(
            old[k] != labels[k]
            for k in (
                "presentations",
                "route",
                "calls",
                "supplied",
                "action",
                "eighth",
                "halt",
                "role",
                "improve",
            )
        )
        or labels["read_ok"] + labels["unavailable"] + labels["invalid"]
        != labels["calls"] + labels["supplied"]
        or labels["linked"] + labels["singleton_or_first"] != labels["previous"]
        or 2 * (labels["revised"] + labels["unchanged"]) != labels["version"]
        or sum(table["rewritten"].values()) != sum(table["new_first"].values())
        or any(
            not 0 < table["result_first"][k] <= table["new_first"][k] <= v
            for k, v in table["initial_op"].items()
        )
        or any(v % 2 for k, v in labels.items() if k.startswith("contrast_"))
        # Eligibility for generated prefixes depends on model decisions.
        or any(v > labels[k] for k, v in actual.items() if k not in AUX)
        or Counter(dict(kept, natural=0)) + Counter(actual) != Counter(progress["events"]["counts"])
    ):
        raise ValueError("incompatible replacement exposures")
    primary = json.loads((FIGURES / "iv-main.json").read_bytes())["dev"]["reader"]
    design = json.loads((FIGURES / "iv-review-design.json").read_bytes())
    for size, counts in design["counts"].items():
        controls = report["main_controls"][size]
        if controls.keys() != primary.keys():
            raise ValueError("missing return controls")
        for name, values in controls.items():
            field = "unknown" if name in ("missing", "invalid") else "faithful"
            if not (
                0 <= values[field]["count"] <= values["termination"]["count"] <= counts["reader"]
                and values[field]["total"] == values["termination"]["total"] == counts["reader"]
                and all(v["rate"] == v["count"] / v["total"] for v in values.values())
                and all(
                    v["count"] <= report["main_controls"]["320"][name][k]["count"]
                    for k, v in values.items()
                )
                and (
                    size != "320"
                    or all(
                        primary[name][k]["count"] == v["count"]
                        for k, v in values.items()
                        if k != "unknown"
                    )
                )
            ):
                raise ValueError("inconsistent response to a supplied return")
    rehearsal = report["planned_rehearsal"]
    units = json.loads(CORPUS.read_bytes())["instruction"]["batches"]
    texts, events = rehearsals(progress["target"] // NATURAL, units)
    if (
        len(set(events)) != len(events)
        or len(set(texts)) != len(texts)
        or rehearsal["original"] != sum(i < start(phase) for phase, i in events)
        or rehearsal["original"] + rehearsal["changed"] != len(events)
        or rehearsal["replay"] != len(texts)
        or rehearsal["event"] != len(events)
        or rehearsal["presentations"] != 16 * len(events)
        or rehearsal["instruction"] != units
        or rehearsal["last"]
        != progress["target"] // NATURAL
        + progress["planned_events"]
        + units
        + len(texts)
        + len(events)
    ):
        raise ValueError("rehearsal changed work order or exposure")
    proof = report["resume"]
    if (
        incoming["files"] != proof["files"]
        or incoming["journal"] != proof["journal"]
        or proof["next_work"] != incoming["next_work"]
        or proof["clocks"] != BOUNDARY.clocks
        or proof["first"] != BOUNDARY.update + 1
        or proof["tail"]
        or proof["restart"] != BOUNDARY.update + 256
        or proof["restored_work"] != proof["restart_work"]
        or proof["first_restored"] != proof["restart"] + 1
        or not proof["restart"] < proof["covered"] <= progress["position"]
        or proof["restart_clocks"][:3] != [proof["restart"]] * 3
        or proof["first_event_work"] != report["checks"][0]["work"]
        or {r["context"] for r in report["checks"]} != {128, 256, 512, 1024}
        or {r["depth"] for r in report["checks"]} != {1, 2, 3}
        or {r["prefix"] for r in report["checks"]} != {True, False}
        or not all(
            0 < r["preclip"] < float("inf") and 0 < r["peak"] <= 11 << 30 for r in report["checks"]
        )
    ):
        raise ValueError("discontinuous restoration")
    if (
        report["checks"][0]["preclip"] != report["matched"]["bounded_path"]["first_gradient"]
        or report["checks"][0]["loss"] != report["matched"]["bounded_path"]["first_loss"]
        or sum(report["matched"]["incoming_nonliteral"].values())
        != report["matched"]["incoming_path"]["rates"]["nonliteral"][0]
        or [r["row"] for r in report["costs"]] != list(range(46, 59))
        or any(r["seconds"] <= 0 or not 0 <= r["peak"] <= 11 << 30 for r in report["costs"])
    ):
        raise ValueError("missing engineering evidence at repair")
    if "resumptions" in progress:
        restarts = {row["first"]: row["work"] for row in progress["resumptions"]}
        if (
            restarts.get(proof["first"]) != proof["next_work"]
            or restarts.get(proof["first_restored"]) != proof["restored_work"]
        ):
            raise ValueError("different first work after restart")
    for arm in ("incoming_path", "bounded_path"):
        v = report["matched"][arm]
        den = report["matched"]["labels"]
        if (
            den["presentations"] != 16 * 16
            or den["linked"] + den["singleton_or_first"] != den["revised"] + den["unchanged"]
            or len(v["heads"]) != 8
            or not all(0 <= x[k] <= den["named"] for x in v["heads"] for k in ("saturated", "hits"))
            or any(not 0 <= a <= b for a, b in v["rates"].values())
            or any(
                v["rates"][key][1] != den[k]
                for key, k in (
                    ("predecessor_correct", "linked"),
                    ("false_link", "singleton_or_first"),
                    ("both_revised", "revised"),
                    ("both_unchanged", "unchanged"),
                    ("first_correct", "calls"),
                    ("ok_exact", "read_ok"),
                    ("lookup_correct", "direct_address"),
                )
            )
            or not -1 <= v["median_cosine"] <= 1
        ):
            raise ValueError("inconsistent frozen comparison")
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

    repair = FIGURES / "iv-repair.json"
    if repair.exists():
        progress = json.loads((FIGURES / "iv-progress.json").read_bytes())
        print(
            "Rechecked remaining presentations at repair",
            check_repair(json.loads(repair.read_bytes()), progress),
        )


if __name__ == "__main__":
    main()
