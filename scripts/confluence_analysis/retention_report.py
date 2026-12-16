"""Replay diagnostic joins privately. Export only pooled and stratified counts."""

import argparse
import json
from math import isclose, isfinite

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json
from . import managed, report, retention as r, supplement

FORMAT = "confluence-retention-aggregates-v1"


def arm(source, name, data, restoration):
    s = source.state
    if restoration != dict(state=s["identity"], proof=s["next"], tensors=s["tensors"]):
        raise ValueError("wrong restoration proof")
    routing = validate_routes(source.review, data)
    language = {}
    for donor, record in data["language"].items():
        summary = r.document_changes(
            source.review["documents"], record["documents"], identical=name == donor
        )
        if dict(documents=record["documents"], **summary) != record:
            raise ValueError("unmatched document pairing")
        language[donor] = summary
    return dict(routing=routing, language=language, numerical=data["numerical"])


def gather(done):
    from .endpoint import matched

    i = done["inspect-retention"]
    refs, corpus, _ = matched()
    p = managed.ticket(i)
    result = managed.evidence(i)
    d = result["data"]

    def signed(where):
        record = check(read_json(managed.home() / where / f"{i}.json"))
        if record["ledger"] != i or record["decision"] != p["identity"]:
            raise ValueError("unbound retention evidence")
        return record

    restored = signed("restored")
    status = signed("progress")
    receipt = signed("receipts")
    if (
        p["references"] != {k: v.describe() for k, v in refs.items()}
        or p["retention"] != d["material"]
        or p["data"] != corpus.receipt["identity"]
        or restored["restored"] != d["restored"]
        or status["completed"] != d["costs"]
        or status["arm"] != r.ARMS[-1]
        or status["retention_roots"] != 256
    ):
        raise ValueError("incomplete retention run")
    return dict(
        version=FORMAT,
        ledger=i,
        revision=p["revision"],
        decision=p["identity"],
        receipt=receipt["identity"],
        restore=restored["identity"],
        seconds=receipt["seconds"],
        references=p["references"],
        challenge=p["challenge"],
        panel=d["material"]["digest"],
        **report.select(d, "costs", "device", "memory"),
        arms={
            name: arm(refs[name], name, d["arms"][name], d["restored"][name])
            for name in r.ARMS
        },
    )


def routes(routing, families):
    counts = routing["counts"]
    for cell, n, roots, score in (
        ("direct", 768, 256, "clean"),
        ("required", 256, 128, "joint"),
    ):
        base = counts[f"all/{cell}/original"]
        for mode in r.MODES:
            total = counts[f"all/{cell}/{mode}"]
            parts = []
            for f in r.FAMILIES:
                v = families[f]
                if v[cell] == 0:
                    continue
                part = counts[f"{f}/{cell}/{mode}"]
                if (
                    part["n"] != v[cell]
                    or not isfinite(part["mean_margin"])
                    or any(
                        type(z) != int or not 0 <= z <= part["n"]
                        for k, z in part.items()
                        if k != "mean_margin"
                    )
                    or part["joint"] > part["call"]
                    or part["clean"] + part["call"] > part["n"]
                ):
                    raise ValueError("invalid routing cell")
                if mode == "original" and (
                    part["call"] != v["false" if cell == "direct" else "called"]
                    or part[score] != v[score]
                ):
                    raise ValueError("unmatched Standard retention baseline")
                parts.append(part)
            if (
                total["n"] != n
                or any(
                    sum(z.get(k, 0) for z in parts) != v
                    for k, v in total.items()
                    if k != "mean_margin"
                )
                or not isclose(
                    total["mean_margin"],
                    sum(z["mean_margin"] * z["n"] for z in parts) / n,
                    abs_tol=1e-10,
                )
            ):
                raise ValueError("incomplete routing breakdown")
            if mode == "original":
                continue
            for key in ("call", score):
                paired = routing["paired"][f"{cell}/{mode}/{key}"]
                if (
                    paired["n"] != roots
                    or paired["presentations"] != n
                    or sum(paired[k] for k in ("gains", "losses", "ties")) != roots
                    or not -1 <= paired["delta"] <= 1
                    or (
                        mode not in ("utc", "elapsed")
                        and not isclose(
                            paired["delta"], (total[key] - base[key]) / n, abs_tol=1e-12
                        )
                    )
                ):
                    raise ValueError("invalid paired comparison")


def verify(x, base, probes):
    if (
        x["version"] != FORMAT
        or x["references"] != base["references"]
        or set(x["arms"]) != set(r.ARMS)
        or x["challenge"] != probes["challenge"]
        or not 0 < x["memory"]["peak"] < 11 * (1 << 30)
        or not 0 < sum(x["costs"].values()) <= x["seconds"] <= 1800
        or set(x["costs"])
        != {
            a + "/" + k
            for a in r.ARMS
            for k in ("restore", "routing", "language", "numerical")
        }
    ):
        raise ValueError("unmatched retention experiment")
    for name in r.ARMS:
        a = x["arms"][name]
        source = base["standard"][name]
        routes(a["routing"], source["counts"]["family"])
        if (
            set(a["language"]) != set(r.ARMS)
            or a["language"][name]["language"] != source["language"]
        ):
            raise ValueError("changed native scores")
        for donor, d in a["language"].items():
            for domain, v in source["language"].items():
                z = d["language"][domain]
                if (
                    not isfinite(z["bpb"])
                    or z["bpb"] <= 0
                    or any(v[k] != z[k] for k in ("labels", "bytes", "groups"))
                ):
                    raise ValueError("incomplete language comparison")
            for domain, n in (("pooled", 168), ("python", 24)):
                z = d["paired"][domain]
                if z["group_mean"]["n"] != n or not 0 <= z["better"] + z["worse"] <= (
                    0 if donor == name else n
                ):
                    raise ValueError("different document panel")
        verify_numerical(a["numerical"], probes["arms"][name]["arithmetic"]["counts"])


def validate_routes(record, data):
    groups = data["routing"]["observations"]
    expected = [g for g in record["roots"] if g["family"] in r.FAMILIES]
    if len(groups) != 256:
        raise ValueError("missing scenarios")
    for new, old in zip(groups, expected, strict=True):
        if any(new[k] != old[k] for k in ("scenario", "family")):
            raise ValueError("changed requests")
        original = {
            z["member"]: z for z in old["rows"] if z["condition"] == "autonomous"
        }
        if len(new["members"]) != 4 or set(original) != {
            item["member"] for item in new["members"]
        }:
            raise ValueError("missing requests")
        for item in new["members"]:
            z = original[item["member"]]
            v = item["out"]["original"]
            if (
                set(item["out"]) != set(r.MODES)
                or item["required"] != z["required"]
                or any(
                    v[k] != z[j]
                    for k, j in (
                        ("margin", "margin"),
                        ("call", "called"),
                        ("clean", "clean"),
                        ("terminated", "stopped"),
                    )
                )
                or v["joint"] != (z["joint"] and z["robust"])
            ):
                raise ValueError("unmatched autonomous result")
    routing = r.summary(groups)
    if dict(observations=groups, **routing) != data["routing"]:
        raise ValueError("changed signed aggregates")
    return routing


def verify_numerical(num, known):
    for w in map(str, range(1, 7)):
        v = num[w]
        prior = known["verified/width/" + w]
        if (
            any(
                v[k] != prior[j]
                for k, j in (
                    ("exact", "exact"),
                    ("n", "n"),
                    ("stopped", "terminated"),
                )
            )
            # A returned zero has no minus sign but represents a separate polarity.
            or not prior["polarity"] <= v["sign"] <= v["canonical"]
            or v["canonical"] != v["n"] - prior["malformed"]
        ):
            raise ValueError("not the same verified returns")
        if any(
            v[k] != sum(num[w + "/" + s][k] for s in ("neg", "nonnegative")) for k in v
        ):
            raise ValueError("missing sign group")
    for k, z in num["all"].items():
        if z != sum(num[str(w)][k] for w in range(1, 7)) or not 0 <= z <= 896:
            raise ValueError("incomplete selector matrix")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    base = read_json(report.FIGURES / "iii-confluence-matched.json")
    probes = read_json(report.FIGURES / "iii-confluence-probes.json")
    supplement.verify(probes, base)
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for exclusive compute")
            _, _, done = managed.history(entries())
            result = gather(done)
    else:
        result = read_json(report.FIGURES / "iii-confluence-retention.json")
    verify(result, base, probes)
    print(
        json.dumps(
            result if args.private else result["receipt"],
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
