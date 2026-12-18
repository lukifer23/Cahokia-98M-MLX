"""Audit the exact tensor transfer and causal checks independently of training scores."""

from collections import Counter
from math import isfinite, prod

from cahokia.iii.artifacts import SHA, check, sign
from cahokia.iii.config import fingerprint
from scripts.deliberation import release, spec


def inventory():
    items = spec.mapping()
    rows = {}
    for group, values in items.items():
        kinds = Counter()
        for k, v in values.items():
            if v["source"] != (k if v["mode"] == "copy" else None):
                raise ValueError("wrong source tensor")
            count = prod(v["shape"])
            width = {"F32": 4, "U64": 8, "U32": 4, "BF16": 2}[v["dtype"]]
            bucket = "retained" if v["mode"] == "copy" else "fresh"
            kinds[bucket + "/bytes"] += count * width
            kinds[bucket + "/scalars"] += count
            kinds[bucket + "/leaves"] += 1
        rows[group] = dict(kinds)
    return rows


def migration(rows, w, x):
    from scripts import iii_deliberation_report as core

    i = x.history.done["migrate"]
    data = release.evidence(i)["data"]
    eng = data["engineering"]
    s = x.parent.state
    previous = x.incoming.state
    core.require(
        data["map"] == spec.mapping()
        and data["copied"]["copied"] == previous["tensors"]
        and s["chain"] == previous["chain"]
        and s["progress"] == previous["progress"]
        and s["rates"] == previous["rates"]
        and s["identity"] == data["checkpoint_new"]
        and data["new_tensors"] == s["tensors"]
        and data["new_proof"] == s["next"]
        and s["parent"] == spec.TRANSITION,
        "bad migration",
    )
    paths = {}
    for k, r in eng["paths"].items():
        paths[k] = dict(
            **core.fields(
                r,
                "commit following change_at_marker dispatched selected_status writer_max_change hidden_relative_change",
            ),
            cached=[core.fields(item, "writer marker next") for item in r["cached"]],
            generation={
                key: core.fields(r["generation"][key], "called turn exact")
                for key in ("autonomous", "marker", "verified", "missing")
            },
        )
    return sign(
        dict(
            version="deliberation-migration-v1",
            attempt=core.closed(rows, i),
            window=w["identity"],
            lineage=data["lineage"],
            checkpoint=s["identity"],
            parent=s["parent"],
            next=s["next"],
            tensors=s["tensors"],
            rates=s["rates"],
            chain=s["chain"],
            mapping=fingerprint(data["map"]),
            inventory=inventory(),
            copied=core.fields(
                data["copied"], "copied weights slots new_moments retained initialized"
            ),
            paths=paths,
            elapsed=core.numeric(eng["elapsed"]),
            activity=core.numeric(eng["activity"]),
            objective=eng["objective"],
            gradient_work=eng["gradient_work"],
        )
    )


def verify_migration(record):
    from scripts import iii_deliberation_report as core

    z = check(record)
    a = z["attempt"]
    core.verify_attempt(a, "migrate", a["ledger"])
    inc = core.public("preparation")["incoming"]
    cp = z["copied"]
    summary = spec.architecture()["inventory"]
    before, after = inc["proof"], z["next"]
    raw = sum(v[key] for v in z["inventory"].values() for key in ("retained/bytes", "fresh/bytes"))
    if (
        z["version"] != "deliberation-migration-v1"
        or z["window"] != core.WINDOW
        or z["mapping"] != fingerprint(spec.mapping())
        or z["inventory"] != inventory()
        or raw != summary["state_bytes"]
        or cp["copied"] != inc["tensors"]
        or z["rates"] != inc["rates"]
        or z["chain"] != inc["chain"]
        or z["parent"] != inc["checkpoint"]
        or z["lineage"] == spec.LINEAGE
        or any(not SHA.fullmatch(z[k]) for k in ("lineage", "checkpoint", "gradient_work"))
        or any(
            not SHA.fullmatch(z["tensors"][k]) or z["tensors"][k] == inc["tensors"][k]
            for k in ("model", "optimizer")
        )
        or any(before[k] != after[k] for k in ("schedule", "work", "fraction"))
        or not isfinite(after["loss"])
        or after["loss"] <= 0
        or [cp[k] for k in ("weights", "slots", "new_moments", "retained", "initialized")]
        != [126, 174, 20, 79968063, 2083729]
        or cp["retained"] + cp["initialized"] != summary["parameters"]
    ):
        raise ValueError("different migration inventory or proof")
    if (
        set(z["activity"]) != set(spec.config().model.additions())
        or not all(isfinite(v) and v > 0 for v in z["activity"].values())
        or not 0 < z["objective"] < float("inf")
        or set(z["paths"]) != {"1", "2", "3"}
    ):
        raise ValueError("missing derivative or depth")
    for key, proof in z["paths"].items():
        when = spec.commitment(int(key))
        if (
            proof["commit"] != when
            or proof["following"] != int(key) - when
            or proof["dispatched"] != 1
            or not 0 < proof["change_at_marker"] < float("inf")
            or len(proof["cached"]) != 2
            or not all(
                0 <= v["writer"] <= 0.25 and 0 <= v["marker"] < 0.10 and 0 <= v["next"] < 0.10
                for v in proof["cached"]
            )
        ):
            raise ValueError("bad number or timing of calls, cache or payload path")
        for condition, g in proof["generation"].items():
            if (
                (condition != "autonomous" and g["called"] != (condition == "marker"))
                or g["exact"]
                and not g["turn"]
            ):
                raise ValueError("wrong execution provenance")
    time = core.numeric(z["elapsed"])
    if time["seconds_max_error"] >= 0.5:
        raise ValueError("lost adjacent second")
    for table in (
        time["inputs"],
        time["phases"],
        *(time[k][d] for k in ("source", "migrated") for d in ("fp32", "bf16")),
    ):
        for key in ("boundary", "above", "missing"):
            p = table[key]
            if p["n"] != 97 or p["aliases"] > 97 or not p["minimum"] <= p["median"] <= p["maximum"]:
                raise ValueError("wrong clock comparison")
    previous = core.public("baseline")["attempt"]
    if a["ledger"] != 456 or a["before"] != previous["after"]:
        raise ValueError("unbound migration cost")
    return check(z, "cc24b207ddd6fc4c343eb1097d454e6b9b27ea60d2cd0f9b3fbcdef6de49a1dc")
