"""Publish only post-filter counts, custody digests and paired public denominators."""

import argparse
from collections import Counter
import json
from math import isclose

from cahokia.iii.artifacts import check, read_json, sign, SHA
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import depth
from scripts.confluence_analysis.material import association
from scripts.confluence_analysis.repair_result import aggregate
from scripts.confluence_next import recipe
from . import admission, book, curriculum, custody as c

FIGURES = c.BASE_PATH / "docs/figures"
NAME = "iii-retention-material"
CORE = ("rows", "routing", "calls", "returns", "assistant", "places", "fields")


def collect(i):
    p = book.ticket(i)
    if p["job"] != "seal" or p["protocol"] != c.protocol():
        raise ValueError("wrong material decision")
    sealed = book.evidence(i)
    data = sealed["data"]
    refs = admission.inputs()
    s = data["schedule"]
    stats = s["stats"]
    d = stats["distribution"]
    if (
        p["inputs"] != refs.describe()
        or s["work"][0] != refs.first["work"]
        or len(s["events"]) != 1253
        or len(s["work"]) != 12536
        or s["next"] != refs.control.state["next"]["work"]
        or data["work"] != fingerprint(s["work"])
        or s["natural"] != fingerprint([w for j, w in enumerate(s["work"]) if j % 10 != 9])
        or d["work"] != fingerprint(s["work"][9::10])
    ):
        raise ValueError("unmatched seal, data or boundary")
    estimates = {
        k: stats[k]
        for k in (
            "groups",
            "unique_prompts",
            "exposure",
            "remaining",
            "labels",
            "slots",
            "timing",
            "clock_distance",
            "patterns",
            "widths",
            "quarters",
            "sections",
            "shortcuts",
            "opcodes",
            "gaps",
            "temporal",
            "identifiers",
            "tables",
            "associations",
        )
    }
    estimates.update(
        cells=d["cells"],
        replenished=d["retries"],
        edges=d["distinct_edges"],
        roots=d["roots"],
        association=d["associations"],
        tables_by_family={k: v for k, v in d["tables"].items() if k != "name_role"},
    )
    return sign(
        dict(
            version=NAME,
            ledger=i,
            release=c.WINDOW,
            source=p["revision"],
            protocol=p["protocol"],
            decision=p["identity"],
            manifest=sealed["identity"],
            lineage=c.lineage(refs, sealed, p)["identity"],
            inputs=p["inputs"],
            schedule=fingerprint(s),
            accepted=fingerprint(stats),
            work=data["work"],
            natural=s["natural"],
            order=s["order"],
            control=s["control"],
            event_work=d["work"],
            cursor=s["cursor"],
            reserved_edges=len(data["reserved"]["blocked"]),
            reserved_prompts=len(data["reserved"]["forbidden"]),
            exposure=estimates,
            domains=data["natural"],
            storage=p["storage"],
        )
    )


def verify(record):
    x = check(record)
    c.anchors(x["inputs"]["corrected"], x["inputs"]["elementary"])
    if x["version"] != NAME or x["protocol"] != c.protocol() or x["release"] != c.WINDOW:
        raise ValueError("unregistered material")
    for k in (
        "decision",
        "manifest",
        "lineage",
        "protocol",
        "schedule",
        "accepted",
        "work",
        "natural",
        "order",
        "control",
        "event_work",
    ):
        if not SHA.fullmatch(x[k]):
            raise ValueError("missing material digest")
    control = aggregate("elementary-result")["training"]
    if (
        x["control"] != control["material"]["work_digest"]
        or x["domains"] != control["natural"]
        or x["inputs"]["inventory"] != c.wire(recipe.config().model.summary())
        or x["cursor"]
        != dict(text_steps=37162, event_steps=3605, start_text=25879, start_event=2352, stage=1)
    ):
        raise ValueError("different comparison")
    a = x["exposure"]
    v = a["exposure"]
    cfg = recipe.config()
    by_depth = Counter()
    last = {}
    gaps = Counter()
    groups = Counter()
    for i in range(1253):
        for family, j in curriculum.placements(i):
            by_depth[f"depth/{depth(cfg,1,'event',i)}/{family}"] += 4
            groups[family] += 1
            gaps[family] = max(gaps[family], i - last.get(family, -1) - 1)
            last[family] = i
    for k, n in groups.items():
        gaps[k] = max(gaps[k], 1252 - last[k])
        labels = a["labels"][k]
        if (
            labels["rows"] != 4 * n
            or labels["rows"] != labels["routing"] + labels["returns"] - labels["calls"]
            or labels["ordinary"] != labels["assistant"] - labels["calls"]
        ):
            raise ValueError("incorrect active label count")
    if (
        a["roots"] != groups
        or a["groups"] != 5012
        or a["gaps"] != gaps
        or set(a["labels"]) != set(groups)
        or any(n != v[k] for k, n in by_depth.items())
        or v["rows"] != 20048
        or (v["calls"], v["routing"], v["returns"]) != (6965, 17632, 9381)
        or any(v[k] != sum(r[k] for r in a["labels"].values()) for k in CORE)
        or sum(a["opcodes"].values()) != v["calls"]
        or a["remaining"]["rows"] != 80
    ):
        raise ValueError("wrong exposure")
    slots = a["slots"]
    records = a["tables"]["record_op_revision"]
    signs = a["tables_by_family"]["operation_sign/visible"]
    if (
        a["temporal"] != dict(yes=462, no=462, unknown=276)
        or any(
            slots["records/current/" + k] != 500
            or slots["binding/original/" + k] != 180
            or slots["binding/current/" + k] != 662
            for k in ("changed", "other")
        )
        or any(
            sum(m[role] for m in records.values()) != slots["records/writer/" + role]
            for role in ("left", "right", "irrelevant")
        )
        or any(sum(m.values()) != 500 for m in records.values())
        or signs["2"] != signs["3"]
        or min(signs["2"].values()) < 1
        or any(v["op/0/" + k] != n for k, n in a["opcodes"].items())
        or v["fields"] != 4 * v["calls"] + 3 * v["address/1/a/intermediate"]
        or sum(a["widths"]["executed"].values()) != v["calls"]
        or sum(a["widths"]["supplied"].values()) != v["returns"] - v["calls"]
        or v["sign/zero"] + v["sign/negative"] + v["sign/positive"] != v["returns"]
        or any(v["replaced/" + k] != n for k, n in a["replenished"].items())
    ):
        raise ValueError("unmatched labels or state contrasts")
    for scope in ("executed", "supplied"):
        for w in "123456":
            n = a["widths"][scope][w]
            key = scope + "/" + w
            if (
                sum(a["tables"]["sign_by_width"][key].values()) != n
                or any(
                    sum(t.get(key, 0) for t in a[tag].values()) != n
                    for tag in ("quarters", "sections")
                )
                or w in "56"
                and n < (150 if scope == "executed" else 500)
            ):
                raise ValueError("inconsistent width support")
    for tables, agg in (("tables_by_family", "association"), ("tables", "associations")):
        for k, v in a[tables].items():
            actual = association(v)
            stats = a[agg][k]
            if any(
                not isclose(x, stats[j], rel_tol=1e-10, abs_tol=1e-12) for j, x in actual.items()
            ):
                raise ValueError("invalid shortcut baseline")
    if sum(d["targets"] for d in x["domains"]["windows"]["matched"].values()) != 46215168:
        raise ValueError("different natural corpus")
    return x


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--seal", type=int)
    args = cli.parse_args()
    record = collect(args.seal) if args.seal else read_json(FIGURES / (NAME + ".json"))
    print(json.dumps(verify(record), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
