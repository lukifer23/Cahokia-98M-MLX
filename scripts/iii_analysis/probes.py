"""Read-only operand and numerical analyses from authenticated paired-experiment receipts."""

from collections import Counter, defaultdict
from statistics import fmean, median
import json

from cahokia.iii.admission import item
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import END, fingerprint
from cahokia.iii.protocol import compare, validate, verify_scope
from scripts.iii_pair.window import directory, outcome, decision


def record(job):
    done = outcome(job)
    plan = decision(done["ledger"])
    result = check(read_json(item(directory() / "evidence", done["result"])), done["result"])
    b = result["binding"]
    if (
        b["decision"] != plan["identity"]
        or b["run"] != plan["run"]
        or b["ledger"] != done["ledger"]
        or b["checkpoint"] != plan["state"]
        or b["model"] != plan["tensors"]["model"]
        or b["update"] != plan["start"]
    ):
        raise ValueError("unverified result binding")
    return result, plan


def addresses(rows):
    if len(rows) != 256 or len({(r["scenario"], r["index"]) for r in rows}) != 256:
        raise ValueError("need all familiar marker proposals")
    stats = {}
    for forward in (True, False):
        subset = [r for r in rows if r["forward"] == forward]
        if len(subset) != 128:
            raise ValueError("unbalanced directions")
        for key in ("left", "right"):
            values = [x[key] for x in subset]
            stats[("forward" if forward else "reverse") + "/" + key] = dict(
                median_margin=median(values),
                positive=sum(x > 0 for x in values),
                within_one=sum(abs(x) <= 1 for x in values),
            )
    return stats


def conditional(rows):
    return dict(
        n=len(rows),
        role_top=sum(x["role_rank"] == 1 for x in rows),
        token_top=sum(x["token_rank"] == 1 for x in rows),
        role_only=sum(x["role_rank"] == 1 and x["token_rank"] > 1 for x in rows),
        token_only=sum(x["role_rank"] > 1 and x["token_rank"] == 1 for x in rows),
        selector_end=sum(x["selected_role"] == END for x in rows),
        language_end=sum(x["wants_turn"] for x in rows),
        mean_turn_probability=fmean(x["turn_probability"] for x in rows),
        role_probability=fmean(x["role_probability"] for x in rows),
        token_probability=fmean(x["token_probability"] for x in rows),
    )


def echo():
    artifact, plan = record("confidence")
    report = check(artifact["report"])
    rows = report["roots"]
    if (
        report["binding"] != artifact["binding"]
        or len(rows) != 64
        or report.get("confidence") != "per-position-v2"
        or report["protocol"] != plan["scope"]["protocol"]
        or fingerprint([r["scenario"] for r in rows]) != plan["scope"]["panel"]
    ):
        raise ValueError("nonregistered echo sample")
    totals = defaultdict(Counter)
    prefixes = defaultdict(list)
    for r in rows:
        for mode in ("verified", "swapped"):
            ex = r[mode]
            free = Counter(ex["free"])
            (width,) = [int(k.removeprefix("width")) for k in free if k.startswith("width")]
            for cell in (mode, "all", f"width{width}", "short" if width <= 3 else "long"):
                totals[cell].update(free)
            if len(ex["decisions"]) != width + free["negative"] + 1:
                raise ValueError("numerical prefix shifted")
            for x in ex["decisions"]:
                role = x["role"]
                prefixes[role].append(x)
                if not role.startswith("remaining"):
                    continue
                k = int(role.removeprefix("remaining"))
                if not 1 <= k <= width:
                    raise ValueError("bad decimal place")
                prefixes[f"width{width}/digit{width-k+1}"].append(x)
                if width >= 4:
                    prefixes["long/" + role].append(x)
                if free[f"reached/{k}"] and not free[f"correct/{k}"]:
                    prefixes["first_digit_failure"].append(x)
                    cause = "early_stop" if free["first/premature"] else "wrong_digit"
                    prefixes[cause].append(x)
    return dict(
        roots=len(rows),
        both=sum(
            r["verified"]["free"]["exact"] and r["swapped"]["free"]["exact"] for r in rows
        ),
        free=totals,
        forced={k: conditional(v) for k, v in prefixes.items()},
        margins=addresses(artifact["margins"]),
    )


def depth():
    result, plan = record("depth")
    reviews = result["reviews"]
    if len(reviews) != 3:
        raise ValueError("missing depth")
    measured = []
    for rec, spec in zip(reviews, plan["scope"], strict=True):
        if check(rec)["binding"] != result["binding"]:
            raise ValueError("unpaired depth")
        verify_scope(rec, spec)
        s = validate(rec)
        auto = [o for r in rec["roots"] for o in r["rows"] if o["condition"] == "autonomous"]
        measured.append(
            dict(
                depth=rec["settings"]["depth"],
                primary=s["primary"],
                language=s["language"],
                presentations=s["presentations"],
                decoding_seconds=s["decoding_seconds"],
                document_seconds=sum(d["seconds"] for d in rec["documents"]),
                required=sum(o["required"] for o in auto),
                supported=sum(o["robust"] for o in auto),
                joint=sum(o["joint"] and o["robust"] for o in auto),
            )
        )
    paired = {}
    for a, b in ((0, 1), (1, 2), (0, 2)):
        diff = compare(reviews[a], reviews[b])
        changes = defaultdict(Counter)
        for x, y in zip(reviews[a]["roots"], reviews[b]["roots"], strict=True):
            for u, v in zip(x["rows"], y["rows"], strict=True):
                if u["condition"] == "marker" and u["tape"] != v["tape"]:
                    raise ArithmeticError("fixed-prefix first-pass writer changed")
                if u["condition"] == "autonomous" and u["required"]:
                    prev = u["robust"] and u["joint"]
                    curr = v["robust"] and v["joint"]
                    changes["supported_joint"].update(
                        corrected=int(curr and not prev), regressed=int(prev and not curr)
                    )
        for key, row in diff["changes"].items():
            changes[key.split("/")[1]].update(row)
        paired[f"{a+1}-{b+1}"] = dict(
            changes=changes,
            language=diff["language"],
            primary=diff["primary"],
            margin=diff["discrimination"],
        )
    return dict(measured=measured, paired=paired)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("echo", "depth"))
    args = parser.parse_args()
    print(
        json.dumps(echo() if args.job == "echo" else depth(), sort_keys=True, allow_nan=False)
    )
