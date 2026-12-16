"""Post hoc, within-root changes in existing autonomous outputs, decisions and tapes."""

from collections import Counter, defaultdict
from cahokia.iii.protocol import Review

# Each index denotes one distinct expected answer within the root.
EXPECTED = {
    "time": (0, 1, 1, 2),
    "integrated": (0, 1, 1, 2),
    "conditional": (0, 1, 1, 0),
    "invariance": (0, 0, 0, 0),
    "records": (0, 1),
}


def summarize(record):
    if record["protocol"] not in (Review().identity, Review(split="transfer").identity):
        raise ValueError("wrong comparison scope")
    result = defaultdict(Counter)
    for root in record["roots"]:
        family = root["family"]
        if family not in EXPECTED:
            continue
        names = (
            ("before", "equal", "after", "missing")
            if family in ("time", "integrated")
            else ("base", "edit") if family == "records" else ("0", "1", "2", "3")
        )
        rows = {r["member"]: r for r in root["rows"] if r["condition"] == "autonomous"}
        chosen = [rows[k] for k in names]
        outputs = [r["output"] for r in chosen]
        required = [r["required"] for r in chosen]
        hits = [
            (r["robust"] and r["exact"]) if r["required"] else r["clean"]
            for r in chosen
        ]
        calls = [r["called"] for r in chosen]
        expected = EXPECTED[family]
        shape = all(
            (a == b) == (outputs[i] == outputs[j])
            for i, a in enumerate(expected)
            for j, b in enumerate(expected)
            if i < j
        )
        item = result[family]
        item.update(
            n=1,
            identical=int(len(set(outputs)) == 1),
            pattern=int(shape),
            correct=int(all(hits)),
            both=int(all(hits) and shape),
            routed=int(required == calls),
            changed_action=int(len(set(calls)) > 1),
            changed_margin=int(len({r["margin"] for r in chosen}) > 1),
            changed_tape=int(all(calls) and len({r["tape"] for r in chosen}) > 1),
            all_called=int(all(calls)),
        )
        if family in ("time", "integrated"):
            item.update(
                boundary_change=int(outputs[0] != outputs[1]),
                boundary_both=int(all(hits[:2])),
                wrong_extra_change=int(outputs[1] != outputs[2]),
                all_present=int(all(hits[:3])),
                present_constant=int(len(set(outputs[:3])) == 1),
                missing_differs=int(outputs[3] not in outputs[:3]),
                missing_correct=int(hits[3]),
            )
        if family == "invariance":
            item["official"] += int(
                all(r["joint"] if r["required"] else r["clean"] for r in chosen)
            )
    return {k: dict(v) for k, v in result.items()}


def verify(data, arm):
    if set(data) != set(EXPECTED):
        raise ValueError("missing response contrast")
    roots = arm["primary"]
    for k, v in data.items():
        if (
            v["n"] != 64
            or any(type(n) is not int or not 0 <= n <= 64 for n in v.values())
            or v["correct"] > v["routed"]
            or not max(0, v["correct"] + v["pattern"] - 64)
            <= v["both"]
            <= min(v["correct"], v["pattern"])
            or v["changed_tape"] > v["all_called"]
            or v["changed_action"] + v["all_called"] > 64
        ):
            raise ValueError("invalid response counts")
        if k == "invariance":
            if (
                v["identical"] != v["pattern"]
                or v["correct"] > v["official"]
                or v["official"] != roots["invariance"]["hits"]
            ):
                raise ValueError("wrong invariance denominator")
        elif v["identical"] + v["pattern"] > 64:
            raise ValueError("constant response cannot follow changing targets")
        if k not in ("time", "integrated"):
            continue
        if (
            not v["correct"]
            <= v["all_present"]
            <= v["boundary_both"]
            <= v["boundary_change"]
            or v["boundary_change"] + v["present_constant"] > 64
            or v["wrong_extra_change"] + v["pattern"] > 64
            or v["pattern"] > v["missing_differs"]
            or v["missing_correct"]
            != arm["temporal_and_state"][k + "/missing"]["clean"]
        ):
            raise ValueError("wrong temporal response pattern")
    if (
        data["time"]["all_present"] != roots["transition"]["hits"]
        or data["time"]["missing_correct"] != roots["missing"]["hits"]
        or data["integrated"]["correct"] != roots["integrated"]["hits"]
    ):
        raise ValueError("different time criteria")
