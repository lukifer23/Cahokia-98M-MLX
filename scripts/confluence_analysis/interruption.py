"""Bind an abandoned heartbeat to a fresh approval without editing campaign history."""

import math

from cahokia.iii.artifacts import check, read_json, sign


def witness(folder, row, plan):
    """Capture only the open on-disk observation. Settlement belongs to compute_session."""
    i = row["id"]
    if (
        row["finish_utc"] is not None
        or row["outcome"] is not None
        or row["phase"] != plan["phase"]
        or plan["budget"]["tail"] + 1 != i
        or not math.isfinite(row["seconds"] or 0)
        or (row["seconds"] or 0) < 0
        or (folder / "receipts" / f"{i}.json").exists()
    ):
        raise ValueError("not an abandoned followup")
    evidence = {}
    for sub in ("restored", "progress", "failed"):
        path = folder / sub / f"{i}.json"
        if path.exists():
            obj = check(read_json(path))
            if obj["decision"] != plan["identity"] or obj["ledger"] != i:
                raise ValueError("incorrect interrupted evidence")
            evidence[sub] = obj["identity"]
    return sign(
        dict(
            open_row=row,
            charge=(row["seconds"] or 0) + 15,
            decision=plan["identity"],
            job=plan["job"],
            evidence=evidence,
        )
    )


def before(rows, current, proof):
    """Return the actual proposal-time prefix, including an unclosed predecessor if applicable."""
    prior = [r for r in rows if r["id"] < current["id"]]
    if proof is None:
        if prior and prior[-1]["outcome"] == "interrupted":
            raise ValueError("missing interruption approval")
        return prior
    raw = check(proof)["open_row"]
    if (
        not prior
        or raw["id"] + 1 != current["id"]
        or raw["finish_utc"] is not None
        or raw["outcome"] is not None
        or proof["charge"] != (raw["seconds"] or 0) + 15
        or prior[-1]
        != dict(
            raw,
            seconds=proof["charge"],
            finish_utc=current["start_utc"],
            outcome="interrupted",
        )
    ):
        raise ValueError("unexpected ledger settlement")
    return [*prior[:-1], raw]
