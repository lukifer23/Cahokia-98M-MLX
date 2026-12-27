"""Verify the one treatment transition without modifying the original lineage or receipts."""

from .campaign import home, file_hash, rows
from .checkpoint import checked, FILES
from .course import lineage
from .repair_material import BOUNDARY, REQUEST, ORIGINAL, MAX_TEXT, verified, seal

BUILDER = "ae1c6ced86dbc7b50aab827f6032c74a6a507700"
MATERIAL = "903212efba170135478a9aa5b39277c895b2895fed635b455c22d3529691304b"


def scope(owner, host, corpus, material, schedule, tick):
    line = lineage(owner, host, corpus, material, schedule, historical_revision=ORIGINAL)
    request = seal(home() / "repair-authority.json", REQUEST)
    folder = home() / "pins" / "before-repair"
    parent = seal(folder / "state.json", request["parent"])
    exposure = checked(home() / "exposure.json")
    if (
        request["lineage"] != line["identity"]
        or request["authority"] != line["authority"]
        or any(
            parent[k] != request[k]
            for k in ("lineage", "authority", "revision", "update", "cursor", "clocks", "journal")
        )
        or parent["next"]["work"] != request["next_work"]
        or parent["clocks"] != BOUNDARY.clocks
        or parent["linked_offset"] != 0
        or parent["run"]["reviews"] != ["opening", "main"]
        or parent["run"]["stage"] != "pretraining"
        or not parent["run"]["qualified"]
        or parent["run"]["target"] != MAX_TEXT
        or exposure["target"] != MAX_TEXT
        or exposure["lineage"] != line["identity"]
        or owner.rev == ORIGINAL
    ):
        raise ValueError("wrong trajectory, authority or incoming state")
    for name in FILES:
        path = folder / name
        if path.resolve() != path or file_hash(path, tick) != parent["files"][name]:
            raise ValueError("invalid incoming tensor pin")
    data = verified(material, tick)
    if data["builder"] != BUILDER or data["identity"] != MATERIAL:
        raise ValueError("unverified event builder")
    body = dict(
        request=REQUEST,
        lineage=line["identity"],
        parent=parent["identity"],
        exposure=exposure["identity"],
        revision=owner.rev,
        repair=data["identity"],
    )
    return line, parent, body


def admitted(owner, host, corpus, material, schedule, tick):
    line, _, body = scope(owner, host, corpus, material, schedule, tick)
    record = checked(home() / "repair.json")
    job = rows()[record["job"] - 1]
    if (
        record["scope"] != body
        or job["phase"] != "grounded-verification"
        or job["revision"] != owner.rev
        or job["dirty"]
        or job["outcome"] != "completed"
        or job["authority"] != line["authority"]
        or job["end"] is None
    ):
        raise ValueError("unverified execution revision or incomplete native checks")
    return line, record


def bind(state, record, *, transition=False):
    """Only the exact pinned parent may enter the amended trajectory once."""
    scope = record["scope"]
    run = state["run"]
    if state["lineage"] != scope["lineage"] or run["target"] != MAX_TEXT:
        raise ValueError("resume lineage mismatch")
    if state["identity"] == scope["parent"] and transition:
        if "repair" in run or state["update"] != BOUNDARY.update:
            raise ValueError("pre-change state mismatch")
        return dict(run, repair=scope["repair"], validation=record["identity"])
    if (
        state["update"] < BOUNDARY.update
        or state["revision"] != scope["revision"]
        or run.get("repair") != scope["repair"]
        or run.get("validation") != record["identity"]
    ):
        raise ValueError("unadmitted repair or rollback")
    return run
