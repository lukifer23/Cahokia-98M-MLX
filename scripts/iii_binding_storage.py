"""Read-only campaign allocation and Binding publication audit. No tensor payload is exported."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, budget
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign, sha, storage
from cahokia.iii.snapshots import GENERATION, FILES, head
from scripts import iii_binding_report as pause
from scripts.binding import custody, storage as policy
from scripts.retention import development

NAME = "iii-binding-storage"
LARGE = 25 * 2**20


def archive_chain(groups, live, latest, staged, serial_pointer, *, origin=pause.FORK):
    """Check all three logs, including entries unrelated to the most recent intent."""
    intents, published, finished = groups
    if not intents or intents != published or intents != finished:
        raise ValueError("incomplete checkpoint publication history")
    parent = origin
    prev = None
    updates = []
    for name, receipt in sorted(intents.items()):
        r = check(receipt)
        if (
            not GENERATION.fullmatch(name)
            or name != r["generation"]
            or r["parent"] != parent
            or r["previous"] != prev
            or prev is not None
            and name[:13] <= prev[:13]
        ):
            raise ValueError("broken signed save sequence")
        updates.append(int(name[1:13]))
        parent = r["state"]
        prev = name
    if sorted(live) != sorted(intents)[-2:] or len(live) != 2 or latest != prev:
        raise ValueError("unexpected durable pair or pointer")
    if staged or serial_pointer != latest:
        raise ValueError("unresolved serialization evidence")
    return dict(
        publications=len(intents),
        previous=updates[-2],
        durable=updates[-1],
        checkpoint=parent,
        journal=intents[latest]["chain"],
        latest_publication=intents[latest]["identity"],
        staging_entries=len(staged),
        serialization_pointer_tracks_publication=True,
    )


def audit_folder(folder, *, origin=pause.FORK, lineage=pause.LINEAGE):
    def members(key):
        d = folder / key
        if d.resolve() != d or not d.is_dir() or any(q.is_symlink() for q in d.iterdir()):
            raise ValueError("unsafe publication directory")
        return sorted(d.iterdir())

    logs = []
    for area in ("intents", "publications", "published"):
        files = members(area)
        if any(f.suffix != ".json" or not f.is_file() for f in files):
            raise ValueError("unresolved publication metadata")
        logs.append({f.stem: check(read_json(f)) for f in files})
    live = [q.name for q in members("checkpoints") if q.name != "latest"]
    staged = [q.name for q in members("serialization") if q.name != "latest"]
    latest = head(folder / "checkpoints")
    state = archive_chain(
        logs,
        live,
        latest.name,
        staged,
        (folder / "serialization" / "latest").read_text().strip(),
        origin=origin,
    )
    for name in live:
        record = check(
            read_json(folder / "checkpoints" / name / "state.json"), logs[0][name]["state"]
        )
        if record["lineage"] != lineage or record["chain"] != logs[0][name]["chain"]:
            raise ValueError("different published state")
    pin = folder / "pins" / "endpoint"
    if pin.exists():
        if (
            pin.resolve() != pin
            or not all((latest / f).samefile(pin / f) for f in FILES[:2])
            or check(read_json(pin / "state.json"))["identity"] != state["checkpoint"]
        ):
            raise ValueError("endpoint does not share the frozen tensors")
    return dict(state, pinned=pin.exists())


def category(relative):
    parts = relative.parts
    if parts[0] != "iii":
        return {
            "data": "legacy data",
            "runs": "legacy runs",
            "checkpoints": "legacy checkpoints",
            "milestones": "legacy milestones",
        }.get(parts[0], "other legacy and shared")
    if parts[1] == "data":
        return "III prepared inputs"
    if parts[1] == "input":
        return "III raw inputs"
    if parts[1:3] == ("runs", custody.VERSION):
        return "Binding"
    return "prior III and shared"


def tensor_kind(rel):
    return "model" if rel.name == FILES[0] else "optimizer" if rel.name == FILES[1] else None


def binding_area(rel):
    key = rel.parts[3]
    return {
        "origins": "origin metadata",
        "origin": "migrated source",
        "source": "migration pin metadata",
        "checkpoints": "rolling pair",
        "pins": "endpoint metadata",
        "steps": "journal",
        "periodic": "health",
        "serialization": "serialization",
        "reviews": "reviews",
        "transfer": "reviews",
        "focused": "reviews",
        "intents": "publication history",
        "published": "publication history",
        "publications": "publication history",
        "evidence": "evidence",
    }.get(key, "other")


def inventory(home, *, successor=None):
    counts = Counter()
    names = Counter()
    by_size = defaultdict(list)
    observed = set()
    areas = Counter()
    additional = Counter()
    linked = Counter()
    tensors = defaultdict(Counter)
    shared = Counter()
    # The two immutable origin tensors belong to the parent and only add links here.
    binding = custody.folder()

    # Charge the input parent first, Binding second, and the successor's
    # cross-lineage source pin after both. Directory names sort differently.
    def owner_order(p):
        inherited = p.parts[-4:-2] == ("source", "pins")
        child = successor is not None and p.is_relative_to(successor)
        return (inherited or child, p.is_relative_to(binding), p)

    paths = sorted(home.rglob("*"), key=owner_order)
    for path in paths:
        if path.is_dir():
            continue
        rel = path.relative_to(home)
        st = path.lstat()
        key = (st.st_dev, st.st_ino)
        allocated = st.st_blocks * 512
        counts.update(paths=1, logical=st.st_size)
        label = (
            "Deliberation"
            if successor is not None and path.is_relative_to(successor)
            else category(rel)
        )
        kind = tensor_kind(rel)
        if kind:
            tensors[kind].update(
                paths=1,
                pin_paths=int("pins" in rel.parts),
                checkpoint_paths=int("checkpoints" in rel.parts),
            )
        if key in observed:
            if label == "Deliberation" and kind:
                if rel.parts[3] not in ("source", "origin", "pins") or "pins" not in rel.parts:
                    raise ValueError("unexpected shared successor tensor")
                linked[rel.parts[3]] += allocated
            if label == "Binding" and kind:
                if rel.parts[3] not in ("pins", "origins"):
                    raise ValueError("unexpected shared Binding tensor")
                shared.update({rel.parts[3]: allocated})
            counts.update(links=1, repeated_allocation=allocated)
            continue
        observed.add(key)
        counts.update(inodes=1, unique_logical=st.st_size, allocated=allocated)
        names[label] += allocated
        if label == "Deliberation":
            additional[binding_area(rel)] += allocated
            if kind and rel.parts[3] not in ("checkpoints", "origin"):
                raise ValueError("unshared pinned tensor")
        if label == "Binding":
            areas[binding_area(rel)] += allocated
            if kind and rel.parts[3] != "checkpoints":
                raise ValueError("unshared origin or pin")
        if {"private", "protected"} & set(rel.parts) or path.is_symlink():
            continue
        if st.st_size > LARGE:
            by_size[st.st_size].append(path)
        if kind:
            tensors[kind].update(inodes=1, allocated=allocated)
            counts.update(tensor_files=1, tensor_allocation=allocated)
    duplicates = Counter()
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        groups = defaultdict(list)
        for p in paths:
            groups[sha(p)].append(p)
        for group in groups.values():
            duplicates.update(inodes_hashed=len(group), bytes_hashed=len(group) * size)
            if len(group) > 1:
                duplicates.update(
                    equal_sets=1, extra_inodes=len(group) - 1, extra_logical=size * (len(group) - 1)
                )
    return dict(
        totals=dict(counts),
        categories=dict(names),
        binding=dict(areas),
        shared_tensors=dict(shared),
        tensors=dict(tensors),
        large=dict(duplicates),
        **(dict(successor=dict(additional), linked=dict(linked)) if successor is not None else {}),
    )


def collect():
    home = artifact_home()
    with exclusive(run_path() / "run.lock"), exclusive(home / "compute.lock"):
        rows = entries()
        if any(not r["finish_utc"] for r in rows):
            raise PermissionError("settle open work first")
        directory = custody.folder()
        publications = audit_folder(directory)
        if policy.unfinished(directory):
            raise ValueError("pending checkpoint repair")
        footprint = inventory(home)
        measured = storage()
        allocation = policy.allocation(directory)
        if (
            entries() != rows
            or footprint["totals"]["allocated"] != measured["project_allocated_bytes"]
        ):
            raise ValueError("allocation or ledger changed")
        return sign(
            dict(
                version=NAME,
                ledger=budget(rows)["digest"],
                tail=rows[-1]["id"],
                lineage=pause.LINEAGE,
                publications=publications,
                allocation=allocation,
                large_threshold=LARGE,
                **footprint,
            )
        )


def verify(record, *, version=NAME):
    x = check(record)
    t = x["totals"]
    space = x["allocation"]
    d = x["large"]
    p = x["publications"]
    if (
        x["version"] != version
        or x["lineage"] != pause.LINEAGE
        or x["large_threshold"] != LARGE
        or t["paths"] != t["links"] + t["inodes"]
        or t["unique_logical"] > t["logical"]
        or t["allocated"] != sum(x["categories"].values())
        or sum(x["binding"].values()) != x["categories"]["Binding"]
        or x["shared_tensors"]["origins"] <= 0
        or ("pins" in x["shared_tensors"]) != p["pinned"]
        or sum(x["shared_tensors"].values()) > t["repeated_allocation"]
        or set(x["tensors"]) != {"model", "optimizer"}
        or sum(v["inodes"] for v in x["tensors"].values()) != t["tensor_files"]
        or any(v["inodes"] > v["paths"] for v in x["tensors"].values())
        or sum(v["allocated"] for v in x["tensors"].values()) != t["tensor_allocation"]
        or not 0 < t["tensor_allocation"] <= t["allocated"]
        or not 0 < d["inodes_hashed"] <= t["inodes"]
        or d["bytes_hashed"] <= d["inodes_hashed"] * LARGE
        or not 0 <= d.get("extra_inodes", 0) < d["inodes_hashed"]
        or any(
            type(v) is not int or v < 0
            for m in (
                t,
                x["categories"],
                d,
                x["binding"],
                x["shared_tensors"],
                *x["tensors"].values(),
            )
            for v in m.values()
        )
        or not p["serialization_pointer_tracks_publication"]
        or p["staging_entries"]
        or not 40783 < p["previous"] < p["durable"] <= 76369
        or space["physical_floor"] != 15 * 2**30
        or space["temporary"] != 2**31
        or not space["base"] == 41843545600 <= space["reserved_ceiling"] <= policy.MAXIMUM
        or t["allocated"]
        + sum(
            space[k]
            for k in (
                "active_growth",
                "production",
                "future_pin",
                "serialization",
                "temporary",
                "evidence",
            )
        )
        > space["reserved_ceiling"]
    ):
        raise ValueError("storage accounting mismatch")
    return x


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    data = collect() if args.private else development.publication(NAME)
    print(json.dumps(verify(data), sort_keys=True, indent=2, allow_nan=False))
