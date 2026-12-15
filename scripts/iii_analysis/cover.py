"""Read only the three inactive auxiliary groups before the first cover rotates."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import sqrt
import struct

from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import read_json, check, write_json, sign
from cahokia.iii.config import partition
from cahokia.iii.manager import receipts
from scripts.iii_pair.window import directory, decision
from scripts.iii_pair.exposure import BASE, ARMS


def fields(folder, file):
    values = {}
    with (folder / (file + ".safetensors")).open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if size > 2**20:
            raise ValueError("invalid header size")
        for key, item in json.loads(handle.read(size)).items():
            name = key.removeprefix("states.2.")
            if name.split(".")[0] not in ("reader", "writer", "bridge"):
                continue
            if item["dtype"] != "F32" or (file == "optimizer" and name == key):
                raise ValueError("unexpected auxiliary storage")
            a, b = item["data_offsets"]
            handle.seek(size + 8 + a)
            data = handle.read(b - a)
            if len(data) != b - a:
                raise ValueError("truncated auxiliary storage")
            values[name] = memoryview(data).cast("f")
    return values


def movement(parent, cover, lr):
    before, after = [fields(p, "model") for p in (parent, cover)]
    moments = fields(parent, "optimizer")
    totals = {k: Counter() for k in ("reader", "writer", "bridge")}
    parts = {}
    for name, x in before.items():
        if partition(name) != "auxiliary":
            raise ValueError("different optimizer semantics")
        group = name.split(".")[0]
        y = after[name]
        m, v = moments[name + ".m"], moments[name + ".v"]
        parts[name] = [sha256(t).hexdigest() for t in (x, y, m, v)]
        norm = delta = residual = 0.0
        for a, b, mu, var in zip(x, y, m, v, strict=True):
            norm += a * a
            delta += (b - a) ** 2
            residual += (b - a + lr * 0.9 * mu / (sqrt(0.95 * var) + 1e-8)) ** 2
        totals[group].update(n=len(x), norm2=norm, delta2=delta, residual2=residual)
    if sum(v["n"] for v in totals.values()) != 678656:
        raise ValueError("incomplete auxiliary inventory")
    return dict(
        components={
            k: dict(
                n=v["n"],
                movement=sqrt(v["delta2"]),
                relative=sqrt(v["delta2"] / v["norm2"]),
                residual_rms=sqrt(v["residual2"] / v["n"]),
            )
            for k, v in totals.items()
        },
        slices=parts,
    )


def capture(arm):
    home = directory() / arm
    parent = run_path() / "pins" / "foundation-band"
    (cover,) = list((home / "checkpoints").glob(f"u{BASE+1:012d}-*"))
    state = check(read_json(cover / "state.json"))
    publication = check(read_json(home / "publications" / (cover.name + ".json")))
    plan = decision(state["ledger"])
    row = next(receipts(home / "steps" / f'{state["ledger"]}.jsonl'))
    if (
        state["parent"] != check(read_json(parent / "state.json"))["identity"]
        or state["identity"] != publication["state"]
        or state["chain"] != row["identity"]
        or state["decision"] != plan["identity"]
        or state["lineage"] != plan["run"]
        or plan["job"] != arm
        or row["update"] != BASE + 1
        or row["stream"] != "text"
        or any(row["gradient_groups"][k] != 0 for k in ("reader", "writer", "bridge"))
    ):
        raise ValueError("not the intended inactive step")
    result = sign(
        dict(
            parent=state["parent"],
            cover=state["identity"],
            tensors=state["tensors"],
            step=row["identity"],
            data=movement(parent, cover, state["rates"][2]),
        )
    )
    dest = home / "first-movement.json"
    if dest.exists():
        check(read_json(dest), result["identity"])
    else:
        write_json(dest, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    record = capture(parser.parse_args().arm)
    print(
        json.dumps(dict(identity=record["identity"], components=record["data"]["components"]))
    )
