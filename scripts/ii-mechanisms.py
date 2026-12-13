"""Inspect real retained weights and regenerate their supervised events, without MLX."""

import json
import runpy
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.program import ProgramEngine
from cahokia.data.tokenizer import load_tokenizer
from cahokia.data.events import event
from cahokia.eval import ii_crossed, temporal
from cahokia.eval.ii_exposure import replay
from cahokia.eval.ii_supervision import Audit, swapped
from cahokia.runtime.report import GENERATION


def review_swaps(home, ledger, engine):
    read = runpy.run_path(str(Path(__file__).with_name("ii-compare.py")))["receipt"]
    rows, identity = read(home, ledger, 198, "broad-24h", True)
    older, _ = read(home, ledger, 199, "first-2m", True)
    observed = {}
    for review in (older, rows):
        standard, = [r["recurrence"] for r in review if r.get("recurrence", {}).get("depth") == 2]
        observed[review[0]["update"]] = [p["result_rms"] for p in standard["passes"]]
    changes = {i: (negative, n) for i, negative, n in swapped(engine)}
    results = {}
    for row in rows:
        if "diagnostics" not in row:
            continue
        cases = row["diagnostics"]["cases"]
        indices = {i for i, case in enumerate(cases) if "alternative_result" in case.get("forced", {})}
        if indices != changes.keys():
            raise ValueError("unexpected alternative probes")
        groups = {}
        for i, (opposite, n) in changes.items():
            item = cases[i]["forced"]
            original, changed = item["canonical"], item["alternative_result"]
            if original["targets"] != changed["targets"]:
                raise ValueError("target encoding changed")
            values = groups.setdefault("sign_change" if opposite else "same_sign", Counter())
            values.update(n=1, bits=n, changed=int(changed["changed"]), exact=int(changed["exact"]),
                          nll_delta=changed["nll"]-original["nll"])
        results[row["diagnostics"]["depth"]] = groups
    if set(results) != {1, 2, 3}:
        raise ValueError("missing depth")
    return dict(review=identity, depths=results, bit_changes=Counter(n for _, n in changes.values())), observed


def main():
    home = artifact_home()
    engine = ProgramEngine()
    tokenizer = load_tokenizer(home / "data/broad-v1/tokenizer.json")
    inspect = runpy.run_path(str(Path(__file__).with_name("ii-state.py")))["inspect"]
    collect = runpy.run_path(str(Path(__file__).with_name("ii-evidence.py")))["collect"]
    pins = home / "milestones/cahokia-ii"
    root = home / "checkpoints/managed-cahokia-ii"
    latest = (root/"latest").read_text().strip()
    if not GENERATION.fullmatch(latest):
        raise ValueError("bad pointer")
    snapshots, weights = {}, {}
    for path in (root/latest, pins/"first-2m", pins/"broad-24h"):
        state, tensors = inspect(path, None)
        snapshots[state["update"]] = state
        weights[state["update"]] = tensors
    if latest != (root/"latest").read_text().strip() or int(latest[1:13]) != max(snapshots):
        raise ValueError("rotation during inspection, retry")
    with closing(sqlite3.connect(f"{(home / 'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
        rows, info = collect(max(snapshots), ledger, True)
        swaps, observed = review_swaps(home, ledger, engine)
    writes = {(s["update"], s["digest"]) for s in info["saves"]}
    if not all((k, s["state_digest"]) in writes for k, s in snapshots.items()):
        raise ValueError("missing durable training receipt")
    audit = Audit(tokenizer, engine)
    replay(rows, snapshots, tokenizer, engine, observe=audit)
    geometry = runpy.run_path(str(Path(__file__).with_name("ii-reader.py")))
    support = audit.streams["opening"].canonical+audit.streams["fresh"].canonical
    probes = [event("development", i) for i in range(16)]
    reference = [ii_crossed.checked(c, engine).features() for c in probes if c.program]
    report = dict(through=max(snapshots), checkpoints=snapshots, supervision=audit.report(), alternatives=swaps,
                  panel=ii_crossed.identity(tokenizer, engine), temporal=temporal.identity(tokenizer, engine),
                  geometry=geometry["inspect_weights"](weights, support, reference, observed))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
