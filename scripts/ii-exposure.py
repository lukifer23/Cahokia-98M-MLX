"""Snapshot actual retained II checkpoints or reproduce prospective support. CPU only."""

import argparse
import json
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.program import ProgramEngine
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.ii_exposure import prospective, replay
from cahokia.eval.ii_probes import frozen
from cahokia.eval.ii_transfer import identity
from cahokia.runtime.ii_health import describe
from cahokia.runtime.ii_transition import UPDATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prospective", action="store_true")
    args = parser.parse_args()
    home = artifact_home()
    tokenizer = load_tokenizer(home / "data/broad-v1/tokenizer.json")
    engine = ProgramEngine()
    report = {"transfer": identity(tokenizer, engine), "exploratory": frozen(tokenizer, engine)}
    if args.prospective:
        report["prospective"] = prospective(tokenizer, engine)
    else:
        state = runpy.run_path(str(Path(__file__).with_name("ii-state.py")))
        collect = runpy.run_path(str(Path(__file__).with_name("ii-evidence.py")))["collect"]
        pins = home / "milestones/cahokia-ii"
        snapshots = [state["inspect"](p, None)[0] for p in sorted(pins.iterdir()) if p.is_dir()]
        snapshots += state["rolling_snapshot"](home / "checkpoints/managed-cahokia-ii", None)
        saved = {s["update"]: s for s in snapshots}
        with closing(sqlite3.connect(f"{(home / 'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
            rows, info = collect(max(saved), ledger, True)
        saves = {(s["update"], s["digest"]) for s in info["saves"]}
        if not all((s["update"], s["state_digest"]) in saves for s in snapshots):
            raise ValueError("missing training receipt")
        report.update(sha256=info["sha256"], actual=replay(rows, saved, tokenizer, engine))
        for phase, subset in (("before", rows[:UPDATE]), ("since", rows[UPDATE:])):
            report[phase] = {}
            for stream in ("text", "events", "mastery"):
                group = [r for r in subset if r["stream"] == stream]
                if group:
                    timing = {k: sum(r[k] for r in group) for k in ("update_seconds", "optimizer_seconds",
                              "gradient_norm_seconds", "data_seconds", "forward_backward_seconds")}
                    report[phase][stream] = dict(**describe(group), **timing)
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
