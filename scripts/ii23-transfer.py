"""Read-only checks for the closed II.3 screen. No training, new panels or gate changes."""

import os
import runpy
from dataclasses import replace
from pathlib import Path

from cahokia.runtime import ii22, ii23_screen as plan

HERE = Path(__file__).resolve().parent


def parent():
    source = plan.HOME/"runs/ii-reviews/ii23/290-prefix-ii-2h.json"
    audit = plan.read_json(plan.AUDIT)
    prior = plan.read_json(source)
    if (ii22.sha(source) != audit["receipts"]["290"]["sha256"] or not prior["verified"]
            or any(prior[k] != v for k, v in audit["ii-2h"]["identity"].items())):
        raise ValueError("unmatched parent prefix receipt")
    return prior["result"]


def measure():
    with plan.session("transfer") as (record, check):
        from cahokia.compute.decimal import DecimalEngine
        from cahokia.eval import ii23_pairs, ii_readout_panel as panel, ii_serialization as serial
        from cahokia.eval.ii import generate
        from cahokia.eval.ii22_review import controls
        from cahokia.eval.ii_readout import score
        from cahokia.training import ii23 as runtime
        from cahokia.training.ii import state_digest

        runner = runpy.run_path(str(HERE/"ii23-screen.py"))
        spec = plan.read_json(plan.ROOT/"qualify.json")["policy"]
        if dict(record["policy"], revision=spec["revision"]) != spec:
            raise ValueError("changed protocol")
        approval = ii22.sha(plan.ROOT/"operator.json")
        _, end = plan.admission("review", spec, approval)
        final = plan.receipt("review", plan.REVIEW, spec)
        if final["generation"] != end["generation"] or final["approval"] != approval:
            raise ValueError("missing paired primary review")
        base, tok, _, _, verify = runner["restore_base"](record, check)
        adapter, opt = runtime.initialize()
        runner["restore"](adapter, opt, spec, approval, end)
        engine = DecimalEngine()
        model = runtime.Readout(base, adapter)
        identity, trials = panel.panel(tok, check)
        trials = [t for t in trials if t.group in panel.PRIMARY]
        old = parent()
        if identity != panel.FROZEN or len(trials) != 96 or len(old) != 96:
            raise ValueError("unrecognized transfer sample")
        record.update(approval=approval, generation=end["generation"], panel=identity)
        rows = []
        for t, prior in zip(trials, old, strict=True):
            if (t.root, t.group) != (prior["root"], prior["group"]):
                raise ValueError("unpaired autonomous case")
            c = t.case
            panel.verified(engine, c)
            for d in ((1, 2, 3) if t.root%2 == 0 else (3, 2, 1)):
                out = generate(model, tok, engine, c.text, c.clock, d)
                run = out["execution"]
                good = bool(run and run["status"] == "ok" and str(run["value"]) == c.answer)
                exact = out["stop"] == "turn" and out["answer"] == c.answer
                item = dict(root=t.root, group=t.group, depth=d, call=out["program"] is not None,
                            correct=good, exact=exact, joint=good and exact, seconds=out["seconds"],
                            canonical=out["program"] == c.program, turn=out["stop"] == "turn")
                if d == 2 and any(prior["ordinary"][k] != item[k] for k in ("call", "correct")):
                    raise ArithmeticError("pre-return behavior mismatch")
                rows.append(item)
                check()
        record["ordinary"] = rows
        print("autonomous", len(rows), flush=True)
        record["contrasts"] = controls(model, tok, engine, check)
        if not all(r["passed"] for r in record["contrasts"]["cache"]):
            raise ArithmeticError("cache failure")
        print("controls", len(record["contrasts"]["rows"]), flush=True)

        # Replay one consumed sixteen-presentation batch per quartile for scoring only.
        # These are in-sample fits, never transfer or autonomous examples.
        blocked, _ = serial.exclusions(tok, check)
        examples = []
        for i in (0, 170, 341, 511):
            batch, _ = ii23_pairs.pairs(i, tok, blocked)
            for j, row in enumerate(batch):
                c, foil = row.case, batch[j ^ 1].case
                result = serial.verified(engine, c)
                alternate = serial.verified(engine, foil)
                if (row.neutral != batch[j ^ 1].neutral or c.clock != foil.clock
                        or result.features()[32:] != alternate.features()[32:]):
                    raise ValueError("uncontrolled training pair")
                case = replace(c, text=row.neutral)
                samples = {k:score(model, tok, case, foil, 2, x.features())
                           for k, x in (("native", result), ("swapped", alternate))}
                examples.append(dict(step=i+1, pair=j//2, kind=ii23_pairs.KINDS[j//2],
                                     **samples))
                check()
        record["seen"] = examples
        if state_digest(adapter, opt) != end["generation"]["digest"]:
            raise ArithmeticError("readout state changed")
        verify()


if __name__ == "__main__":
    os.umask(0o077)
    measure()
