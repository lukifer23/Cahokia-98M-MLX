"""One-use, read-only Standard binding supplement on the reviewed foundation pin."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from cahokia.campaign import compute_session
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import admit_time, exclusive, require_completed
from cahokia.iii.admission import (
    active_state,
    item,
    qualification_receipt,
    run_path,
    stored_review,
)
from cahokia.iii.artifacts import check, read_json, root, sha, sign, space, write_json
from cahokia.iii.batch import operands
from cahokia.iii.config import Config, TURN, fingerprint
from cahokia.iii.corpus import Corpus, preparation
from cahokia.iii.custody import USE
from cahokia.iii.device import activate, check_memory
from cahokia.iii.execution import support
from cahokia.iii.limits import Limits
from cahokia.iii.manager import verify_chain
from cahokia.iii.protocol import ROOTS, TOKENS, gates, intervals
from cahokia.iii.provenance import binding, clean_revision, lineage, validate_run
from cahokia.iii.scoring import VALID, writer_counts
from cahokia.iii.snapshots import digests, head, inspect, restore
from cahokia.iii.state import verify_boundary
from cahokia.iii.tokenizer import answer_ids, load

from .__main__ import cue, manifest
from .binding import CONDITIONS, VERSION, panel
from .scoring import measure, paired_change

PANEL = "549b35763183997aa7aafa6c24f90e7fe783792259cda916389ff440b831df73"
SECONDS = 600
PHASE = "iii-binding"


def validate_panel(scope):
    if (
        scope["protocol"] != VERSION
        or scope["panel"] != PANEL
        or scope["roots"] != 64
        or scope["scenarios"] != 320
        or scope["presentations"] != 5120
        or TOKENS != 16
    ):
        raise ValueError("unexpected binding scope")


def proposal(home):
    revision = clean_revision()
    budget = admit_time("binding", SECONDS)
    space(64 * 1024**2)
    cfg = Config.load()
    run = validate_run(cfg, read_json(home / "lineage.json"))
    status = read_json(home / "status.json")
    if (home / USE).exists() or status["state"] != "complete":
        raise PermissionError("closed or unsettled campaign")
    qualification_receipt(run)
    state = active_state(cfg, run)
    inspect(home / "pins" / "foundation-band", cfg, run, expected=state["identity"])
    parent = binding(run, state)
    review = stored_review(run, status["result"])
    if (
        parent["stage"] != 0
        or any(review["binding"][k] != v for k, v in parent.items())
        or not gates(review, 0)["passed"]
    ):
        raise PermissionError("need a passing foundation science review of the pinned head")
    data = Corpus(root("data", run["data_name"]), run["data"])
    if lineage(cfg, run["data_name"], data, run["targets"]) != run:
        raise ValueError("changed data lineage")
    scope = manifest(cfg, data.tokenizer, DecimalEngine())
    validate_panel(scope)
    plan = sign(
        dict(
            phase=PHASE,
            seconds=SECONDS,
            depth=2,
            tokens=TOKENS,
            scope=scope,
            budget=budget,
            revision=revision,
            science=review["identity"],
            preparation=preparation(run["data_name"], data),
            parent=parent,
            tensors=state["tensors"],
            next_probe=fingerprint(state["next"]),
            scripts={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        )
    )
    return plan, cfg, run, data


def check_scope(report):
    rows = check(report)["records"]
    if (
        report["protocol"] != VERSION
        or len(rows) != ROOTS * len(CONDITIONS)
        or fingerprint([[r["condition"], r["scenario"]] for r in rows]) != PANEL
    ):
        raise ValueError("binding protocol or ordered roots changed")
    for i, row in enumerate(rows):
        if row["index"] != i // len(CONDITIONS) or len(row["observations"]) != 16:
            raise ValueError("incomplete binding root")
        scores = row["scores"]
        for mode in ("marker", "autonomous", "verified", "direct"):
            s = scores[mode]
            if s["n"] != 4 or not 0 <= s["exact"] <= 4:
                raise ValueError("wrong condition denominator")
            if mode in ("marker", "autonomous") and not (
                s.get("invoked", 0) == (4 if mode == "marker" else s["calls"])
                and s["forward"] == s["reverse"] == 2
                and s["forward_supported"] + s["reverse_supported"] == s["supported"]
                and 0
                <= s["supported_exact"]
                <= s["supported"]
                <= s["value"]
                <= s["valid"]
                <= s.get("invoked", 0)
                and s["all_four_supported"] == int(s["supported"] == 4)
            ):
                raise ValueError("inconsistent program evidence")


def evaluate(home, plan, cfg, run, data, row, limits):
    limits.check()
    device = activate()
    from cahokia.iii.model import CahokiaIII
    from cahokia.iii.training import Stepper, new_optimizer

    def guard():
        return check_memory(limits, 10.0)

    engine = DecimalEngine()
    model = CahokiaIII(cfg)
    opt = new_optimizer(model)
    state = restore(
        head(home / "checkpoints"), cfg, run, model, opt, plan["parent"]["checkpoint"]
    )
    verify_chain(home, state, run)
    progress = verify_boundary(cfg, run, state)
    guard()
    probe = Stepper(model, opt).probe(data, engine, progress, run["targets"])
    if probe != state["next"] or fingerprint(probe) != plan["next_probe"]:
        raise ArithmeticError("next update witness changed")
    model.eval()
    start = monotonic()
    report = measure(
        model,
        data.tokenizer,
        engine,
        guard=guard,
        binding=dict(plan["parent"], decision=plan["identity"], ledger=row),
    )
    elapsed = monotonic() - start
    check_scope(report)
    if digests(model, opt) != plan["tensors"] or clean_revision() != plan["revision"]:
        raise ArithmeticError("source or trained state changed")
    return report, dict(
        device=device,
        memory=guard(),
        probe=fingerprint(probe),
        tensors=state["tensors"],
        measurement_seconds=elapsed,
    )


def run_once(home, directory, approved, plan, cfg, run, data):
    check(plan, approved)
    check(read_json(item(directory / "plans", approved)), approved)
    # One immutable ticket per pin, even on a failed attempt or a fresh ledger tail.
    write_json(directory / "spent.json", sign(dict(decision=approved)))
    limits = Limits(monotonic() + SECONDS)
    receipt = {}
    with compute_session(PHASE, receipt=receipt) as room:
        row = receipt["ledger_row_id"]
        if row != plan["budget"]["tail"] + 1 or room < SECONDS:
            raise RuntimeError("ledger moved during admission")
        report, proof = evaluate(home, plan, cfg, run, data, row, limits)
        write_json(item(directory / "reports", report["identity"]), report)
        limits.check(margin=2)
    charge = require_completed(row, PHASE)
    if charge["seconds"] > SECONDS:
        raise RuntimeError("binding window exceeded")
    outcome = sign(dict(decision=approved, ledger=charge, result=report["identity"], **proof))
    write_json(directory / "complete.json", outcome)
    return outcome


def terminated(tok, number):
    """Offline comparison to the recorded token digest, including the stop reason."""
    ids = answer_ids(tok, str(number))
    return fingerprint([ids[:-1], "turn", TURN])


def replay(report):
    """Rebuild the panel and check all actual calls. Never load a model or decode."""
    cfg = Config.load()
    run = validate_run(cfg, read_json(run_path() / "lineage.json"))
    path = root("data", run["data_name"]) / "tokenizer.json"
    if run["identity"] != report["binding"]["run"] or sha(path) != run["tokenizer"]:
        raise ValueError("wrong replay lineage")
    tok, engine = load(path), DecimalEngine()
    return replay_presentations(cfg, tok, engine, report)


def replay_presentations(cfg, tok, engine, report, *, guard=None):
    """Replay only after the caller has verified the report against its lineage."""
    check_scope(report)
    counts = {name: Counter() for name in CONDITIONS}
    for (name, plan), row in zip(panel(cfg, tok, engine), report["records"], strict=True):
        if guard is not None:
            guard()
        if (name, plan.identity) != (row["condition"], row["scenario"]):
            raise ValueError("binding inputs changed")
        c = counts[name]
        calls = {}
        for (i, mode, _), obs in zip(plan.requests, row["observations"], strict=True):
            e = plan.events[i]
            if (
                (i, mode, e.member, e.required)
                != (obs["index"], obs["condition"], obs["member"], obs["required"])
                or (obs["output"] == terminated(tok, e.answer)) != obs["exact"]
                or (obs["program"] is not None) != (mode == "marker" or obs["called"])
            ):
                raise ValueError("presentation or answer mismatch")
            calls[i, mode] = obs
            if mode == "autonomous":
                c["cue_agreement"] += cue(e.text) == obs["called"]
            if obs["program"] is None:
                continue
            tape = tuple(map(tuple, obs["program"]))
            inputs = operands(e)
            result = engine.run(tape, inputs)
            correct = e.required and result.status == "ok" and str(result.value) == e.answer
            kind = support(engine, e.program, tape, inputs) if correct else None
            if (
                fingerprint(tape) != obs["tape"]
                or result.status != obs["status"]
                or correct != obs["computed"]
                or kind != obs["equivalent"]
                or (kind in VALID) != obs["robust"]
                or (e.required and writer_counts(e.program, tape) != obs["writer"])
            ):
                raise ValueError("execution replay disagrees")
            c["replayed"] += 1
            if mode == "marker":
                echoed = result.status == "ok" and obs["output"] == terminated(
                    tok, result.value
                )
                c["echoed"] += echoed
                c["echoed_wrong_value"] += echoed and not correct
                c["wrong_value"] += result.status == "ok" and not correct
                if len(tape) == 1 and tape[0][0] == 3:
                    _, a, b = tape[0]
                    c[f"sub/{a+1}/{b+1}"] += 1
        for i in (1, 5):
            c["unchanged_on_reversal"] += (
                calls[i, "marker"]["tape"] == calls[i + 2, "marker"]["tape"]
            )
        c["all_clean"] += row["scores"]["direct"]["clean"] == 4
        c["duplicate_roots"] += row["scores"]["marker"].get("duplicate", 0) > 0
    return counts


def summarize(report):
    check_scope(report)
    audit = replay(report)
    reference = report["records"][:: len(CONDITIONS)]
    result = {}
    for j, condition in enumerate(CONDITIONS):
        rows = report["records"][j :: len(CONDITIONS)]
        cells = {}
        for mode in ("autonomous", "marker", "verified", "direct"):
            total = Counter()
            for row in rows:
                total.update(row["scores"][mode])
            if "mean_margin" in total:
                total["mean_margin"] /= ROOTS
                total["mean_call_probability"] = total.pop("p_call_sum") / total["n"]
            if mode in ("autonomous", "marker"):
                gaps = [
                    (s["forward_supported"] - s["reverse_supported"]) / 2
                    for s in (r["scores"][mode] for r in rows)
                ]
                total["forward_minus_reverse"] = intervals(
                    gaps, f"{VERSION}/{condition}/{mode}/gap"
                )
            cells[mode] = dict(total)
        if cells["marker"].get("binary") == 4 * ROOTS:
            audit[condition]["duplicate_rate"] = intervals(
                [r["scores"]["marker"]["duplicate"] / 4 for r in rows],
                f"{VERSION}/{condition}/marker/duplicate",
            )
        cells["replay"] = dict(audit[condition])
        if j:
            paired = {}
            for mode, field in (
                ("direct", "clean"),
                ("marker", "supported"),
                ("autonomous", "supported_exact"),
                ("verified", "exact"),
            ):
                x, y = ([r["scores"][mode] for r in group] for group in (reference, rows))
                _, paired[mode] = paired_change(x, y, condition, mode, field)
            cells["change_from_familiar"] = paired
        result[condition] = cells
    return result


def results(directory):
    outcome = check(read_json(directory / "complete.json"))
    digest = outcome["decision"]
    if check(read_json(directory / "spent.json"))["decision"] != digest:
        raise ValueError("wrong binding approval")
    plan = check(read_json(item(directory / "plans", digest)), digest)
    validate_panel(plan["scope"])
    report = check(read_json(item(directory / "reports", outcome["result"])), outcome["result"])
    row = plan["budget"]["tail"] + 1
    if (
        (plan["phase"], plan["seconds"], plan["depth"], plan["tokens"])
        != (PHASE, SECONDS, 2, TOKENS)
        or require_completed(row, PHASE) != outcome["ledger"]
        or outcome["ledger"]["seconds"] > plan["seconds"]
        or outcome["tensors"] != plan["tensors"]
        or outcome["probe"] != plan["next_probe"]
        or report["binding"] != dict(plan["parent"], decision=digest, ledger=row)
    ):
        raise ValueError("uncommitted binding report")
    return dict(outcome=outcome, conditions=summarize(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("propose")
    commands.add_parser("run").add_argument("--approve", required=True)
    commands.add_parser("results")
    args = parser.parse_args()
    home = run_path()
    directory = home / "supplements" / VERSION / "foundation-band"
    if directory.resolve() != directory:
        raise ValueError("redirected supplement")
    with exclusive(home / "run.lock"):
        if args.command == "results":
            result = results(directory)
        elif (directory / "spent.json").exists():
            raise PermissionError("binding decision already spent")
        elif args.command == "propose":
            result, *_ = proposal(home)
            dest = item(directory / "plans", result["identity"])
            if dest.exists():
                check(read_json(dest), result["identity"])
            else:
                write_json(dest, result)
        else:
            result = run_once(home, directory, args.approve, *proposal(home))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
