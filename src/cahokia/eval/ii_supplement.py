"""Supplemental Standard observations only. No selection or changes to training."""

import hashlib
import json
import math
from dataclasses import replace

from cahokia.campaign import artifact_home
from cahokia.compute.integers import strict_literals
from cahokia.data.events import event
from cahokia.eval import confirmation, ii_crossed, ii_probes, ii_transfer, temporal
from cahokia.eval.ii_diagnostics import autonomous, forced_answer, result_probes, sequence_nll
from cahokia.eval.ii_places import transfer
from cahokia.eval.ii_supervision import shorter

PANEL = "dbde00d28240514240459a5ae1ff536981540b2d445ccf4fc265f29d4063fa12"
HISTORY = "be5d0d41c943c2750ac82cb2e4639d3fa178f8b867eb10e9c268c0e63374dfeb"
AUDIT = "539a8cf47abc42ee9151b069d1ea6a66fadc5e6b565961bbc2977876dbfb8cc3"


def repositories(model, state, check):
    from cahokia.eval.language import language_documents, score_documents

    raw = (artifact_home()/"runs/review-48h/exposure.json").read_bytes()
    audit = json.loads(raw)
    root, meta = confirmation.frozen_panel()
    docs = language_documents(root)
    if (hashlib.sha256(raw).hexdigest() != AUDIT or audit["corpus_prefix"] != state["dataset_prefix_sha256"]
            or audit["confirmation_manifest_sha256"] != confirmation.CONFIRMATION
            or state["tokenizer_sha256"] != meta["tokenizer_sha256"]
            or audit["confirmation_repository_overlap"] or audit["original_repository_overlap"]
            or any(v for counts in audit["domains"].values() for k, v in counts.items()
                   if k.endswith(("_exact", "_near")))
            or len({d["repo"] for d in meta["documents"]}) != 64 or len(docs) != 64):
        raise ValueError("unverified repository holdout")
    results = []
    for doc, row in zip(docs, score_documents(model, root, context=1024, depth=2,
                                               documents=docs, check_loss=True), strict=True):
        error = abs(row["loss_nats"] - row["reference_loss_nats"])/row["targets"]
        if not math.isfinite(error) or error > 1e-4:
            raise ArithmeticError("independent code loss mismatch")
        results.append(dict(row, document_id=doc.source_cursor))
        check()
    return results


def generation_cases(actions):
    for i in range(32):
        c = event("development", i)
        yield "original/"+c.family, c
    for variants in ii_transfer.scenarios():
        for label, c in variants.items():
            yield "transfer/"+c.family+"/"+label, c
    for scenario in temporal.scenarios():
        for label, c in scenario.variants.items():
            yield "temporal/"+c.family+("/missing" if label == "missing" else "/present"), c
    for (_, family, _, _), group in ii_crossed.crossed():
        for c in group:
            yield "crossed/"+family, c
    for label, cases in (("rotated", ii_crossed.rotations()), ("binding", ii_probes.bindings())):
        for _, c in cases:
            yield label+("/compute" if c.program else "/read"), c
    for (_, _, clock), pair in actions:
        for c in pair:
            yield f"action/{clock}/"+("compute" if c.program else "read"), c


def observation(model, tokenizer, engine, case):
    from cahokia.eval.ii_diagnostics import compare_program

    stats, generated = autonomous(model, tokenizer, engine, case, 2)
    tape, execution = generated["program"], generated["execution"]
    ok, correct, relation = False, False, "none"
    if tape is not None:
        if execution["status"] != "unavailable":
            xs = strict_literals(case.text)
            observed = engine.run(tape, xs)
            if vars(observed) != execution:
                raise ValueError("execution changed on independent replay")
            ok = observed.status == "ok"
            correct = bool(case.program) and ok and str(observed.value) == case.answer
            if correct:
                ref = ii_crossed.checked(case, engine)
                if tape == case.program:
                    relation = "canonical"
                elif case.family == "chain" and case.program[-1][0] == 6 and tape == shorter(len(xs)):
                    relation = "shorter_min"
                else:
                    trial = compare_program(case, tape, observed, ref, engine)
                    relation = "finite_only" if trial["consistent_alternative"] else "counterexample"
    return dict(required=stats["required"], called=stats["called"], terminated=stats["terminated"],
                exact=stats["exact"], ok=ok, correct=correct, relation=relation,
                probability=stats["marker_p"], margin=stats["marker_margin"])


def readout_pairs(values):
    for name, _, pair in ii_probes.numbers():
        yield "numbers/"+name, pair
    for (name, _), pair in transfer():
        yield "places/"+name, pair
    for (name, _), group in ii_crossed.contrasts():
        if group[0].answer != group[1].answer:
            yield "contrast/"+name, group[:2]
    for (name, _), pair in values:
        yield "support/"+name, pair


def readout(model, tokenizer, engine, case, result, foil=None):
    info, (text, stop) = forced_answer(model, tokenizer, case, 2, result)
    metrics = ii_probes.digits(text, case.answer)
    reference = case.answer.lstrip("-")
    actual = text.lstrip("-") if metrics["integer"] else ""
    magnitude = actual == reference
    success = info["exact"]
    if success != (stop == "turn" and text == case.answer):
        raise ArithmeticError("inconsistent termination")
    row = dict(**metrics, exact=success, magnitude=magnitude, nll=info["nll"], tokens=info["targets"],
               terminated=stop=="turn", empty=not text, short=stop=="turn" and len(actual)<len(reference),
               places=[int(j < len(actual) and digit == actual[-1-j]) for j, digit in enumerate(reversed(reference))])
    if foil is not None and foil.answer != case.answer:
        loss, _ = sequence_nll(model, tokenizer, replace(case, answer=foil.answer), 2, result)
        row["margin"] = loss-info["nll"]
    return row


def reader_change(model, state):
    """Compare new columns to their exact Metal initialization rather than the obsolete bits."""
    import mlx.core as mx
    from cahokia.runtime import ii_migration, ii_refinement

    if "representation" not in state:
        return None
    record = json.loads(ii_refinement.record_path(state["sources"]).read_bytes())
    before = mx.random.normal((768, ii_migration.COLUMNS), key=mx.random.key(ii_migration.SEED))
    mx.eval(before)
    sha = hashlib.sha256(memoryview(mx.contiguous(before))).hexdigest()
    if sha != record["migration"]["after"]["columns"]["model/reader.weight"]:
        raise ValueError("numerical initialization was not reproduced")
    delta = model.reader.weight[:, :ii_migration.COLUMNS]-before
    return dict(start_sha256=sha, initial_l2=mx.linalg.norm(before.reshape(-1)).item(),
                displacement_l2=mx.linalg.norm(delta.reshape(-1)).item(),
                by_column=mx.sqrt(mx.sum(delta*delta, axis=0)).tolist())


def measure(model, tokenizer, engine, state, check, support):
    """No stateful caches shared by any two requests. Private observations never enter the evidence tree."""
    summary, actions, values = support
    if summary["panel_sha256"] != PANEL or summary["history_sha256"] != HISTORY:
        raise ValueError("supplementary development inputs or training prefix changed")
    ii_crossed.identity(tokenizer, engine)
    ii_probes.frozen(tokenizer, engine)
    ii_transfer.identity(tokenizer, engine)
    temporal.identity(tokenizer, engine)
    code = repositories(model, state, check)
    decisions, numbers = [], []
    for label, case in generation_cases(actions):
        decisions.append(dict(cell=label, **observation(model, tokenizer, engine, case)))
        check()
    for label, pair in readout_pairs(values):
        outputs = [ii_crossed.checked(c, engine) for c in pair]
        for side, c in enumerate(pair):
            reference = outputs[side]
            swap = replace(reference, value=outputs[1-side].value)
            if swap.features()[32:] != reference.features()[32:]:
                raise ValueError("nonvalue feature changed")
            for name, result in (("natural", reference), ("swap", swap)):
                metrics = readout(model, tokenizer, engine, c, result, pair[1-side])
                numbers.append(dict(cell=label+"/"+name, **metrics))
            check()
    for c in result_probes():
        results = readout(model, tokenizer, engine, c, ii_crossed.checked(c, engine))
        numbers.append(dict(cell="signed", **results))
        check()
    for (_, family, _, _), group in ii_crossed.crossed():
        if family == "add":
            for c in group:
                results = readout(model, tokenizer, engine, c, ii_crossed.checked(c, engine))
                numbers.append(dict(cell="crossed", **results))
                check()
    return dict(depth=2, summary=summary, decisions=decisions, numbers=numbers, repositories=code,
                reader_change=reader_change(model, state),
                confirmation=confirmation.CONFIRMATION, audit=AUDIT)
