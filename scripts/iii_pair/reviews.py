"""Frozen panel scopes, with first-pass evidence collected outside the training path."""

from math import isfinite

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.program import decode
from cahokia.iii.artifacts import check, sign
from cahokia.iii.config import CALL, OPS, ADDRESSES, fingerprint
from cahokia.iii.protocol import Review, scope, verify_scope
from cahokia.iii.tokenizer import prompt_ids
from scripts.iii_foundation.binding import panel
from scripts.iii_foundation.diagnostic import PANEL, check_scope
from scripts.iii_foundation.readout import pairs, measure_echo
from scripts.iii_foundation.scoring import measure


def scope_for(job, cfg, corpus):
    if job == "practice":
        from scripts.iii_analysis.practice import scope as practice_scope

        return practice_scope()
    if job == "geometry":
        from scripts.iii_analysis.geometry import scope as transfer_scope

        return transfer_scope(cfg, corpus.tokenizer, DecimalEngine())
    if job == "pointer":
        from scripts.iii_analysis.pointer import scope as tangent
        from .window import outcome

        return dict(
            tangent(cfg, corpus.tokenizer, DecimalEngine()),
            comparison=outcome("compare")["result"],
        )
    if job in ("audit", "compare"):
        from scripts.iii_analysis.study import scope_for as analysis_scope

        return analysis_scope(job)
    if job == "context":
        from scripts.iii_analysis.context import scope as contexts
        from .window import outcome

        return dict(
            contexts(cfg, corpus.tokenizer, DecimalEngine()),
            neutral=outcome("confidence")["result"],
        )
    if job.startswith("science-"):
        return scope(cfg, corpus, Review())
    if job.startswith("binding-"):
        return dict(panel=PANEL, roots=64, presentations=5120, depth=2, margins=256)
    if job == "depth":
        return [scope(cfg, corpus, Review(roots=16, depth=d)) for d in (1, 2, 3)]
    if job in ("echo", "confidence"):
        from .window import outcome

        plans = [p.identity for p, _, _ in pairs(cfg, corpus.tokenizer, DecimalEngine())]
        return dict(
            panel=fingerprint(plans),
            protocol="iii-echo-position-v1",
            roots=64,
            presentations=128,
            depth=2,
            margin_panel=PANEL,
            margins=256,
            compare_to=outcome("echo")["result"] if job == "confidence" else None,
        )
    return None


def margins(model, tok, engine, guard):
    """Read logits on the same cached marker, without changing or executing a new policy."""
    import mlx.core as mx

    rows = []
    for name, p in panel(model.config, tok, engine):
        if name != "familiar":
            continue
        for i, event in enumerate(p.events):
            if not event.required:
                continue
            guard()
            ids = prompt_ids(tok, event.text)
            cache = model.new_cache(2, len(ids) + 17)
            model.forward(
                mx.array([ids]), 2, clock=mx.array([event.clock.features()]), cache=cache
            )
            out = model.forward(
                mx.array([[CALL]]),
                2,
                positions=mx.array([0]),
                cache=cache,
                returns=mx.zeros((1, 48), mx.float32),
            )
            logits = out.writer[0].tolist()
            tape = decode(logits, 2)
            _, a, b = event.program[0]
            choices = (0, 1, *range(32, 40))

            def margin(start, answer):
                own = logits[0][start + answer]
                return own - max(logits[0][start + k] for k in choices if k != answer)

            left, right = margin(OPS, a), margin(OPS + ADDRESSES, b)
            if not all(map(isfinite, (left, right))):
                raise ArithmeticError("nonfinite address evidence")
            rows.append(
                dict(
                    scenario=p.identity,
                    index=i,
                    forward=a < b,
                    program=fingerprint(tape),
                    left=left,
                    right=right,
                )
            )
    return rows


def verify_margins(report, rows):
    marker = {
        (r["scenario"], o["index"]): o["tape"]
        for r in check(report)["records"]
        if r["condition"] == "familiar"
        for o in r["observations"]
        if o["condition"] == "marker"
    }
    if (
        len(rows) != 256
        or len(marker) != 256
        or marker != {(x["scenario"], x["index"]): x["program"] for x in rows}
    ):
        raise ValueError("address evidence did not reproduce recorded marker tapes")


def evaluate_job(plan, model, corpus, engine, context, guard):
    from cahokia.iii.evaluation import evaluate
    from cahokia.iii.admission import item, run_path, stored_review
    from cahokia.iii.artifacts import read_json
    from .window import SCIENCE, BINDING

    job = plan["job"]
    expected = plan["scope"]

    def review(depth, roots, spec):
        result = evaluate(model, corpus, Review(depth=depth, roots=roots), context, guard=guard)
        verify_scope(result, spec)
        return result

    if job.startswith("science-"):
        return review(2, 64, expected)
    if job == "depth":
        return sign(
            dict(binding=context, reviews=[review(i, 16, s) for i, s in enumerate(expected, 1)])
        )
    tok = corpus.tokenizer
    if job == "practice":
        from scripts.iii_analysis.practice import measure_dev

        return measure_dev(model, tok, engine, context, expected, guard)
    if job == "geometry":
        from scripts.iii_analysis.geometry import run

        return run(model, tok, engine, context, expected, guard)
    if job == "pointer":
        from scripts.iii_analysis.pointer import probe
        from .window import outcome

        spec = dict(expected)
        if spec.pop("comparison") != outcome("compare")["result"]:
            raise ValueError("unverified pairing comparison")
        return probe(model, tok, engine, context, spec, guard)
    if job == "context":
        from scripts.iii_analysis.context import evaluate as contexts
        from .window import outcome

        spec = dict(expected)
        if spec.pop("neutral") != outcome("confidence")["result"]:
            raise ValueError("unverified neutral comparison")
        return contexts(model, tok, engine, context, spec, guard)
    if job in ("echo", "confidence"):
        result = measure_echo(model, tok, engine, guard=guard, binding=context)
        if fingerprint([r["scenario"] for r in result["roots"]]) != expected["panel"]:
            raise ValueError("echo roots changed")
        original = stored_review(read_json(run_path() / "lineage.json"), SCIENCE)
        roots = [r for r in original["roots"] if r["family"] == "echo"]
        for old, new in zip(roots, result["roots"], strict=True):
            if old["scenario"] != new["scenario"] or any(
                r["output"] != new[r["condition"]]["output"] for r in old["rows"][:2]
            ):
                raise ValueError("free generation changed from science")
        folder = run_path() / "supplements" / "iii-binding-v1" / "foundation-band" / "reports"
        registered = check(read_json(item(folder, BINDING)), BINDING)
        if job == "confidence":
            from .window import directory, outcome

            digest = outcome("echo")["result"]
            if digest != expected["compare_to"]:
                raise ValueError("wrong historical confidence receipt")
            prior = check(read_json(item(directory() / "evidence", digest)), digest)
            for before, after in zip(
                check(prior["report"])["roots"], result["roots"], strict=True
            ):
                if before["scenario"] != after["scenario"]:
                    raise ValueError("altered scenarios")
                for mode in ("verified", "swapped"):
                    old, new = before[mode], after[mode]
                    if any(old[k] != new[k] for k in ("free", "teacher", "output")) or any(
                        a[k] != b[k]
                        for a, b in zip(old["decisions"], new["decisions"], strict=True)
                        for k in ("role", "role_rank", "token_rank")
                    ):
                        raise ValueError("confidence recheck changed generation or ranks")
    elif job.startswith("binding-"):
        result = registered = measure(model, tok, engine, guard=guard, binding=context)
        check_scope(result)
    else:
        raise ValueError("unexpected assessment")
    address = margins(model, tok, engine, guard)
    verify_margins(registered, address)
    return sign(dict(binding=context, report=result, margins=address))
