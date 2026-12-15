"""Managed CPU synthesis. Read private receipts, return only aggregate study metrics."""

from time import monotonic

from cahokia.iii.artifacts import sign
from scripts.iii_pair.window import outcome
from . import context, curriculum, natural, paired, probes, routing


def scope_for(job):
    if job == "audit":
        return dict(
            policy=curriculum.VERSION,
            probe=240,
            practice=960,
            forecast=1024,
            natural=natural.VERSION,
            targets=natural.HORIZON,
            mix=natural.REWEIGHT,
        )
    if job != "compare":
        raise ValueError("unexpected analysis")
    jobs = (
        "control",
        "paired",
        "science-control",
        "science-paired",
        "binding-control",
        "binding-paired",
        "confidence",
        "context",
        "depth",
    )
    return dict(
        policy="iii-sibling-contrast-v1", receipts={k: outcome(k)["identity"] for k in jobs}
    )


def analyze(plan, cfg, corpus, prod, parent, engine, exposure, row, limits):
    job = plan["job"]
    scope = scope_for(job)
    tok = corpus.tokenizer
    if plan["scope"] != scope:
        raise ValueError("analysis inputs changed")
    times = {}

    def measure(key, method, *args):
        start = monotonic()
        value = method(*args)
        times[key] = monotonic() - start
        return value

    def guard():
        limits.check(margin=10)

    if job == "audit":
        begin = parent["progress"]["exposure"]["natural"]
        stop = begin + sum(item["exposure"][0].get("natural", 0) for item in exposure["order"])
        data = dict(
            routing=measure(
                "routing", routing.forecast, cfg, tok, engine, guard, scope["forecast"]
            ),
            candidate=measure(
                "candidate",
                curriculum.prepare,
                cfg,
                tok,
                engine,
                guard,
                scope["practice"],
                scope["probe"],
            ),
            natural=measure(
                "natural", natural.audit, cfg, corpus, prod["data_name"], guard, begin, stop
            ),
        )
    else:
        import mlx.core as mx
        from cahokia.cli import GIB
        from cahokia.iii.device import check_memory

        mx.set_default_device(mx.cpu)
        mx.set_memory_limit(11 * GIB)
        mx.set_cache_limit(2 * GIB)

        def bounded():
            check_memory(limits, 12)

        data = dict(
            comparison=measure(
                "paired", paired.analyze, cfg, prod, parent, exposure, tok, engine, bounded
            ),
            depth=measure("depth", probes.depth),
            continuation=measure("continuation", probes.echo),
            context=measure("context", context.summarize, probes.record("context")[0]),
        )
    guard()
    return sign(dict(ledger=row, decision=plan["identity"], scope=scope, times=times, **data))
