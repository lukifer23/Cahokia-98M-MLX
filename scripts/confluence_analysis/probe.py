"""Fresh, read-only, ledger-bound endpoint probes on the exact same cases."""

from time import monotonic

from cahokia.iii.artifacts import sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.snapshots import restore, digests
from cahokia.iii.state import verify_boundary
from scripts.confluence import release
from scripts.iii_pair.worker import next_probe

from . import behavior, crossed, gradients


def restore_endpoint(source, corpus, engine, archive, guard):
    from cahokia.iii.training import Stepper, new_optimizer
    from cahokia.iii.model import CahokiaIII
    from scripts.confluence.model import Confluence
    from scripts.confluence.worker import proof
    from scripts.iii_select.learn import load

    guard()
    config = source.config
    state = source.state
    run = source.run
    arm = run.get("experiment", {}).get("arm")
    extended = "blend" in config.model.inventory()
    selector = load(archive)[0]["pool"] if extended else {}
    net = Confluence(selector) if extended else CahokiaIII(config)
    opt = new_optimizer(net)
    if restore(source.pin, config, run, net, opt, state["identity"]) != state:
        raise ValueError("restored the wrong milestone")
    progress = verify_boundary(config, run, state)
    stepper = Stepper(net, opt)
    if extended:
        sealed = release.evidence("seal")
        restored = proof(
            stepper,
            corpus,
            engine,
            progress,
            run["targets"],
            set(map(tuple, sealed["blocked"])),
        )
    else:
        restored = next_probe(stepper, corpus, engine, progress, arm, run["targets"])
    if restored != state["next"]:
        raise ArithmeticError("diagnostic restore proof mismatch")
    guard()
    net.eval()
    return stepper, selector, restored


def measure(plan, refs, corpus, engine, archive, audit, path, i, guard):
    name = plan["job"].removeprefix("inspect-")
    source = refs[name]
    expected = plan["references"][name]
    if (
        source.describe() != expected
        or plan["challenge"] != audit["crossed"]["material"]
    ):
        raise ValueError("unmatched probe inputs")
    start = last = monotonic()
    costs = {}

    def progress(key, **kwargs):
        nonlocal last
        guard()
        now = monotonic()
        if key:
            costs[key] = now - last
            last = now
        write_json(
            path / "progress" / f"{i}.json",
            sign(
                dict(
                    decision=plan["identity"],
                    ledger=i,
                    elapsed=now - start,
                    completed=dict(costs),
                    **kwargs,
                )
            ),
            replace=True,
        )

    stepper, selector, restored = restore_endpoint(
        source, corpus, engine, archive, guard
    )
    net = stepper.model
    write_json(
        path / "restored" / f"{i}.json",
        sign(
            dict(
                ledger=i,
                decision=plan["identity"],
                state=source.state["identity"],
                proof=restored,
                tensors=digests(net, stepper.opt),
            )
        ),
    )
    progress("restore")
    return observe(
        name,
        source,
        stepper,
        selector,
        refs["parent"],
        corpus,
        engine,
        audit,
        guard,
        progress,
        costs,
    )


def observe(
    name,
    source,
    stepper,
    selector,
    parent,
    corpus,
    engine,
    audit,
    guard,
    progress,
    costs,
    *,
    focus=None,
):
    """Apply the common diagnostics after the lineage-specific proof succeeds."""
    from scripts.confluence.review import focused

    net = stepper.model
    tok = corpus.tokenizer
    expected = source.describe()
    blocked = set(map(tuple, audit["excluded"]))
    scope = crossed.seal(source.config, tok, engine, blocked, guard)
    if fingerprint(scope) != fingerprint(audit["crossed"]):
        raise ValueError("different independent arithmetic challenge")
    progress("challenge")
    observations = []
    for j, group in enumerate(crossed.generate(blocked)):
        observations.append(
            [crossed.observe(net, tok, engine, e, guard) for e in group]
        )
        if (j + 1) % 8 == 0:
            progress(None, crossed_roots=j + 1)
    arithmetic = crossed.summarize(observations)
    if arithmetic["counts"]["return_pair"]["n"] != 832:
        raise ValueError("wrong signed return count")
    progress("arithmetic")
    standard = behavior.development(net, tok, engine, source.review, guard)
    progress("development")
    roles = behavior.roles(net, tok, engine, guard)
    progress("roles")
    depth = behavior.depth_probe(net, tok, engine, guard, roles["observations"])
    progress("depth")
    extra = {}
    if name == "control":
        from .audit import validate_focus
        from scripts.iii_refine import study

        extra["focus"] = focused(net, tok, engine, guard)
        validate_focus(extra["focus"], study.prior())
        progress("control_focus")
    comparison = (
        extra.get("focus")
        if name == "control"
        else audit["focus"] if name == "confluence" else focus
    )
    if comparison:
        for key in ("deducted", "away"):
            v = roles["summary"][key]
            c = comparison[key]["counts"]
            if (v["calls"], v["joint"], v["marker"]["counts"]["supported"]) != (
                c["required_call"],
                c["joint"],
                c["marker_supported"],
            ):
                raise ValueError("reversed replay differs")
    if name != "parent":
        extra["displacement"] = gradients.displacement(
            net, stepper.opt, parent, selector, guard
        )
        progress("movement")
    derivatives = gradients.probes(stepper, corpus, engine, guard)
    progress("derivatives")
    if digests(net, stepper.opt) != source.state["tensors"]:
        raise ArithmeticError("read-only diagnostic changed the endpoint")
    progress("verified")
    return dict(
        source=expected,
        costs=costs,
        standard=standard,
        arithmetic=arithmetic,
        observations=observations,
        roles=roles,
        depth=depth,
        derivatives=derivatives,
        **extra,
    )
