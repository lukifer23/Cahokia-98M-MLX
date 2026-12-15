"""New bounded release after the preregistered marker selector failed name transfer."""

from pathlib import Path
import sys

from cahokia.iii.artifacts import sha, sign
from scripts.iii_probe import study
from scripts.iii_probe.study import endpoint_path, home
from .material import VERSION, STEPS, SEED, BATCH, freeze

FROZEN = "8d9100cbddff774eaf91acff33c4af40a6b85c8a"
PANEL = "16a94034d44508c8e6896c8acdee7b394fe2d6f1ca2a5186a03004b2b5dde6f7"
JOBS = {
    **study.JOBS,
    "fit-seal": (study.DIAG, 360),
    "fit-auxiliary": (study.TRAIN, 1600),
    "fit-integrated": (study.FINAL, 2600),
    "fit-retention": (study.FINAL, 960),
}


def sources():
    return {
        **study.sources(),
        **{"iii_select/" + f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
    }


def selected(decisions):
    # An eligible transfer result and a restricted result remain distinct.
    return [
        arm
        for arm in ("pool", "marker")
        if all(
            decisions[arm]["checks"][k]
            for k in ("lift", "positive", "directions", "roots", "selective", "familiar")
        )
    ]


def release(chain, prior, scope, revision, job):
    if job in study.JOBS or scope["panel"] != PANEL or len(chain) < 4:
        raise PermissionError("closed diagnostic decisions")
    for _, plan, _ in chain[:4]:
        if plan["revision"] != FROZEN or plan["scripts"] != prior:
            raise PermissionError("wrong source ancestry")
    if chain[1][2]["decision"]["pass_all"]:
        raise PermissionError("study premised on failed names transfer")
    code = sources()
    if any(p["revision"] != revision or p["scripts"] != code for _, p, _ in chain[4:]):
        raise ValueError("release changed between jobs")
    registration = dict(
        scope,
        experiment=VERSION,
        seed=SEED,
        steps=0,
        arms=["categorical", "marker", "pool"],
        trainable=["slot0.literal.0-2", "bilinear", "prefix_pool"],
        batch=BATCH,
    )
    if len(chain) >= 5:
        panel = chain[4][2]["material"]
        registration.update(examples=panel["digest"], schedule=panel["order"])
    if job == "fit-auxiliary":
        registration.update(steps=STEPS, supervised=STEPS * BATCH * 2)
    if len(chain) >= 6:
        trained = chain[5][2]
        arms = selected(trained["decisions"])
        if not arms:
            raise PermissionError("conditional intervention closed")
        registration.update(selected=arms, parameters=trained["parameters"]["identity"])
    return code, registration


def proposal(job):
    return study.proposal(job, registered=JOBS, release=release)


def evaluate_choice(plan, model, corpus, engine, context, guard):
    from . import learn, integrated, audit

    scope = plan["scope"]
    job = plan["job"]
    if job == "fit-seal":
        previous = study.receipt("prepare-probe")[2]
        material = freeze(model.config, corpus.tokenizer, engine, previous, guard)
        body = dict(material=material, audit=audit.measure(model, corpus, engine, guard))
    else:
        material = study.receipt("fit-seal", JOBS)[2]["material"]
        if scope["examples"] != material["digest"] or scope["schedule"] != material["order"]:
            raise ValueError("unmatched input")
        if job == "fit-auxiliary":
            if plan["phase"] != study.TRAIN or scope["steps"] != STEPS:
                raise PermissionError("wrong auxiliary authority")
            body = learn.run(model, corpus.tokenizer, material, context, scope, guard)
        else:
            trained = study.receipt("fit-auxiliary", JOBS)[2]
            chosen = selected(trained["decisions"])
            if (
                not chosen
                or chosen != scope["selected"]
                or scope["parameters"] != trained["parameters"]["identity"]
            ):
                raise ValueError("unqualified or inconsistent intervention")
            if job == "fit-integrated":
                body = integrated.run(model, corpus, engine, material, trained, chosen, guard)
            elif job == "fit-retention":
                body = dict(
                    retention=integrated.retention(model, corpus, engine, trained, chosen, guard)
                )
            else:
                raise PermissionError("unknown operation")
    return sign(dict(body, scope=scope, binding=context))


if __name__ == "__main__":
    study.main(sys.modules[__name__])
