"""Pin both sides of the post-432 control replay instrumentation change."""

from cahokia.iii.artifacts import sign
from . import custody, reproducibility

ORIGINAL = "aa235b91cb6971020e8d2a079d33cf1e52909198"
FAILURE = "e0464ab071bc813500469d7fab1aeee8dd568ce7b5b1fc691340b235603099e6"
CHANGES = {
    "retention/admission.py": (
        "c7130edce2b7c24f58a9f623d6312fdbade1ea671889f0eeb315fd6e58bf2e93",
        "4d3bd0f2cb24ac20ac0edf0cb2ef3bfc31be1146b830d0a86ade5a55c7620f30",
    ),
    "retention/book.py": (
        "afaee63e665584c46f9eb574469ef91865c9b50c68795d25163dffff7b44b877",
        "a810b8e5c82502537310f90a50e69a91d210fdd8442be73e29370b88bcd481b9",
    ),
    "retention/manager.py": (
        "060f5c265dde1e0a822a8e44693c8474abaaaeda825ef0c106e3b5dd401edb80",
        "45615fa20b1e43f6c1ee3db7fe88a9a31cde86536f317c651090eb1caf66930c",
    ),
    "retention/worker.py": (
        "1b6f7d3d31ecd55af4ab7d72e2084690f203fa03905d4c0806ff61955c1257ef",
        "564da75ea852e73a2bc91f2fa369027a237deba9e222a6dbe419410a7fc2e211",
    ),
}


OPENING = {
    "retention/reproducibility.py": "4484d46b0dd449ab5f2e169126f6d46774467978f7be5e7c6ac951d52706d032",
    "retention/opening.py": "cf83af73a947d09ee26ce9f646761600d7569da5f283ae80f65081c437b1cf06",
}


# The optional, read-only extension changes only registration and assessment
# dispatch. Retain the original source pair and its original signed transition.
FOLLOWUP = {
    "retention/book.py": "f7425e88af844a568454a12d0b1c21539d5becbd5741cf630f95cb7d002e84ee",
    "retention/manager.py": "44a1ac5b2b11a66653db78fdf94c789d8a293530147f831f9e5d82d65da8f330",
}
OBSERVER = "d1d10d61013b0e800882f3ba258b596337437e3272ff5e657534901e82d17cc8"
METHOD = "6d6d6ebac8f0a63a65f2d0e7fb4fe08735c7917b6d81ef6fb5f000f4ed5d1801"


# A prepared schedule is a separate assessment product. It confers no
# authority to train and does not change either comparison arm.
PREPARATION = {
    "retention/book.py": "a49c17592f2919a29e572b7d16696089a596e46586455d0b3c2c143a6ec18b53",
    "retention/manager.py": "cd16f781d25f5097784eb24ddf80a48c9c561c3a9b0023f42daff3d2e22a2eed",
}
RUNWAY = "9acbf2ddc9f0bc950fe8aba90013d01f66f069efcf0be5f10f89a3220b94168d"


# Only the archive wrapper and the consistent snapshot in read-only replay
# changed after the terminal verification. Preserve the admitted pair above.
ARCHIVE = "ddf964d79d1a8c7ce5c6b210712045e37366612de107752efbaca74eb2468cc8"


def verify_transition(experiment, scripts, chain):
    extended = CHANGES | {k: (CHANGES[k][0], v) for k, v in FOLLOWUP.items()}
    prepared = CHANGES | {k: (CHANGES[k][0], v) for k, v in PREPARATION.items()}
    archived = prepared | {"retention/manager.py": (CHANGES["retention/manager.py"][0], ARCHIVE)}
    frozen = experiment["scripts"]
    delta = {k: (v, scripts.get(k)) for k, v in frozen.items() if scripts.get(k) != v}
    if (
        experiment["source"] != ORIGINAL
        or experiment["protocol"] != custody.protocol()
        or chain.get("432") != FAILURE
        or chain.get("433") != reproducibility.FAILED
        or chain.get("434") != reproducibility.DIAGNOSTIC
        or any(scripts.get(k) != v for k, v in OPENING.items())
        or delta not in (CHANGES, extended, prepared, archived)
    ):
        raise ValueError("unrecognized change to sealed experiment")
    extra = {}
    if delta != CHANGES:
        if (
            scripts.get("retention/contrast.py") != OBSERVER
            or custody.sha(custody.BASE_PATH / "docs/iii/RETENTION_CONTRASTS.md") != METHOD
        ):
            raise ValueError("unknown diagnostic or protocol")
        extra = dict(observer=OBSERVER, method=METHOD, first_cover=CHANGES)
    elif "retention/contrast.py" in scripts:
        raise ValueError("unregistered observer in opening source")
    if delta == archived:
        extra["archived"] = ARCHIVE
        extra["preparation_sources"] = PREPARATION
    if delta in (prepared, archived):
        if scripts.get("retention/runway.py") != RUNWAY:
            raise ValueError("unknown preparation source")
        extra["preparation"] = RUNWAY
        extra["observer_sources"] = FOLLOWUP
    elif "retention/runway.py" in scripts:
        raise ValueError("unregistered preparation in prior source")
    return sign(
        custody.wire(
            dict(
                version="retention-counterfactuals-v1" if extra else "first-cover-evidence-v3",
                **extra,
                original=ORIGINAL,
                prior=[FAILURE, reproducibility.FAILED, reproducibility.DIAGNOSTIC],
                opening=OPENING,
                changes=delta,
                manifest=experiment["manifest"],
            )
        )
    )
