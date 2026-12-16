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


def verify_transition(experiment, scripts, chain):
    frozen = experiment["scripts"]
    delta = {k: (v, scripts.get(k)) for k, v in frozen.items() if scripts.get(k) != v}
    if (
        experiment["source"] != ORIGINAL
        or experiment["protocol"] != custody.protocol()
        or chain.get("432") != FAILURE
        or chain.get("433") != reproducibility.FAILED
        or chain.get("434") != reproducibility.DIAGNOSTIC
        or any(scripts.get(k) != v for k, v in OPENING.items())
        or delta != CHANGES
    ):
        raise ValueError("unrecognized change to sealed experiment")
    return sign(
        custody.wire(
            dict(
                version="first-cover-evidence-v3",
                original=ORIGINAL,
                prior=[FAILURE, reproducibility.FAILED, reproducibility.DIAGNOSTIC],
                opening=OPENING,
                changes=delta,
                manifest=experiment["manifest"],
            )
        )
    )
