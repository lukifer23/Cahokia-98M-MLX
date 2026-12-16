"""Pin both sides of the post-432 control replay instrumentation change."""

from cahokia.iii.artifacts import sign
from . import custody

ORIGINAL = "aa235b91cb6971020e8d2a079d33cf1e52909198"
FAILURE = "e0464ab071bc813500469d7fab1aeee8dd568ce7b5b1fc691340b235603099e6"
CHANGES = {
    "retention/admission.py": (
        "c7130edce2b7c24f58a9f623d6312fdbade1ea671889f0eeb315fd6e58bf2e93",
        "4a03aba1c994ea6e0d11950d76c46796039b331cc7d9b6f07437b17d9cee9cb6",
    ),
    "retention/worker.py": (
        "1b6f7d3d31ecd55af4ab7d72e2084690f203fa03905d4c0806ff61955c1257ef",
        "0e7f85d9ad34a76d5fa32d929c8c5ef8cab01cf02658be4280cfe2b64397d34b",
    ),
}


def verify_transition(experiment, scripts, chain):
    frozen = experiment["scripts"]
    delta = {k: (v, scripts.get(k)) for k, v in frozen.items() if scripts.get(k) != v}
    if (
        experiment["source"] != ORIGINAL
        or experiment["protocol"] != custody.protocol()
        or chain.get("432") != FAILURE
        or delta != CHANGES
    ):
        raise ValueError("unrecognized change to sealed experiment")
    return sign(
        custody.wire(
            dict(
                version="first-cover-evidence-v1",
                original=ORIGINAL,
                prior=FAILURE,
                changes=delta,
                manifest=experiment["manifest"],
            )
        )
    )
