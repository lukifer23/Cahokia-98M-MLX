"""Pin both sides of the post-432 control replay instrumentation change."""

from cahokia.iii.artifacts import sign
from . import custody, reproducibility

ORIGINAL = "aa235b91cb6971020e8d2a079d33cf1e52909198"
FAILURE = "e0464ab071bc813500469d7fab1aeee8dd568ce7b5b1fc691340b235603099e6"
CHANGES = {
    "retention/admission.py": (
        "c7130edce2b7c24f58a9f623d6312fdbade1ea671889f0eeb315fd6e58bf2e93",
        "0ecdc7b7aaad5da83c07c4a3d5cc01d237ba937e746f244bb1671bd1f6eb5e78",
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
        or chain.get("433") != reproducibility.FAILED
        or delta != CHANGES
    ):
        raise ValueError("unrecognized change to sealed experiment")
    return sign(
        custody.wire(
            dict(
                version="first-cover-evidence-v2",
                original=ORIGINAL,
                prior=[FAILURE, reproducibility.FAILED],
                changes=delta,
                manifest=experiment["manifest"],
            )
        )
    )
