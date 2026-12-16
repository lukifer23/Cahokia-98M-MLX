"""Compare the two small checks without reading an active checkpoint."""

import json
from pathlib import Path

from cahokia.iii.artifacts import read_json, check
from cahokia.iii.protocol import validate
from scripts.confluence import release
from scripts.iii_confluence_report import health_sample

PATH = Path(__file__).resolve().parents[2] / "docs/figures/iii-confluence-health.json"


def checks():
    samples = []
    for ledger, update in [(407, 25351), (408, 26881)]:
        path = release.branch() / "periodic" / f"{ledger}-{update}.json"
        obs = check(read_json(path))
        r = obs["review"]
        validate(r)
        p = release.ticket(ledger)
        if (obs["ledger"], obs["update"], r["tier"]) != (
            ledger,
            update,
            "health",
        ) or any(
            r["binding"][k] != v
            for k, v in dict(run=p["run"], ledger=ledger, update=update).items()
        ):
            raise ValueError("incorrect health boundary")
        samples.append(r)
    if any(
        samples[0][k] != samples[1][k] for k in ("panel", "documents_id", "settings")
    ):
        raise ValueError("different health samples")
    return dict(
        panel=samples[0]["panel"],
        documents=samples[0]["documents_id"],
        reviews=[r["identity"] for r in samples],
        samples=[health_sample(r, samples[0]) for r in samples],
    )


def verify(data):
    prior = read_json(PATH.with_name("iii-confluence.json"))
    if (
        data["samples"][0] != prior["health"][0]["candidate"]
        or [s["update"] for s in data["samples"]] != [25351, 26881]
        or len(set(data["reviews"])) != 2
    ):
        raise ValueError("unexpected health trajectory")
    for s in data["samples"]:
        c = s["counts"]
        if (
            c["clean"] + c["miss"] + c["false"] != c["direct"]
            or c["direct"] != 18
            or c["called"] + c["declined_wrong"] + c["declined_exact"] != c["required"]
            or c["required"] != 23
            or not 0 <= c["joint"] <= c["supported"] <= c["valid"] <= c["called"]
            or c["valid"]
            != c["supported"] + c["accidental"] + c["untested"] + c["wrong_value"]
            or not 0 <= s["temporal_false"] <= min(4, c["false"])
            or not 0 <= s["verified"]["exact"] <= s["verified"]["total"] == 24
            or s["language"]["pooled"]["groups"] != 14
            or s["language"]["python"]["groups"] != 2
        ):
            raise ValueError("inconsistent health denominators")


if __name__ == "__main__":
    result = checks()
    verify(result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
