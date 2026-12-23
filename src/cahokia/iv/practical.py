"""Validate independently authored private cases without leaking a target into inference."""

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.execution import Clock

from .batch import check_tape
from .features import request


def verify(data, tokenizer):
    if data["version"] != "iv-practical-1":
        raise ValueError("practical format")
    seen = set()
    engine = DecimalEngine()
    tasks = set()
    for entry in data["examples"]:
        text = entry["text"]
        clock = Clock(entry.get("utc"), entry.get("elapsed"))
        key = (text, clock)
        if key in seen or not text.strip():
            raise ValueError("duplicate practical request")
        seen.add(key)
        tasks.add(entry["task"])
        q = request(tokenizer, text, clock)
        if "answer" not in entry:
            if entry["task"] not in ("language", "python", "instruction"):
                raise ValueError("unlabeled computation")
            continue
        if q.extraction.status == "unsupported":
            raise ValueError(("unrepresentable practical case", entry["task"], q.extraction.reason))
        tape = tuple(map(tuple, entry["program"]))
        if tape:
            values = q.extraction.values
            expected = check_tape(tape, values)
            result = engine.run(tape, values)
            if (
                result.status != "ok"
                or result.trace != expected
                or str(result.value) != entry["answer"]
            ):
                raise ValueError("invalid practical arithmetic reference")
        elif entry["answer"] != "unknown" and int(entry["answer"]) not in q.extraction.values:
            raise ValueError("unsupported retrieval reference")
    if tasks != {
        "retrieval",
        "correction",
        "sales",
        "roles",
        "time",
        "missing",
        "language",
        "python",
        "instruction",
    }:
        raise ValueError("practical coverage")
    return seen
