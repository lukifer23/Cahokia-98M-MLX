"""Independent component scores for a structured record decision."""

import json
from dataclasses import dataclass

DECISIONS = {"accept", "reject", "abstain"}
FIELDS = {"facts", "evidence", "missing", "computed", "rule", "decision"}


@dataclass(frozen=True)
class Answer:
    facts: dict
    evidence: list[str]
    missing: list[str]
    computed: int | None
    rule: str
    decision: str


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _unique_strings(value):
    return (
        type(value) is list and
        all(type(item) is str and 0 < len(item) <= 120 for item in value) and
        len(value) == len(set(value))
    )


def parse_answer(response):
    if len(response.encode()) > 8192:
        raise ValueError("answer exceeds size limit")
    parsed = json.loads(response, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if type(parsed) is not dict or set(parsed) != FIELDS:
        raise ValueError("incorrect output fields")
    if (
        type(parsed["facts"]) is not dict or
        any(type(value) not in {bool, int, str, type(None)} for value in parsed["facts"].values()) or
        not _unique_strings(parsed["evidence"]) or not _unique_strings(parsed["missing"]) or
        type(parsed["computed"]) not in {int, type(None)} or
        type(parsed["rule"]) is not str or not parsed["rule"] or
        type(parsed["decision"]) is not str or parsed["decision"] not in DECISIONS
    ):
        raise ValueError("incorrect output field type or value")
    return Answer(**parsed)


def score(response, gold):
    """Provide separately inspectable scores and exact whole-answer success."""
    components = ("format", "facts", "evidence", "missing", "arithmetic", "rule", "decision")
    try:
        answer = parse_answer(response)
    except (ValueError, RecursionError):
        return dict.fromkeys((*components, "exact"), False)
    same_facts = (
        answer.facts.keys() == gold.facts.keys() and
        all(type(answer.facts[key]) is type(value) and answer.facts[key] == value
            for key, value in gold.facts.items())
    )
    result = {
        "format": True,
        "facts": same_facts,
        "evidence": set(answer.evidence) == set(gold.evidence),
        "missing": set(answer.missing) == set(gold.missing),
        "arithmetic": answer.computed == gold.computed,
        "rule": answer.rule == gold.rule,
        "decision": answer.decision == gold.decision,
    }
    return {**result, "exact": all(result.values())}
