"""Immutable evaluation definitions, paired identity checks and prospective decisions."""

from dataclasses import asdict, dataclass
import math
from statistics import fmean

from .artifacts import sign, check
from .batch import group
from .config import DEPTHS, fingerprint
from .schedule import FAMILIES, rng
from .events import representative
from .scoring import PRIMARY, root_scores, summarize

VERSION = "iii-matched-v2"
ROOTS = 64
TOKENS = 16
DRAWS = 2000


@dataclass(frozen=True)
class Review:
    split: str = "development"
    roots: int = ROOTS
    depth: int = 2
    message: str = "native"

    def __post_init__(self):
        if (
            self.split not in ("development", "transfer")
            or type(self.roots) is not int
            or not 1 <= self.roots <= ROOTS
            or type(self.depth) is not int
            or self.depth not in DEPTHS
            or self.message not in ("native", "zero", "permute")
        ):
            raise ValueError("invalid review protocol")
        if self.message != "native" and self.depth == 1:
            raise ValueError("no recurrent message at depth one")

    @property
    def identity(self):
        return fingerprint(dict(version=VERSION, tokens=TOKENS, draws=DRAWS, **asdict(self)))


@dataclass(frozen=True)
class Scenario:
    family: str
    index: int
    events: tuple
    requests: tuple

    @property
    def identity(self):
        return fingerprint(asdict(self))


def scenario_plan(config, tokenizer, engine, review, family, index, *, forbidden=frozenset()):
    examples, _ = group(config, tokenizer, engine, review.split, family, index, forbidden=forbidden)
    events = tuple(ex.event for ex in examples)
    requests = []
    if family in ("copy", "echo"):
        # Counterbalance the representative of each root across signs and adjacent members.
        j = representative(config.seed, review.split, family, index)
        if family == "copy":
            requests.append((j, "autonomous", None))
        else:
            requests.extend(((j, "verified", None), (j, "swapped", j ^ 1), (j, "missing", None)))
            if int(events[j].answer) != 0 and int(events[j ^ 2].answer) == -int(events[j].answer):
                requests.append((j, "opposite", j ^ 2))
    else:
        for j, event in enumerate(events):
            requests.append((j, "autonomous", None))
            if event.required:
                requests.extend(((j, "marker", None), (j, "verified", None)))
    return Scenario(family, index, events, tuple(requests))


def panel(config, tokenizer, engine, review):
    return tuple(
        scenario_plan(config, tokenizer, engine, review, name, i)
        for name in FAMILIES
        for i in range(review.roots)
    )


def metadata(plan):
    return dict(
        scenario=plan.identity,
        index=plan.index,
        family=plan.family,
        requests=[
            [plan.events[j].member, mode, plan.events[j].required] for j, mode, _ in plan.requests
        ],
    )


def validate(record, *, plan=None):
    check(record)
    settings = Review(**record["settings"])
    if record["protocol"] != settings.identity:
        raise ValueError("changed evaluation protocol")
    docs = record["documents"]
    keys = [(d["domain"], d["group"], d["document"], d["bytes"], d["labels"]) for d in docs]
    if (
        not docs
        or len({d["group"] for d in docs}) != len(docs)
        or fingerprint(keys) != record["documents_id"]
    ):
        raise ValueError("inconsistent language documents")
    roots = record["roots"]
    order = [(family, i) for family in FAMILIES for i in range(settings.roots)]
    if [(r["family"], r["index"]) for r in roots] != order:
        raise ValueError("missing, duplicated or reordered roots")
    frozen = []
    for root in roots:
        info = {key: root[key] for key in ("scenario", "index", "family", "requests")}
        if [[r["member"], r["condition"], r["required"]] for r in root["rows"]] != info["requests"]:
            raise ValueError("unexpected presentations")
        frozen.append(info)
    if fingerprint(frozen) != record["panel"] or (
        plan is not None and frozen != [metadata(x) for x in plan]
    ):
        raise ValueError("mismatched panel")
    result = summarize(roots, docs)
    if (
        result != record["summary"]
        or set(result["primary"]) != set(PRIMARY)
        or any(v["total"] != settings.roots for v in result["primary"].values())
    ):
        raise ValueError("invalid score or denominator")
    return result


def envelope(binding, settings, roots, documents):
    keys = [(d["domain"], d["group"], d["document"], d["bytes"], d["labels"]) for d in documents]
    ordered = [{k: r[k] for k in ("scenario", "index", "family", "requests")} for r in roots]
    receipt = sign(
        dict(
            binding=binding,
            settings=asdict(settings),
            protocol=settings.identity,
            panel=fingerprint(ordered),
            documents_id=fingerprint(keys),
            roots=roots,
            documents=documents,
            summary=summarize(roots, documents),
        )
    )
    validate(receipt)
    return receipt


def intervals(values, key):
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("unmeasurable paired statistic")
    state = rng(VERSION, key, DRAWS)
    constant = len(set(values)) == 1
    observed = fmean(values)
    if constant:
        lo = hi = observed
    else:
        boot = sorted(fmean(state.choices(values, k=len(values))) for _ in range(DRAWS))
        lo, hi = boot[int(0.025 * DRAWS)], boot[int(0.975 * DRAWS)]
    return dict(n=len(values), delta=observed, interval=[lo, hi], constant_observations=constant)


def compare(before, after):
    a, b = validate(before), validate(after)
    for key in ("documents_id", "panel"):
        if before[key] != after[key]:
            raise ValueError("unpaired panel or documents")
    for key in ("config", "data", "tokenizer", "evaluator", "run"):
        if before["binding"][key] != after["binding"][key]:
            raise ValueError("unpaired provenance")
    cross_setting = before["settings"] != after["settings"]
    if cross_setting and before["binding"]["checkpoint"] != after["binding"]["checkpoint"]:
        raise ValueError("cannot change checkpoint and depth or message simultaneously")
    pairs = {key: [] for key in PRIMARY}
    margins = []
    changed = {}
    for left, right in zip(before["roots"], after["roots"], strict=True):
        family = left["family"]
        x, y = (root_scores(family, v["rows"]) for v in (left, right))
        for k, v in x.items():
            pairs[k].append(int(y[k]) - int(v))
        if family == "echo":
            margins.append(right["contrast"]["discrimination"] - left["contrast"]["discrimination"])
        for u, v in zip(left["rows"], right["rows"], strict=True):
            key = family + "/" + u["condition"]
            entry = changed.setdefault(key, dict(n=0, changed=0, corrected=0, regressed=0))
            entry["n"] += 1
            entry["changed"] += int(u["output"] != v["output"])
            entry["corrected"] += int(v["exact"] and not u["exact"])
            entry["regressed"] += int(u["exact"] and not v["exact"])
    language = {}
    for domain in a["language"]:
        diffs = [
            (v["nll"] - u["nll"]) / u["bytes"] / math.log(2)
            for u, v in zip(before["documents"], after["documents"], strict=True)
            if domain == "pooled" or u["domain"] == domain
        ]
        language[domain] = dict(
            group_mean=intervals(diffs, domain),
            worse=sum(v > 0 for v in diffs),
            pooled_relative=b["language"][domain]["bpb"] / a["language"][domain]["bpb"] - 1,
        )
    return dict(
        before=before["identity"],
        after=after["identity"],
        language=language,
        primary={
            k: dict(intervals(d, k), gains=d.count(1), losses=d.count(-1), unchanged=d.count(0))
            for k, d in pairs.items()
        },
        discrimination=intervals(margins, "contrast"),
        changes=changed,
        decoding_seconds=b["decoding_seconds"] - a["decoding_seconds"],
    )


def gates(record, stage, previous=None):
    """Scientific predicates only. Runtime admission separately requires verified recovery."""
    results = validate(record)
    if record["settings"] != asdict(Review()) or stage not in range(4):
        raise ValueError("stage gates require a full native Standard development review")
    echoes = [
        r["rows"][0]["numeric"]
        for r in record["roots"]
        if r["family"] == "echo" and r["rows"][0]["exact"]
    ]
    minimum = dict(copy=48, echo=16)
    if stage >= 1:
        minimum.update(actions=48, computation=32)
    if stage >= 2:
        minimum.update(edited=16, joint_edits=8, transition=32, invariance=56)
    flags = {k: results["primary"][k]["hits"] >= n for k, n in minimum.items()}
    flags.update(
        both_signs=len({x["signed"] for x in echoes}) == 2,
        several_lengths=len({x["width"] for x in echoes}) >= 3,
        independent_groups=min(x["groups"] for x in results["language"].values()) >= 24,
    )
    if stage >= 1:
        if (
            previous is None
            or previous["settings"] != record["settings"]
            or previous["binding"]["update"] >= record["binding"]["update"]
        ):
            raise ValueError("missing preceding language reference")
        paired = compare(previous, record)
        for domain in ("pooled", "python"):
            flags[domain + "_retention"] = paired["language"][domain]["pooled_relative"] <= 0.02
    return dict(criteria=flags, eligible=all(flags.values()) and stage < 3)
