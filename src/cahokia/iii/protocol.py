"""Immutable evaluation definitions, paired identity checks and prospective decisions."""

from dataclasses import asdict, dataclass
import math
from statistics import fmean

from .artifacts import SHA, sign, check
from .batch import group
from .config import DEPTHS, fingerprint
from .schedule import FAMILIES, rng
from .events import representative
from .scoring import AGREEMENT, PRIMARY, VALID, root_scores, summarize
from .transfer import SUPPORT, OUTCOMES, controls
from .tokenizer import VOCAB

VERSION = "iii-matched-v4"
ROOTS = 64
TOKENS = 16
DRAWS = 2000
TIERS = {"health": 1, "early": 4, "intermediate": 16, "science": ROOTS}
LANGUAGE_LIMIT = {"health": 2, "early": 4, "intermediate": 12, "science": None, "protected": None}
PAIRS = (4, 12, 24, 24)


@dataclass(frozen=True)
class Review:
    split: str = "development"
    roots: int = ROOTS
    depth: int = 2
    message: str = "native"

    def __post_init__(self):
        if (
            self.split not in ("development", "transfer", "support", "protected")
            or type(self.roots) is not int
            or not 1 <= self.roots <= ROOTS
            or type(self.depth) is not int
            or self.depth not in DEPTHS
            or self.message not in ("native", "zero", "permute")
        ):
            raise ValueError("invalid review protocol")
        if self.split == "protected" and (self.roots, self.depth, self.message) != (
            ROOTS,
            2,
            "native",
        ):
            raise ValueError("the protected tier requires the complete native Standard review")
        if self.message != "native" and self.depth == 1:
            raise ValueError("no recurrent message at depth one")

    @property
    def tier(self):
        if self.split == "protected":
            return "protected"
        return next((name for name, n in TIERS.items() if n == self.roots), "diagnostic")

    @property
    def eligible(self):
        return (
            self.tier == "science"
            and self.split == "development"
            and self.depth == 2
            and self.message == "native"
        )

    @property
    def rehearsal(self):
        return self.split == "development" and self.tier in ("early", "intermediate", "science")

    @property
    def language_limit(self):
        return LANGUAGE_LIMIT.get(self.tier, 4)

    @property
    def identity(self):
        return fingerprint(
            dict(
                version=VERSION,
                tokens=TOKENS,
                draws=DRAWS,
                tier=self.tier,
                language=self.language_limit,
                substitution=PAIRS,
                rehearsal=self.rehearsal,
                **asdict(self),
            )
        )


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
    return arrange(config, review, family, index, events)


def arrange(config, review, family, index, events, *, release=None):
    requests = []
    if family in ("copy", "echo"):
        # Counterbalance the representative of each root across signs and adjacent members.
        j = representative(
            release.key if release is not None else config.seed, review.split, family, index
        )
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


def panel(config, tokenizer, engine, review, *, proven=None):
    if review.split == "protected":
        raise PermissionError("protected evaluation requires a one-use release")
    if review.split == "support":
        groups, required = controls(config, tokenizer, engine, review.roots)
        if proven is not None:
            proven.extend(required)
        return tuple(
            arrange(config, review, name, i, g[name])
            for name in SUPPORT
            for i, g in enumerate(groups)
        )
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


def validate_rehearsal(settings, sample):
    if not settings.rehearsal:
        if sample is not None:
            raise ValueError("unexpected rehearsal observations")
        return
    if (
        not sample
        or not isinstance(sample.get("inputs"), str)
        or not SHA.fullmatch(sample["inputs"])
        or set(sample["regions"]) != {"text", "routing", "return", "direct_tail"}
        or any(not 0 <= sample[k] <= 1 for k in ("closed", "saturated", "gate_mean"))
        or sample["regions"]["text"]["labels"] != 128
        or sample["regions"]["routing"]["labels"] != 3
        or sample["seconds"] <= 0
        or not math.isfinite(sample["seconds"])
    ):
        raise ValueError("missing recurrent evidence")
    for row in sample["regions"].values():
        if (
            row["labels"] <= 0
            or len(row["passes"]) != settings.depth
            or not math.isfinite(row["mean_nll"])
            or row["mean_nll"] < 0
        ):
            raise ValueError("invalid rehearsal denominators")
        for i, step in enumerate(row["passes"]):
            expected = {
                "anchor",
                "hidden",
                "message",
                "message_to_anchor",
                "step_and_clock",
                "displacement",
                "output_to_anchor",
                "gradient",
            }
            if i:
                expected.update(("pass_change", "cosine"))
            if (
                set(step) != expected
                or not all(math.isfinite(x) for x in step.values())
                or step["anchor"] <= 0
                or step["gradient"] < 0
                or (i == 0 or settings.message == "zero")
                and step["message"] != 0
                or settings.message == "zero"
                and i < settings.depth - 1
                and step["gradient"] != 0
            ):
                raise ValueError("invalid recurrent observation")


def validate_contrast(root):
    if root["family"] != "echo":
        if "contrast" in root:
            raise ValueError("unexpected likelihood intervention")
        return
    c = root["contrast"]
    index = c["decision"]
    if type(index) is not int or index < 0:
        raise ValueError("invalid shared numerical prefix")
    for name, row in zip(("genuine", "substituted"), root["rows"][:2], strict=True):
        foil = "original" if name == "genuine" else "foil"
        width = row["numeric"]["width"] + row["numeric"]["signed"] + 1
        for key in (name, foil):
            sample = c[key]
            if (
                len(sample["nll"]) != width
                or len(sample["ranks"]) != width
                or index >= width
                or any(type(rank) is not int or not 1 <= rank <= VOCAB for rank in sample["ranks"])
                or any(loss < 0 or not math.isfinite(loss) for loss in sample["nll"])
                or sample["sequence_nll"] != sum(sample["nll"])
            ):
                raise ValueError("inconsistent teacher-forced scores")
    x = c["foil"]["sequence_nll"] - c["genuine"]["sequence_nll"]
    y = c["original"]["sequence_nll"] - c["substituted"]["sequence_nll"]
    if (x, y, (x + y) / 2) != (c["genuine_margin"], c["swapped_margin"], c["discrimination"]):
        raise ValueError("inconsistent payload discrimination")


def validate(record, *, plan=None):
    check(record)
    settings = Review(**record["settings"])
    validate_rehearsal(settings, record["rehearsal"])
    if (
        record["protocol"] != settings.identity
        or record["tier"] != settings.tier
        or record["gate_protocol"] is not settings.eligible
    ):
        raise ValueError("changed evaluation protocol")
    docs = record["documents"]
    keys = [(d["domain"], d["group"], d["document"], d["bytes"], d["labels"]) for d in docs]
    if (
        not docs
        or any(
            d["labels"] < 1
            or d["bytes"] < 1
            or not math.isfinite(d["nll"])
            or d["nll"] < 0
            or not 0 < d["seconds"] < math.inf
            for d in docs
        )
        or len({d["group"] for d in docs}) != len(docs)
        or fingerprint(keys) != record["documents_id"]
    ):
        raise ValueError("inconsistent language documents")
    roots = record["roots"]
    families = SUPPORT if settings.split == "support" else FAMILIES
    order = [(family, i) for family in families for i in range(settings.roots)]
    if [(r["family"], r["index"]) for r in roots] != order:
        raise ValueError("missing, duplicated or reordered roots")
    frozen = []
    for root in roots:
        info = {key: root[key] for key in ("scenario", "index", "family", "requests")}
        if [[r["member"], r["condition"], r["required"]] for r in root["rows"]] != info["requests"]:
            raise ValueError("unexpected presentations")
        validate_contrast(root)
        if (
            root["family"] in ("register", "edit", "fork")
            and type(root.get("changed_target")) is not bool
        ):
            raise ValueError("missing edit stratum")
        for row in root["rows"]:
            auto = row["condition"] == "autonomous"
            invoked = row["called"] or row["condition"] == "marker"
            if (
                row["joint"]
                != (
                    auto
                    and row["required"]
                    and row["called"]
                    and row["computed"]
                    and row["exact"]
                    and row["stopped"]
                )
                or row["computed"]
                and (not row["valid"] or not row["required"])
                or row["valid"] != (row["status"] == "ok")
                or row["status"] not in (None, "ok", "overflow", "unavailable", "invalid")
                or invoked != (row["status"] is not None)
                or invoked != (row["tape"] is not None)
                or row["computed"] != (row["equivalent"] in AGREEMENT)
                or row["robust"] != (row["computed"] and row["equivalent"] in VALID)
                or row["clean"] != (auto and not row["called"] and row["exact"])
                or not 0 < row["seconds"] < math.inf
                or row["called"]
                and not auto
                or row["exact"]
                and not row["stopped"]
                or row["stopped"] != (row["stop"] == "turn")
                or (row["writer"] is not None)
                != (row["required"] and (row["called"] or row["condition"] == "marker"))
                or not 0 <= row["marker"] <= 1
                or not 0 <= row["turn"] <= 1
                or not math.isfinite(row["margin"])
            ):
                raise ValueError("inconsistent trajectory grade")
        frozen.append(info)
    if fingerprint(frozen) != record["panel"] or (
        plan is not None and frozen != [metadata(x) for x in plan]
    ):
        raise ValueError("mismatched panel")
    result = summarize(roots, docs)
    if (
        result != record["summary"]
        or set(result["primary"]) != set(OUTCOMES if settings.split == "support" else PRIMARY)
        or any(v["total"] != settings.roots for v in result["primary"].values())
    ):
        raise ValueError("invalid score or denominator")
    return result


def envelope(binding, settings, roots, documents, *, rehearsal=None):
    keys = [(d["domain"], d["group"], d["document"], d["bytes"], d["labels"]) for d in documents]
    ordered = [{k: r[k] for k in ("scenario", "index", "family", "requests")} for r in roots]
    receipt = sign(
        dict(
            binding=binding,
            settings=asdict(settings),
            protocol=settings.identity,
            tier=settings.tier,
            gate_protocol=settings.eligible,
            panel=fingerprint(ordered),
            documents_id=fingerprint(keys),
            roots=roots,
            documents=documents,
            rehearsal=rehearsal,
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
    if before["settings"]["split"] != after["settings"]["split"] or before["tier"] != after["tier"]:
        raise ValueError("unmatched splits or tiers")
    if all(before["settings"][k] != after["settings"][k] for k in ("depth", "message")):
        raise ValueError("a comparison can change only one inference factor")
    cross_setting = before["settings"] != after["settings"]
    if cross_setting and before["binding"]["checkpoint"] != after["binding"]["checkpoint"]:
        raise ValueError("cannot change checkpoint and depth or message simultaneously")
    if (before["rehearsal"] or {}).get("inputs") != (after["rehearsal"] or {}).get("inputs"):
        raise ValueError("recurrent calibration sample changed")
    pairs = {key: [] for key in a["primary"]}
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
        discrimination=intervals(margins, "contrast") if margins else None,
        changes=changed,
        decoding_seconds=b["decoding_seconds"] - a["decoding_seconds"],
    )


def minimums(stage):
    if type(stage) is not int or stage not in range(4):
        raise ValueError("unknown curriculum stage")
    minimum = dict(copy=48, echo=16, substitution=PAIRS[stage])
    if stage >= 1:
        minimum.update(actions=48, computation=32)
    if stage >= 2:
        minimum.update(edited=16, joint_edits=8, transition=32, invariance=56)
    if stage == 3:
        minimum.update(integrated=8)
    return minimum


def gates(record, stage, previous=None):
    """Scientific predicates only. Runtime admission separately requires verified recovery."""
    results = validate(record)
    if not Review(**record["settings"]).eligible:
        raise ValueError("stage gates require a full native Standard development review")
    minimum = minimums(stage)
    flags = {k: results["primary"][k]["hits"] >= n for k, n in minimum.items()}
    taught = results["competency"]
    copy = taught["copy"]["core"]
    echo = taught["echo"]["core"]

    def signs(name):
        return all(taught[name]["solved"][k] > 0 for k in ("positive", "negative"))

    flags.update(
        foundational_copy=copy["total"] == 41 and copy["hits"] >= 31,
        foundational_echo=echo["total"] == 40 and echo["hits"] >= 10,
        substitution_signs=signs("substitution"),
        substitution_lengths=taught["substitution"]["lengths_solved"] >= (2 if stage == 0 else 3),
        both_signs=signs("echo"),
        several_lengths=taught["echo"]["lengths_solved"] >= 3,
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
    return dict(
        minimum=minimum,
        criteria=flags,
        passed=all(flags.values()),
        eligible=all(flags.values()) and stage < 3,
    )


def scope(config, corpus, review, *, parent=None):
    """Bind actual replenishment and target denominators before a model is loaded."""
    from cahokia.compute.decimal import DecimalEngine
    from collections import Counter

    from .state import rehearsal_cases

    required = []
    plans = panel(config, corpus.tokenizer, DecimalEngine(), review, proven=required)
    if required:
        from .transfer import confirm

        if not parent:
            raise ValueError("support panels require authenticated exposure")
        confirm(*parent, required)
    totals = Counter()
    docs = []
    for domain, group_id, document, size, ids in corpus.documents():
        if review.language_limit is not None and totals[domain] >= review.language_limit:
            continue
        totals[domain] += 1
        docs.append((domain, group_id, document, size, len(ids) - 1))
    return dict(
        tier=review.tier,
        familiar_prefix=fingerprint(required) if required else None,
        rehearsal=rehearsal_cases(config, corpus, DecimalEngine())[2] if review.rehearsal else None,
        protocol=review.identity,
        gate_protocol=review.eligible,
        roots=len(plans),
        presentations=sum(len(s.requests) for s in plans),
        panel=fingerprint([metadata(s) for s in plans]),
        documents_id=fingerprint(docs),
        groups=dict(totals),
        labels=sum(x[4] for x in docs),
    )


def verify_scope(record, expected):
    if (record["rehearsal"] or {}).get("inputs") != expected["rehearsal"]:
        raise ValueError("unexpected rehearsal scope")
    if any(
        record[key] != expected[key]
        for key in ("protocol", "tier", "gate_protocol", "panel", "documents_id")
    ) or (
        len(record["roots"]) != expected["roots"]
        or record["summary"]["presentations"] != expected["presentations"]
        or record["summary"]["language"]["pooled"]["labels"] != expected["labels"]
        or {d: v["groups"] for d, v in record["summary"]["language"].items() if d != "pooled"}
        != expected["groups"]
    ):
        raise ValueError("realized review differs from its approved protocol and denominators")
