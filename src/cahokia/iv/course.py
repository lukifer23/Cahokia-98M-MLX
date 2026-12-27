"""Seal a single fresh trajectory and choose exposure once from measured Metal work."""

from dataclasses import asdict, replace
from importlib import metadata
import math
import statistics
import sys

import mlx.core as mx
from mlx.utils import tree_map

from cahokia.compute.program import DIGEST
from cahokia.iii.config import DOC, fingerprint
from . import instruction
from .batch import TERMS, AUX
from .campaign import AUTHORITY, ROOT, file_hash, home
from .checkpoint import checked, publish
from .corpus import Corpus, verify_corpus, work, NATURAL, TILE
from .material import verify_material
from .objectives import structured, natural
from .schedule import MAX_TEXT, DEFAULT_TEXT, Cursor, phases
from .spec import Config
from .training import prepare

RESTART = 32
QUALIFY = 512
SAVE_SECONDS = 300
SAVE_STEPS = 256
BUDGET_RESERVE = 34 * 3600
SOFTWARE = ("mlx", "mlx-metal", "numpy", "tokenizers", "wasmtime", "pyarrow")


def environment():
    return dict(
        packages={name: metadata.version(name) for name in SOFTWARE},
        python=sys.version.split()[0],
        lock=file_hash(ROOT / "uv.lock"),
    )


def inputs(tick):
    corpus = Corpus(verify_corpus(tick))
    material = verify_material(tick, corpus.receipt["identity"])
    schedule = instruction.verify(corpus, tick)
    return corpus, material, schedule


def lineage(owner, host, corpus, material, schedule, *, historical_revision=None):
    if owner.dirty:
        raise ValueError("production requires an immutable, clean checkout")
    checks = checked(home() / "engineering.json")
    expected = dict(
        corpus=corpus.receipt["identity"],
        material=material["identity"],
        instruction=schedule["identity"],
        host=host,
        familiar=checked(home() / "familiar.json")["identity"],
    )
    if any(checks[k] != v for k, v in expected.items()) or checks["clocks"] != Cursor().clocks:
        raise ValueError("unqualified data, device or optimizer")
    path = home() / "lineage.json"
    definition = dict(
        **expected,
        architecture=asdict(Config()),
        authority=fingerprint(AUTHORITY),
        environment=environment(),
        revision=owner.rev if historical_revision is None else historical_revision,
        wasm=DIGEST,
        engineering=checks["identity"],
        practical=file_hash(home() / "practical.json"),
        restart=RESTART,
        qualification=QUALIFY,
        origin="fresh",
        capacity=checks["capacity"],
    )
    if path.exists():
        line = checked(path)
        if line["identity"] != fingerprint(definition):
            raise ValueError("the production lineage changed")
        return line
    if historical_revision is not None:
        raise ValueError("missing original trajectory")
    if any((home() / k).exists() for k in ("head.json", "work.sqlite3", "rolls")):
        raise ValueError("a trajectory already exists")
    return publish(path, definition)


def provisional(corpus):
    n = min(DEFAULT_TEXT, corpus.receipt["order"]["batches"])
    if n < TILE * 100:
        raise ValueError("insufficient natural material")
    return dict(
        target=n, qualified=False, stage="pretraining", last_health=0, totals={}, reviews=[]
    )


def stages(target):
    return (
        ("opening", math.ceil(target / 10)),
        ("main", min(math.ceil(283_000_000 / NATURAL), math.ceil(target * 0.4))),
        ("late", math.ceil(0.7 * target)),
        ("pretrained", target),
    )


def due(cursor, run):
    if not run["qualified"]:
        return None
    if run["stage"] == "supervised":
        return None
    for name, text in stages(run["target"]):
        if cursor.text >= text and name not in run["reviews"]:
            if name == "pretrained" and cursor.events != sum(phases(run["target"])):
                return None
            return name
    return None


def plan(owner, journal, corpus, line):
    path = home() / "exposure.json"
    if path.exists():
        spec = checked(path)
        if spec["lineage"] != line["identity"] or journal.position != QUALIFY:
            raise ValueError("invalid target decision")
        return spec
    if journal.position != QUALIFY:
        raise ValueError("wrong qualification position")
    reports = list(reversed(list(journal.history())))
    recent = [x for x in reports if not x["cold"] and x["update"] > RESTART]
    natural_rows = [x for x in recent if x["stream"] == "text"]
    event_rows = [x for x in recent if x["stream"] == "event"]
    if not event_rows or not natural_rows:
        raise ValueError("no warm work")
    active = (
        "embedding",
        "shared",
        "outer",
        "clock",
        "decoder",
        "action",
        "reader",
        "bridge",
        "memory",
        "binding",
        "compare",
        "answer.gain",
        "answer.output",
        "answer.route",
        "interface.carry",
        "interface.periods",
        "prefix",
    )
    seen = {k: max(r["gradients"].get(k, 0) for r in reports) for k in active}
    if not all(v > 0 for v in seen.values()):
        raise ArithmeticError("inactive paths " + str([k for k, v in seen.items() if v <= 0]))
    if not any(r.get("inactive_verified") for r in reports):
        raise ValueError("inactive event state was not verified")

    def mean(rows, field):
        return statistics.fmean(r[field] for r in rows)

    text = mean(natural_rows, "synchronized")
    event = mean(event_rows, "synchronized")
    # Account for measured shape cost growth. Use the production optimizer time once.
    checks = checked(home() / "engineering.json")
    probes = checks["gradients"]
    longer = [r for r in probes if r["stream"] == "text" and r["context"] == 2048 and not r["cold"]]
    if longer and checks["capacity"] >= 2048:
        text = max(text, mean(longer, "seconds") + mean(natural_rows, "optimizer"))
    capacity = min(MAX_TEXT, corpus.receipt["order"]["batches"])
    # Include the intensive phases and hold a further 12% for longer contexts,
    # saves, supervision overhead and changing throughput. Reserve is excluded here.
    forecast = (text + event * sum(phases(capacity)) / capacity) * 1.12
    left = owner.left
    n = min(capacity, (int(left / forecast) + len(natural_rows)) // TILE * TILE)
    if n < TILE * 100:
        raise TimeoutError("insufficient mixed time")
    prior = natural_rows[:64]
    later = natural_rows[-64:]
    result = dict(
        target=n,
        labels=n * NATURAL,
        phases=list(phases(n)),
        source=QUALIFY,
        lineage=line["identity"],
        remaining=left,
        text_seconds=text,
        event_seconds=event,
        mean_planning_seconds=forecast,
        peak=max(r["peak"] for r in reports),
        active=seen,
        early_loss=mean(prior, "loss"),
        late_loss=mean(later, "loss"),
        event_early=mean(event_rows[:16], "loss"),
        event_late=mean(event_rows[-16:], "loss"),
        clipped=sum(r["clip"] < 1 for r in reports),
        application_seconds=sum(r["synchronized"] for r in reports),
    )
    if (
        result["late_loss"] >= result["early_loss"]
        and result["event_late"] >= result["event_early"]
    ):
        raise ArithmeticError("neither objective is learning")
    return publish(path, result)


class Course:
    def __init__(self, corpus, schedule, capacity):
        self.corpus = corpus
        self.schedule = schedule
        self.capacity = capacity

    def item(self, cursor, run):
        target = run["target"]
        if run["stage"] == "supervised":
            return instruction.next_post(cursor, target, self.schedule)
        item = cursor.next(target, long_context=self.capacity)
        if self.capacity >= 8192 and item and item.context == 4096 and item.index % 4 == 1:
            name, offset, _ = work(item.index)
            k = offset * NATURAL
            # Require 4096 real preceding context tokens of this document.
            if k >= NATURAL and not (self.corpus.pages[name][k - NATURAL : k + 1024] == DOC).any():
                item = replace(item, context=8192)
        return item

    def prepare(self, cursor, run):
        item = self.item(cursor, run)
        if item is None:
            return None
        examples = (
            instruction.batch(self.schedule, item.index) if item.stream == "instruction" else None
        )
        return prepare(self.corpus, item, examples=examples, repair=run.get("repair"))


def continuation(model, data):
    """Check the first next microbatch numerically without an update or RNG advance."""
    if data is None:
        return None
    item = data.item
    batch = tree_map(mx.array, data.batches[0])
    text = item.stream in ("text", "replay")
    names = ("natural",) if text else (*TERMS, *AUX)
    denom = mx.array([max(1, data.counts.get(k, 0)) for k in names], mx.float32)
    if text:
        value, stats = natural(model, batch, item.depth, denom)
    else:
        value, stats = structured(
            model, batch, item.depth, denom, instruction=item.stream == "instruction"
        )
    numbers = [value.item(), *stats.tolist()]
    if not all(map(math.isfinite, numbers)):
        raise ArithmeticError("nonfinite next-batch continuation")
    return dict(work=data.identity, objective=numbers[0], terms=numbers[1 : len(names) + 1])


def check_continuation(model, data, expected):
    actual = continuation(model, data)
    if expected is None or actual is None:
        if actual != expected:
            raise ValueError("terminal work changed")
        return
    if actual["work"] != expected["work"]:
        raise ValueError("restored work differs")
    a, b = ([v["objective"], *v["terms"]] for v in (actual, expected))
    if not all(
        math.isclose(x, y, rel_tol=0.0002, abs_tol=0.0001) for x, y in zip(a, b, strict=True)
    ):
        raise ArithmeticError("numerical continuation outside tolerance")
