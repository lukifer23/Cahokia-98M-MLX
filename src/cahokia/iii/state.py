"""Pure host state machine for one continuous III history. No implicit replay."""

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import math

from .artifacts import SHA, sign, check
from .batch import Batch, group, check_period, period
from .schedule import Cursor, rate_fraction

RUN = "cahokia-iii"
FORMAT = "iii-boundary-v1"
OPENING_LIMIT = 64
OPENING_INDEX = 10**12


def opening_batch(config, tokenizer, engine):
    """Dedicated verified repetition set, never counted as fresh broad events."""
    rows = []
    retries = Counter()
    for j in range(config.training.event_rows // 4):
        family = ("echo", "action", "register", "integrated")[j % 4]
        examples, replaced = group(config, tokenizer, engine, "train", family, OPENING_INDEX + j)
        retries.update(replaced)
        rows.extend(examples)
    return Batch(2, tuple(rows), dict(retries))


def rehearsal_cases(config, corpus, engine):
    """Use the same shifted text and four opening rows at every declared depth."""
    from .config import fingerprint

    opening = opening_batch(config, corpus.tokenizer, engine)
    selected = []
    for family, member in (
        ("echo", "0"),
        ("action", "get0"),
        ("action", "use0"),
        ("register", "base"),
    ):
        selected.append(
            next(
                ex
                for ex in opening.examples
                if ex.event.family == family and ex.event.member == member
            )
        )
    x, y = corpus.batch(0, 128, 128)
    text = x[0] + y[0][-1:]
    key = fingerprint([text, [asdict(ex) for ex in selected]])
    return text, tuple(selected), key


@dataclass(frozen=True)
class Progress:
    cursor: Cursor = Cursor()
    opening: int = 0
    initial_loss: float | None = None
    calibration: str | None = None
    qualified: bool = False
    exposure: dict = field(default_factory=dict)
    period_exposure: dict = field(default_factory=dict)
    advances: tuple = ()
    validation_seconds: float = 0.0

    @property
    def update(self):
        return self.opening + self.cursor.update

    @classmethod
    def parse(cls, raw):
        return cls(**{**raw, "cursor": Cursor(**raw["cursor"]), "advances": tuple(raw["advances"])})

    def validate(self, config, total, expected):
        t = config.training
        if (
            type(self.opening) is not int
            or not 0 <= self.opening <= OPENING_LIMIT
            or type(self.qualified) is not bool
            or type(expected) is not int
            or (self.qualified and self.opening < 2)
            or (not self.qualified and self.cursor.update)
            or (self.opening and self.initial_loss is None)
            or (
                self.calibration is not None
                and (
                    not isinstance(self.calibration, str)
                    or not SHA.fullmatch(self.calibration)
                    or self.initial_loss is None
                )
            )
            or (
                self.initial_loss is not None
                and (not math.isfinite(self.initial_loss) or self.initial_loss <= 0)
            )
            or self.validation_seconds < 0
            or not math.isfinite(self.validation_seconds)
            or total < t.text_targets
            or total % t.text_targets
            or len(self.advances) != self.cursor.stage
        ):
            raise ValueError("invalid opening, stage or validation state")
        self.cursor.validate(config, expected_update=expected - self.opening)
        origin = Cursor()
        for item in self.advances:
            if not SHA.fullmatch(item["review"]):
                raise ValueError("missing transition evidence")
            end = replace(origin, text_steps=item["text"], event_steps=item["events"]).validate(
                config
            )
            origin = end.transition(config, total)
        if (origin.text_steps, origin.event_steps) != (
            self.cursor.start_text,
            self.cursor.start_event,
        ):
            raise ValueError("unverified phase origin")
        from .schedule import BANDS

        if 100 * self.cursor.text_steps * t.text_targets > total * BANDS[self.cursor.stage][1]:
            raise ValueError("stage budget exceeded")
        n = (self.cursor.event_steps - self.cursor.start_event) % period(config)
        if (
            any(
                type(v) is not int or not 0 <= v <= self.exposure.get(k, 0)
                for k, v in self.period_exposure.items()
            )
            or self.period_exposure.get("rows", 0) != n * t.event_rows
        ):
            raise ValueError("inconsistent partial supervision period")
        tally = Counter(self.exposure)
        if (
            any(type(k) is not str or type(v) is not int or v < 0 for k, v in self.exposure.items())
            or tally["natural"] != self.cursor.text_steps * t.text_targets
            or tally["rows"] != self.cursor.event_steps * t.event_rows
            or tally["opening/rows"] != self.opening * t.event_rows
        ):
            raise ValueError("inconsistent exposure")
        for prefix in ("", "opening/"):
            rows = tally[prefix + "rows"]
            if (
                tally[prefix + "routing"] + tally[prefix + "returns"] - tally[prefix + "calls"]
                != rows
                or sum(v for k, v in tally.items() if k.startswith(prefix + "depth/")) != rows
                or not rows <= tally[prefix + "assistant"] <= rows * t.event_length
            ):
                raise ValueError("inconsistent procedural labels")
        return self

    def scheduled(self, config, total):
        if not self.qualified:
            if self.opening >= OPENING_LIMIT:
                return None
            return "opening", self.opening, 2
        if self.cursor.at_cap(config, total):
            return None
        return self.cursor.next(config)

    def fraction(self, config, total):
        if self.scheduled(config, total) is None:
            raise ValueError("no further step authorized within phase")
        return rate_fraction(config, self.cursor, total, opening=self.opening)

    def applied(self, config, total, receipt):
        schedule = self.scheduled(config, total)
        if schedule is None:
            raise ValueError("no work at this boundary")
        stream, _, depth = schedule
        if (
            receipt["update"] != self.update + 1
            or receipt["depth"] != depth
            or receipt["stream"] != ("event" if stream == "opening" else stream)
            or receipt["lr_fraction"] != self.fraction(config, total)
        ):
            raise ValueError("unexpected optimizer update")
        data = Counter(self.exposure)
        prefix = "opening/" if stream == "opening" else ""
        data.update({prefix + k: v for k, v in receipt["exposure"].items()})
        cursor = self.cursor if stream == "opening" else self.cursor.applied(config)
        cell = Counter(self.period_exposure)
        if stream == "event":
            cell.update(receipt["exposure"])
            if (cursor.event_steps - cursor.start_event) % period(config) == 0:
                check_period(cursor.stage, cell)
                cell.clear()
        after = replace(
            self,
            period_exposure=dict(cell),
            opening=self.opening + int(stream == "opening"),
            cursor=cursor,
            exposure=dict(data),
        )
        return after.validate(config, total, receipt["update"])

    def advance(self, config, total, review):
        if not self.qualified or not SHA.fullmatch(review):
            raise ValueError("unqualified advance")
        advance = dict(text=self.cursor.text_steps, events=self.cursor.event_steps, review=review)
        return replace(
            self,
            cursor=self.cursor.transition(config, total),
            advances=(*self.advances, advance),
            period_exposure={},
        ).validate(config, total, self.update)


def overfit(initial, current, steps):
    """Opening engineering predicate. No inference or transfer claim."""
    return steps >= 4 and 0 <= current <= min(1.0, 0.20 * initial)


def boundary(
    config,
    run,
    progress,
    *,
    parent,
    decision,
    ledger,
    digests,
    rates,
    probe,
    reason,
    chain,
    witness=None,
):
    progress.validate(config, run["targets"], progress.update)
    seen = progress.exposure
    return sign(
        dict(
            format=FORMAT,
            phase="iii",
            run=RUN,
            lineage=run["identity"],
            update=progress.update,
            progress=asdict(progress),
            parent=parent,
            targets_seen=sum(seen.get(k, 0) for k in ("natural", "opening/assistant", "assistant")),
            decision=decision,
            ledger=ledger,
            tensors=digests,
            rates=rates,
            next=probe,
            reason=reason,
            chain=chain,
            witness=witness,
        )
    )


def verify_boundary(config, run, state):
    check(run)
    check(state)
    if (
        state["format"] != FORMAT
        or state["run"] != RUN
        or state["lineage"] != run["identity"]
        or state["phase"] != "iii"
        or run["config"] != config.identity
        or not SHA.fullmatch(state["decision"])
        or not SHA.fullmatch(state["chain"])
        or (state["parent"] is None) != (state["update"] == 0)
        or (state["parent"] is not None and not SHA.fullmatch(state["parent"]))
        or type(state["ledger"]) is not int
        or state["ledger"] < 1
        or len(state["rates"]) != 3
        or not all(x > 0 and math.isfinite(x) for x in state["rates"])
        or set(state["tensors"]) != {"model", "optimizer"}
        or not all(SHA.fullmatch(v) for v in state["tensors"].values())
    ):
        raise ValueError("incompatible III generation")
    progress = Progress.parse(state["progress"]).validate(config, run["targets"], state["update"])
    witness = state["witness"]
    if state["reason"] == "qualified":
        if (
            not progress.qualified
            or progress.update != progress.opening
            or not witness
            or set(witness) != {"leg", "restore", "final"}
            or witness["leg"] not in (0, 1)
            or not SHA.fullmatch(witness["restore"])
            or not overfit(progress.initial_loss, witness["final"], progress.opening)
        ):
            raise ValueError("missing opening qualification evidence")
    elif witness is not None or (progress.qualified and progress.update == progress.opening):
        raise ValueError("unexpected qualification boundary")
    seen = progress.exposure
    if state["targets_seen"] != sum(
        seen.get(k, 0) for k in ("natural", "assistant", "opening/assistant")
    ):
        raise ValueError("applied target mismatch")
    schedule = progress.scheduled(config, run["targets"])
    probe = state["next"]
    if schedule is None:
        if probe is not None:
            raise ValueError("unexpected continuation beyond stage")
    elif (
        tuple(probe["schedule"]) != schedule
        or not SHA.fullmatch(probe["work"])
        or not math.isfinite(probe["loss"])
        or probe["fraction"] != progress.fraction(config, run["targets"])
    ):
        raise ValueError("resume probe or schedule mismatch")
    return progress
