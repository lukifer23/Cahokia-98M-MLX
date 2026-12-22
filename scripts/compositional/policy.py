"""The operator's fixed receipt, limits and permitted ordering after III.2 closed."""

from datetime import datetime
from math import isfinite

from cahokia.campaign import iii_available
from cahokia.iii.accounting import budget
from cahokia.iii.artifacts import sign
from scripts.binding.storage import MAXIMUM
from scripts.deliberation import spec
from scripts.retention.book import Job

VERSION = "compositional-v1"
RECEIVED = 1797973340
OPERATOR_END = RECEIVED + 30 * 3600
DEADLINE = min(OPERATOR_END, 1798059740)
ACTIVE = 79200
TAIL = 465
PREFIX = "685655831bbe1292771746bb111d6f8ebea97844ddb2789445d3e98468c74c8f"
PREVIOUS = "e5f13c1f2626eef2acaf8a6656dfa01b26a3b18c269768f933d07463e2000aee"
REVISION = "298bbff278a5c3d46d45ad2fb93d0d6529102e16"
VERIFIED = "bfb959c2e61659497eb72679568bad22bcfb9ecdfc434a77bdc416988c903ac5"
LINEAGE = "3cd3a796ea88ec893bb00e2ce90b25a6e1b1b8cb3685157c82b1b73a719bdf9a"
ORIGIN = "a0c8e6d44ce74cb34ecae304a453dce55f525791c9cb27d6a92ca8d540d569c2"
COMPARATOR = "741905a59353bddb3a23ab5b6575ae2c687957e52a489e6e7b6e35f256cc2505"
MODEL = "fff2ab17e6f49f7ece062d3b66fd279f419948df1cef2d433b13f655702826a0"
OPTIMIZER = "000e3983a96a38bf9a8dfe30a5735dd87c35b26faaba491f0f0e5e662fff8f2b"
COVER = spec.BASE + 128
SLICES = (62761, spec.END)
DELEGATE = "automated inspection under operator delegation"
PRE = ("prepare", "fork", "baseline", "qualify")
POST = ("review", "probe", "research", "fresh-previous", "fresh-candidate", "verify")
ANALYSIS = "iii-confluence-analysis"
REVIEW = "iii-confluence-review"
VERIFY = "iii-confluence-verify"

# The complete remaining terminal ticket maxima, plus time to settle and close.
TERMINAL = dict(zip(POST, (3600, 3600, 4800, 3600, 3600, 3000), strict=True))
RESERVE = sum(TERMINAL.values()) + 600
JOBS = {
    "prepare": Job("iii-audit", 3600, RESERVE + 42000),
    "fork": Job(VERIFY, 1800, RESERVE + 40400),
    "baseline": Job(REVIEW, 3600, RESERVE + 37000),
    "qualify": Job("iii-qualify", 1500, RESERVE + 35000),
    "train": Job("iii-train", 21600, RESERVE),
    "repair": Job(VERIFY, 1200, RESERVE),
    **{
        name: Job(
            REVIEW if name == "review" else VERIFY if name == "verify" else ANALYSIS,
            cap,
            600 + sum(TERMINAL[k] for k in POST[POST.index(name) + 1 :]),
        )
        for name, cap in TERMINAL.items()
    },
}


def receipt():
    if (
        MAXIMUM != 52580963840
        or spec.END != 76369
        or spec.START.next(spec.config()) != ("text", 18823, 1)
    ):
        raise ValueError("different allocation, goal or origin schedule")
    return sign(
        dict(
            assignment="Cahokia III.3 — Compositional Generalization",
            received=RECEIVED,
            operator_deadline=OPERATOR_END,
            cutoff=DEADLINE,
            charged_limit=ACTIVE,
            maximum_allocated=MAXIMUM,
            prior_ledger=TAIL,
            prior_digest=PREFIX,
            closed_registration=PREVIOUS,
            verification=VERIFIED,
            historical_executable=REVISION,
            migration_source=spec.TRANSITION,
            origin=ORIGIN,
            comparator=COMPARATOR,
            stage=1,
            successors=1,
            start=spec.BASE,
            endpoint=spec.END,
            natural=spec.FINAL.text_steps * 4096,
            approval=DELEGATE,
            protected=False,
            continuation=False,
        )
    )


def history(rows):
    prefix = [r for r in rows if r["id"] <= TAIL]
    if budget(prefix)["digest"] != PREFIX or prefix[-1]["outcome"] != "completed":
        raise PermissionError("different campaign through the III.2 terminal receipt")
    return prefix


def clock(rows, now, seconds=0, reserve=0):
    """Count failures, reserve a heartbeat on an abandoned row, never reset on restart."""
    if (
        not isfinite(now)
        or now < RECEIVED
        or any(type(v) is not int or v < 0 for v in (seconds, reserve))
    ):
        raise ValueError("invalid III.3 clock")
    last, spent, padding = RECEIVED, 0.0, 0
    for i, r in enumerate((a for a in rows if a["id"] > TAIL), TAIL + 1):
        at = datetime.fromisoformat(r["start_utc"]).timestamp()
        cost = r["seconds"]
        if (
            i != r["id"]
            or not last <= at < DEADLINE
            or padding
            or cost is not None
            and (not isfinite(cost) or cost < 0)
        ):
            raise ValueError("unaccounted interval")
        if r["finish_utc"] is None:
            padding = 15
        else:
            last = datetime.fromisoformat(r["finish_utc"]).timestamp()
            if cost is None or not at <= last <= DEADLINE:
                raise ValueError("missing charge or late closure")
        spent += cost or 0
    remaining = ACTIVE - spent - padding
    if seconds and (remaining < seconds + reserve or now + seconds + reserve + 90 >= DEADLINE):
        raise TimeoutError("ticket or closing reserve exceeds III.3 authority")
    return dict(
        spent=spent, interrupted_reserve=padding, left=remaining, elapsed_left=DEADLINE - now
    )


def next_job(done, boundary, intent=None):
    if "verify" in done:
        return None
    if intent:
        return "repair"
    for job in PRE:
        if job not in done:
            return job
    if boundary["durable"] < spec.END:
        return "train"
    return next(j for j in POST if j not in done)


def scope(job, seconds, prefix, done, boundary, intent=None):
    """Bind the next step to the actual applied suffix and both existing III pools."""
    j = JOBS[job]
    start = boundary["applied"]
    end = (
        COVER
        if job == "qualify"
        else next((n for n in SLICES if n > start), spec.END)
        if job == "train"
        else start
    )
    if (
        next_job(done, boundary, intent) != job
        or type(seconds) is not int
        or not 120 <= seconds <= j.cap
        or not spec.BASE <= boundary["durable"] <= start <= end <= spec.END
        or len(boundary["tail"]) != start - boundary["durable"]
        or job in PRE[:-1]
        and start != spec.BASE
        or job in POST
        and boundary["durable"] != spec.END
        or seconds > iii_available(j.phase, prefix)
        or prefix["remaining_seconds"] < seconds + j.reserve
        or prefix["other_remaining_seconds"]
        < min(j.reserve, RESERVE) + (0 if job in ("train", "qualify") else seconds)
    ):
        raise PermissionError("ineligible work, schedule or assessment reserve")
    return start, end
