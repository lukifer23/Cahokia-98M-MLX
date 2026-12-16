"""Read-only replay of the sealed through-429 experiment and the new fork."""

from dataclasses import dataclass
from pathlib import Path
import json
import os
import tempfile

from cahokia.iii.accounting import budget, entries
from cahokia.iii.artifacts import check, read_json, root, sha, sign, sync, write_json
from cahokia.iii.config import canonical, fingerprint
from cahokia.iii.protocol import validate, verify_scope, gates
from cahokia.iii.provenance import binding, validate_run
from cahokia.iii.snapshots import FILES, inspect
from cahokia.iii.state import verify_boundary, boundary
from scripts.confluence_analysis import managed, endpoint, audit
from scripts.confluence_next import admit, elementary, recipe
from .curriculum import VERSION
from .material import BASE, END

START = 1797445100
DEADLINE = START + 8 * 3600
LIMIT = 6 * 3600
TAIL = 429
ORIGIN = "3a06cf54300806dc48d7b526b4d96b4eeb772959"
PREFIX = "9a574bf4ad0e395880f926d6f75c4c52271dcb257faed8f2c5637b587c41721e"
CORRECTION = "921fcf3d77ae73eae30c6ba57dfdf27b63432f4c45f505684aa2ede47876aec4"
ANCESTOR = "f940ff32819340269d6bb8e8b1a5c22c894c127875eb0266d1e317400db90aa3"
REVIEW = "7321e7ff526e1db21be2b59dfaac8997093b88adb52c9892cf7f291902c0dafa"
TENSORS = dict(
    model="9183092b93576e39667572e1f1a1dcf3fd3f0b5f0f4d412fe8710c8066079002",
    optimizer="7d41e2ef4ba0ab40fed9df99e0126108e7e3ed1e0dafe44a3c24c3ae27bc0284",
)
CONTROL = "d86e281ddfab4332655e39f3f555f8da8a1072d63625ab2ba32d3960d0a74177"
PREVIOUS = "daf9663b8c1746eff36f3f34f7e4271ee6b22e03f702fca69a18ea695e1b807c"
ASSESSMENT = "cd0c4a63930fc2e275eef39ef1237943e6464c050fc6e8e0ff5b3e85bbf299e9"
WINDOW = sign(
    dict(
        version=VERSION,
        start=START,
        deadline=DEADLINE,
        limit=LIMIT,
        origin=ORIGIN,
        after=TAIL,
        ledger=PREFIX,
        parent=CORRECTION,
        control=CONTROL,
        end=END,
        project_max=48285996544,
    )
)
BASE_PATH = Path(__file__).resolve().parents[2]


def wire(data):
    return json.loads(canonical(data))


def home():
    return root("runs", VERSION)


def folder():
    path = home() / "candidate"
    if path.resolve() != path:
        raise ValueError("redirected candidate")
    return path


def protocol():
    return sha(BASE_PATH / "docs/iii/RETENTION.md")


def sources():
    package = Path(__file__).parent
    return {
        **managed.sources(),
        **{"retention/" + f.name: sha(f) for f in sorted(package.glob("*.py"))},
    }


def original(rows):
    old = [r for r in rows if r["id"] <= TAIL]
    if budget(old)["digest"] != PREFIX:
        raise ValueError("ledger prefix through 429 changed")
    _, chain, done = managed.history(old)
    if (
        done.get("review-elementary") != TAIL
        or chain["429"] != "2743688b93d66d6c2613806ca5f9b776b24e184c6a2f6c85f2dca23c8cc94d8d"
    ):
        raise ValueError("unverified elementary control")
    return done


@dataclass(frozen=True)
class Baseline:
    refs: dict
    corpus: object
    selector: dict
    source: endpoint.Source
    old: dict
    initial: object
    promotion: dict
    control: endpoint.Source
    rows: tuple
    plans: dict
    trail: object

    def describe(self):
        return dict(
            **{k: s.describe() for k, s in self.refs.items()},
            corrected=self.source.describe(),
            elementary=self.control.describe(),
            promotion=self.promotion["identity"],
            first=self.promotion["data"]["advanced"],
            targets=self.source.run["targets"],
            config=self.source.config.identity,
            data=self.source.run["data"],
            tokenizer=self.source.run["tokenizer"],
            selector=self.selector["identity"],
            inventory=self.source.config.model.summary(),
        )


def baseline():
    """Bound each historical traversal explicitly. Later ledger jobs belong to another release."""
    from scripts.confluence_next.assessment import verified_record

    done = original(entries())
    refs, corpus, archive = endpoint.matched()
    cfg = recipe.config()
    run, corrected, mat = admit.load_boundary(cfg, refs["parent"], archive, done, through=TAIL)
    admit.check_endpoint(corrected, run, cfg, refs["parent"], done)
    state = corrected.state
    review, details = verified_record(done, run, state)
    source = endpoint.Source(run, state, review, admit.folder(), cfg)
    if (
        state["identity"] != CORRECTION
        or state["tensors"] != TENSORS
        or run["identity"] != ANCESTOR
        or review["identity"] != REVIEW
        or inspect(source.pin, cfg, run, expected=CORRECTION) != state
        or cfg.model.summary()["parameters"] != 79968063
    ):
        raise ValueError("incorrect corrected parent or optimizer")
    decision = details["decision_result"]
    replay = audit.verify_decision(
        review, details["focus"], decision, refs["parent"].review, refs["control"].review
    )
    witness = managed.evidence(420)
    if (
        fingerprint(replay) != fingerprint(witness["data"]["standard"])
        or witness["data"]["exposure"]["chain"] != state["chain"]
        or witness["data"]["verified"] != CORRECTION
    ):
        raise ValueError("missing independent verification")
    initial = elementary.eligible(source, gates(review, 0), decision, replay)
    acceptance = dict(
        source=source.describe(),
        review_ledger=419,
        review=managed.evidence(419)["identity"],
        verified=witness["identity"],
        material=managed.evidence(416)["identity"],
        protocol=admit.policy(),
        cursor=vars(initial.cursor),
        rates=[0.0075, 0.0005],
        targets=944656384,
        control_rate=mat["control_rate"],
    )
    trail, promotion, plans = elementary.load(source, initial, acceptance, done, through=TAIL)
    elementary.closed(trail, plans)
    actual = trail.state
    path = elementary.folder()
    result = managed.evidence(TAIL)["data"]
    ticket = managed.ticket(TAIL)
    if (
        actual["identity"] != CONTROL
        or actual["parent"] != PREVIOUS
        or actual["update"] != END
        or result["review"] != ASSESSMENT
        or result["verified"] != CONTROL
        or inspect(path / "pins" / "overnight", cfg, run, expected=CONTROL) != actual
        or trail.describe() != ticket["boundary"]
        or result["chain"] != actual["chain"]
        or result["exposure"]["work_digest"] != fingerprint([r["work"] for r in trail.rows])
        or actual["progress"]["exposure"]["natural"] != 152215552
    ):
        raise ValueError("unmatched control")
    previous = check(read_json(path / "reviews" / (ASSESSMENT + ".json")), ASSESSMENT)
    validate(previous)
    verify_scope(previous, ticket["review"])
    if previous["binding"] != dict(binding(run, actual), ledger=TAIL, decision=ticket["identity"]):
        raise ValueError("unbound control evaluation")
    control = endpoint.Source(run, actual, previous, path, cfg)
    return Baseline(
        refs, corpus, archive, source, mat, initial, promotion, control, trail.rows, plans, trail
    )


def archive():
    """Reproduce the closing report with the original manager restricted to its exact history."""
    from scripts.confluence_analysis import (
        elementary_result as final,
        elementary_progress as progress,
    )
    from scripts.confluence_analysis.repair_result import aggregate

    b = baseline()
    cert = aggregate("promotion")
    recorded = aggregate("elementary-progress")
    if progress.collect(cert) != recorded or cert["result"] != b.promotion["identity"]:
        raise ValueError("different publication chain")
    done = original(entries())
    result = sign(
        dict(
            version=final.VERSION,
            training=final.applied(b.plans, b.trail, b.source, b.corpus, done, recorded),
            **final.evaluate(done, b.refs, b.source, b.trail, b.promotion),
        )
    )
    final.verify(result, cert, recorded)
    if result != aggregate("elementary-result"):
        raise ValueError("historical review changed")
    return result


def anchors(corrected, control):
    if (
        corrected["lineage"],
        corrected["checkpoint"],
        corrected["review"],
        corrected["update"],
        corrected["tensors"],
    ) != (ANCESTOR, CORRECTION, REVIEW, BASE, TENSORS) or (
        control["lineage"],
        control["checkpoint"],
        control["review"],
        control["update"],
    ) != (
        ANCESTOR,
        CONTROL,
        ASSESSMENT,
        END,
    ):
        raise ValueError("unrecognized matched ancestry")


def lineage(b, seal, plan):
    anchors(b.source.describe(), b.control.describe())
    check(seal)
    check(plan, seal["decision"])
    if plan["job"] != "seal" or plan["window"] != WINDOW["identity"] or seal["job"] != "seal":
        raise ValueError("wrong fork manifest")
    fields = dict(b.source.run)
    origin = fields.pop("identity")
    fields["experiment"] = dict(
        version=VERSION,
        window=WINDOW["identity"],
        origin=origin,
        parent=CORRECTION,
        parent_review=REVIEW,
        tensors=TENSORS,
        control=CONTROL,
        manifest=seal["identity"],
        selector=b.selector["identity"],
        protocol=plan["protocol"],
        source=plan["revision"],
        scripts=plan["scripts"],
    )
    return validate_run(b.source.config, sign(fields))


def initial_state(b, run, plan, i):
    source = b.source
    anchors(source.describe(), b.control.describe())
    s = source.state
    incoming = verify_boundary(source.config, source.run, s)
    return wire(
        boundary(
            source.config,
            run,
            incoming,
            parent=CORRECTION,
            decision=plan["identity"],
            ledger=i,
            digests=TENSORS,
            rates=s["rates"],
            probe=s["next"],
            reason="retention-fork",
            chain=s["chain"],
        )
    )


def fork_pin(b, run, plan, i):
    """Link only immutable tensor files. The new signed state and manifest have their own inodes."""
    state = initial_state(b, run, plan, i)
    parent = b.source.pin
    dest = folder() / "origins" / str(i)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.resolve() != dest:
        raise ValueError("existing fork origin")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".origin-") as tmp:
        staged = Path(tmp) / "fork"
        staged.mkdir()
        for k in FILES[:2]:
            os.link(parent / k, staged / k)
        write_json(staged / "state.json", state)
        write_json(
            staged / "complete.json", dict(format=1, files={k: sha(staged / k) for k in FILES})
        )
        if inspect(staged, b.source.config, run, expected=state["identity"]) != state:
            raise ValueError("incorrect incoming state")
        sync(staged)
        staged.rename(dest)
        sync(dest.parent)
    return state, dest


def same_review(before, after):
    """Exact scientific observations, excluding wall time and legitimate ancestry differences."""
    for review in (before, after):
        validate(review)

    def metrics(x):
        if isinstance(x, dict):
            return {k: metrics(v) for k, v in x.items() if k not in ("seconds", "decoding_seconds")}
        if isinstance(x, list):
            return [metrics(v) for v in x]
        return x

    for key in ("settings", "protocol", "panel", "documents_id", "documents", "roots", "rehearsal"):
        if metrics(before[key]) != metrics(after[key]):
            raise ValueError("different incoming Standard measurement: " + key)
    if gates(before, 0) != gates(after, 0):
        raise ValueError("incoming qualification changed")
