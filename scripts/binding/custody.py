"""Read the complete, immutable control. New authority never changes its cursor."""

from dataclasses import replace
import os
from pathlib import Path
import tempfile

from cahokia.iii.accounting import budget
from cahokia.iii.admission import item
from cahokia.iii.artifacts import check, read_json, root, sha, sign, sync, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.provenance import validate_run
from cahokia.iii.snapshots import FILES, inspect
from cahokia.iii.state import boundary, verify_boundary
from scripts import iii_extension_result as result, iii_extension_report as report
from scripts.retention import custody as prior, development, extension as ext
from .curriculum import VERSION
from .material import START, END, NATURAL, ORDER

BASE = Path(__file__).resolve().parents[2]
TAIL = 449
PREFIX = "dc6240493fa8662abc70154bee07d2a6a2546b27ad0e81f378f9ec329d1dee0d"
PARENT = "8e11146d6f1d159a5c7eb3b69e0008fc468084b2467fb4045579d18ea5507d14"
LINEAGE = "67ff2e60c64606fe1f0e3e22b840c9ffdad4f2aad67224674dd0b0eefc8a1f4b"
CONTROL = "9732218c5faacb46d799db8714581d724d1b36c92c7fd50ab549098ce0db1c95"
PREVIOUS = "8afb77fa3eafd3d4545a5af849707ab25c6d76a1bd8181da16b6d335dc91b63a"
RESULT = "0e923f7b502df6c1e374ddab86d8a30480312ef67e483cbd6b073e975b682ebb"
ORIGIN = "936809708131079d8decf328517ddb162c3b163c"


def folder():
    return root("runs", VERSION)


def sources():
    files = [
        *Path(__file__).parent.glob("*.py"),
        *(
            BASE / "scripts" / ("iii_extension_" + s + ".py")
            for s in ("analysis", "report", "result")
        ),
    ]
    return dict(
        inherited=fingerprint(prior.sources()),
        files={p.relative_to(BASE).as_posix(): sha(p) for p in files},
    )


def protocol():
    return sha(BASE / "docs/iii/BINDING.md")


def anchors(parent, control):
    if (
        parent["identity"] != PARENT
        or parent["lineage"] != LINEAGE
        or parent["update"] != START
        or control["identity"] != CONTROL
        or control["update"] != END
        or control["lineage"] != LINEAGE
        or control["parent"] != PREVIOUS
        or parent["next"]["schedule"] != ["text", 11283, 3]
        or parent["next"]["fraction"] != 1.0
        or parent["next"]["loss"] != 3.8006043434143066
        or parent["progress"]["exposure"]["natural"] != 152215552
    ):
        raise ValueError("wrong revised parent or extended control")


def historical(rows):
    pinned = [r for r in rows if r["id"] <= TAIL]
    if budget(pinned)["digest"] != PREFIX:
        raise ValueError("unrecognized ledger through 449")
    window = check(read_json(ext.folder() / "window.json"), report.WINDOW)
    if window != ext.authority(report.UTC_START, report.REVISION, prior.sources()):
        raise ValueError("wrong extension sources")
    signed = result.verify(check(development.publication(result.NAME), RESULT))
    x = ext.original(pinned)
    ext.replay(x, pinned, window)
    anchors(x.parent.state, x.trail.state)
    if (
        x.trail.pending
        or x.trail.partial
        or x.history.done != {"review": TAIL}
        or x.trail.state["chain"] != signed["chain"]
        or x.trail.state["tensors"] != signed["tensors"]
        or check(read_json(x.folder / "receipts" / "449.json"))["identity"] != signed["review"]
        or fingerprint([r["work"] for r in x.trail.rows]) != ORDER
        or fingerprint([r["work"] for r in x.trail.rows if r["stream"] == "text"]) != NATURAL
    ):
        raise ValueError("unrecognized control journal or receipt")
    x.review_data = ext.evidence(TAIL, ext.ticket(TAIL))["data"]
    return x


def control_source(control):
    key = control.review_data["development"]["review"]
    record = check(read_json(item(control.folder / "reviews", key)), key)
    if record["binding"]["checkpoint"] != CONTROL:
        raise ValueError("unbound incoming control review")
    return replace(
        control.parent, state=control.trail.state, review=record, directory=control.folder
    )


def origin(parent, plan, i, manifest, *, publish=False):
    """A new signed state with two read-only links to the verified revised parent."""
    cfg, r, incoming = parent.config, parent.run, parent.state
    check(plan)
    if (
        r["identity"] != LINEAGE
        or incoming["identity"] != PARENT
        or plan["job"] != "seal"
        or plan["run"] != LINEAGE
        or plan["origin"] != PARENT
        or plan["budget"]["tail"] + 1 != i
        or plan["control"] != CONTROL
    ):
        raise ValueError("incorrect fork parent or authorization")
    fields = dict(r)
    fields.pop("identity")
    fields["experiment"] = dict(
        version=VERSION,
        origin=LINEAGE,
        parent=PARENT,
        parent_review=parent.review["identity"],
        tensors=incoming["tensors"],
        window=plan["window"],
        decision=plan["identity"],
        control=CONTROL,
        result=RESULT,
        source=plan["revision"],
        protocol=plan["protocol"],
        material=manifest,
    )
    run = validate_run(cfg, sign(fields))
    start = verify_boundary(cfg, r, incoming)
    state = prior.wire(
        boundary(
            cfg,
            run,
            start,
            parent=PARENT,
            decision=plan["identity"],
            ledger=i,
            digests=incoming["tensors"],
            rates=incoming["rates"],
            probe=incoming["next"],
            reason="binding-fork",
            chain=incoming["chain"],
        )
    )
    fork = replace(parent, run=run, state=state, directory=folder() / "origins" / str(i))
    dest = fork.pin
    if dest.resolve() != dest:
        raise ValueError("redirected origin")
    if publish:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or inspect(parent.pin, cfg, r, expected=PARENT) != incoming:
            raise ValueError("existing origin or changed parent")
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".fork-") as stage:
            path = Path(stage) / "origin"
            path.mkdir()
            for name in FILES[:2]:
                os.link(parent.pin / name, path / name)
            write_json(path / "state.json", state)
            write_json(
                path / "complete.json", dict(format=1, files={f: sha(path / f) for f in FILES})
            )
            inspect(path, cfg, run, expected=state["identity"])
            sync(path)
            path.rename(dest)
            sync(dest.parent)
    if (
        inspect(dest, cfg, run, expected=state["identity"]) != state
        or any(not (parent.pin / k).samefile(dest / k) for k in FILES[:2])
        or any((parent.pin / k).samefile(dest / k) for k in ("state.json", "complete.json"))
    ):
        raise ValueError("incorrect fork publication")
    return fork
