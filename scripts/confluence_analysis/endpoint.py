"""Authenticate the original experiment independently of later ledger extensions."""

from dataclasses import dataclass
from pathlib import Path

from cahokia.iii.accounting import entries
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, root
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.provenance import binding, lineage
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.snapshots import head, inspect
from scripts.confluence import release, spec
from scripts.iii_pair import window
from scripts.iii_pair.worker import verify_rolls
from scripts.iii_route.study import parent_and_control


@dataclass(frozen=True)
class Source:
    run: dict
    state: dict
    review: dict
    directory: Path
    config: Config

    @property
    def pin(self):
        return (
            self.directory
            / "pins"
            / ("foundation-band" if self.state["update"] == spec.BASE else "endpoint")
        )

    def describe(self):
        return dict(
            lineage=self.run["identity"],
            checkpoint=self.state["identity"],
            update=self.state["update"],
            review=self.review["identity"],
            tensors=self.state["tensors"],
            chain=self.state["chain"],
        )


def original_history(rows):
    w = check(read_json(release.home() / "window.json"), release.WINDOW)
    closure = check(read_json(release.home() / "completed" / "review.json"))
    stop = closure["ledger"]
    done = release.history([r for r in rows if r["id"] <= stop], w)
    if (
        list(done) != ["seal", "qualify", "train", "resume", "review"]
        or done["review"] != closure["result"]
        or release.ticket(stop)["scripts"] != release.sources()
        or release.ticket(408)["scripts"] != release.sources()
    ):
        raise ValueError("unrecognized original release")
    return w, stop, done


def matched():
    """The production, matched control and successor must have separate intact identities."""
    from scripts.iii_refine.audit import baselines
    from scripts.confluence.worker import replay

    w, stop, _ = original_history(entries())
    base = Config.load()
    prod, parent, (_, ctrl, ctrl_review, _) = parent_and_control(base)
    cfg = spec.config()
    path = release.branch()
    raw = release.evidence("review")
    authority = release.ticket(stop)
    material = release.evidence("seal")
    run = check(read_json(path / "lineage.json"), authority["run"])
    state = inspect(path / "pins" / "endpoint", cfg, run, expected=authority["state"])
    restore = check(read_json(release.home() / "restored" / f"{stop}.json"))
    archive = release.prior.prior()["fit-auxiliary"]["parameters"]
    expected_exp = dict(
        version=spec.VERSION,
        origin=prod["identity"],
        parent=w["parent"],
        selector=archive["identity"],
        seal=material["identity"],
        scripts=release.lineage_sources(authority["scripts"]),
        window=release.WINDOW,
    )
    expected = {k: v for k, v in prod.items() if k != "identity"}
    expected.update(config=cfg.identity, experiment=expected_exp)
    schedule = window.trial()
    if (
        fingerprint(expected) != run["identity"]
        or run["identity"] != release.ticket(408)["run"]
        or state["update"] != spec.END
        or state["reason"] != "matched-endpoint"
        or state["identity"] != release.evidence("resume")["checkpoint"]
        or state["tensors"] != authority["tensors"]
        or restore["tensors"] != state["tensors"]
        or restore["decision"] != authority["identity"]
        or restore["checkpoint"] != state["identity"]
        or restore["proof"] != state["next"]
        or material["natural"] != schedule["natural"]
        or state != check(read_json(head(path / "checkpoints") / "state.json"))
    ):
        raise ValueError("changed matched endpoint")
    verify_rolls(path, cfg, run, state)
    progress = replay(prod, parent, run, state, material)
    if (
        progress.cursor.text_steps,
        progress.cursor.event_steps,
        progress.exposure["natural"],
    ) != (25879, 2352, 106000384):
        raise ValueError("incorrect matched exposure")
    review = check(
        read_json(path / "reviews" / (raw["review"] + ".json")), raw["review"]
    )
    validate(review)
    verify_scope(review, authority["review"])
    if review["binding"] != dict(
        binding(run, state), decision=authority["identity"], ledger=stop
    ):
        raise ValueError("unbound review")
    parent_review, other = baselines()
    control_dir = window.directory() / "control"
    control_run = check(read_json(control_dir / "lineage.json"), ctrl["lineage"])
    if ctrl_review["identity"] != other["identity"]:
        raise ValueError("inconsistent control")
    corpus = Corpus(root("data", prod["data_name"]), prod["data"])
    if lineage(base, prod["data_name"], corpus, prod["targets"]) != prod:
        raise ValueError("source or corpus drift")
    sources = {
        "parent": Source(prod, parent, parent_review, run_path(), base),
        "control": Source(control_run, ctrl, ctrl_review, control_dir, base),
        "confluence": Source(run, state, review, path, cfg),
    }
    return sources, corpus, archive
