"""Reconcile original window charges and check the admitted code against Git history."""

import argparse
from datetime import datetime
import hashlib
import json
from math import isclose
import re
from subprocess import check_output

from cahokia.campaign import artifact_home, iii_budget
from cahokia.iii import provenance
from cahokia.iii.accounting import budget, entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from scripts.confluence import release
from . import custody, managed, report

VERSION = "confluence-accounting-v1"
FILE = report.FIGURES / "iii-confluence-accounting.json"


def source_manifest(plan, production):
    paths = {"scripts/" + name: digest for name, digest in plan["scripts"].items()}
    paths.update(production)
    return dict(files=sorted(paths), digest=fingerprint(paths))


def git_digests(revision, files):
    """Hash repository blob contents. Neither the worker nor its Git index is touched."""
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or not files
        or any(
            not re.fullmatch(
                r"(?:scripts|src|tests)/[a-zA-Z0-9_./-]+|uv\.lock|pyproject\.toml", path
            )
            or ".." in path
            for path in files
        )
        or sorted(set(files)) != files
    ):
        raise ValueError("invalid source manifest")
    base = ["git", "-C", str(provenance.CHECKOUT)]
    check_output([*base, "merge-base", "--is-ancestor", revision, "HEAD"])
    data = check_output(
        [*base, "cat-file", "--batch"],
        input="".join(revision + ":" + f + "\n" for f in files).encode(),
    )
    start = 0
    digests = {}
    for name in files:
        nl = data.index(b"\n", start)
        _, kind, size = data[start:nl].split()
        stop = nl + 1 + int(size)
        if kind != b"blob" or data[stop : stop + 1] != b"\n":
            raise ValueError("missing historical source blob")
        digests[name] = hashlib.sha256(data[nl + 1 : stop]).hexdigest()
        start = stop + 1
    if start != len(data):
        raise ValueError("unmatched Git response")
    return fingerprint(digests)


def confirm(revision, manifest):
    if git_digests(revision, manifest["files"]) != manifest["digest"]:
        raise ValueError("admitted source differs from archived Git bytes")


def collect(rows):
    window, chain, _ = managed.history(rows)
    measurement = release.measure(window, rows, window["deadline"])
    before = [r for r in rows if r["id"] <= window["tail"]]
    parent = check(
        read_json(run_path() / "lineage.json"),
        "7af2bf6e483470949cb0ad05a743bc42c811be1359f674ee3c67a47aab61238c",
    )
    if parent["source"] != provenance.sources():
        raise ValueError("wrong foundation dependencies")
    sources = {}
    charges = []
    for r in rows[len(before) :]:
        i = r["id"]
        if i == 414:
            witness = check(
                read_json(managed.home() / "checks" / "414.json"), custody.WITNESS
            )
            source = {"tests/test_model.py": witness["test"]}
            sources[witness["revision"]] = dict(
                files=list(source), digest=fingerprint(source)
            )
            charges.append(
                dict(
                    r,
                    revision=witness["revision"],
                    job="public-test",
                    result=witness["identity"],
                )
            )
            continue
        original = i <= 409
        plan = release.ticket(i) if original else managed.ticket(i)
        rev = plan["revision"]
        job = plan["job"]
        manifest = source_manifest(plan, parent["source"])
        if sources.setdefault(rev, manifest) != manifest:
            raise ValueError("two different manifests for one commit")
        witness = chain["original"][job] if original else chain[str(i)]
        charges.append(
            dict(
                r,
                revision=rev,
                job=job,
                result=witness,
                decision=plan["identity"],
                cap=plan["seconds"],
            )
        )
    return sign(
        dict(
            version=VERSION,
            environment=parent["environment"],
            foundation=parent["identity"],
            window=report.select(
                window, "identity", "start", "deadline", "charged", "tail"
            ),
            before=budget(before),
            after=measurement["campaign"],
            active=measurement["active"],
            remaining=measurement["remaining"],
            sources=sources,
            charges=charges,
        )
    )


def verify(data, *, git=False):
    check(data)
    w = data["window"]
    charges = data["charges"]
    sources = data["sources"]
    before, after = data["before"], data["after"]
    if (
        data["version"] != VERSION
        or w
        != dict(
            identity=release.WINDOW,
            start=1797388203,
            deadline=1797424203,
            tail=404,
            charged=28800,
        )
        or before["tail"] != w["tail"]
        or before["digest"]
        != "3f34b9c7d747df24a1a641d487c1b1c742fd88bce55bb1c8e877a13b4cfea451"
        or data["foundation"]
        != read_json(report.FIGURES / "iii-confluence-matched.json")["references"][
            "parent"
        ]["lineage"]
        or after["tail"] != w["tail"] + len(charges)
        or {r["revision"] for r in charges} != set(sources)
        or not charges
        or charges[-1]["id"] < 414
    ):
        raise ValueError("wrong release or ledger range")
    shared = set(provenance.sources())
    previous = w["start"]
    seen = set()
    for i, r in enumerate(charges, w["tail"] + 1):
        if not r["finish_utc"]:
            raise ValueError("unclosed charge")
        start = datetime.fromisoformat(r["start_utc"]).timestamp()
        finish = datetime.fromisoformat(r["finish_utc"]).timestamp()
        manifest = sources[r["revision"]]
        if (
            r["id"] != i
            or not previous <= start <= finish <= w["deadline"]
            or not 0 < r["seconds"] <= w["charged"]
            or r["outcome"] not in ("completed", "failed", "interrupted")
            or not re.fullmatch("[0-9a-f]{64}", r["result"])
            or not re.fullmatch("[0-9a-f]{40}", r["revision"])
            or not re.fullmatch("[0-9a-f]{64}", manifest["digest"])
        ):
            raise ValueError("incorrect ledger boundary")
        previous = finish
        if i == 414:
            if (
                r["job"] != "public-test"
                or r["result"] != custody.WITNESS
                or r["phase"] != "model-correctness"
                or "decision" in r
                or "cap" in r
                or manifest["files"] != ["tests/test_model.py"]
            ):
                raise ValueError("unrecognized public test")
            continue
        job = r["job"]
        if i <= 409:
            phase, cap = release.PHASES[job], release.CAPS[job]
        else:
            phase, cap = managed.JOBS[job].phase, managed.duration(job, r["cap"])
        if (
            phase != r["phase"]
            or cap != r["cap"]
            or r["seconds"] > cap
            or not re.fullmatch("[0-9a-f]{64}", r["decision"])
            or r["decision"] in seen
            or not shared.issubset(manifest["files"])
        ):
            raise ValueError("unmatched or reused approval")
        seen.add(r["decision"])
    delta = iii_budget(charges)
    for key in ("broad_seconds", "other_seconds", "data_seconds", "ledger_seconds"):
        if not isclose(before[key] + delta[key], after[key], rel_tol=1e-12):
            raise ValueError("incorrect allocation")
    for record in (before, after):
        for pool in ("", "broad_", "other_", "data_"):
            used = pool + "seconds" if pool else "ledger_seconds"
            remain = pool + "remaining_seconds"
            if not isclose(
                record[used] + record[remain], iii_budget([])[remain], rel_tol=1e-12
            ):
                raise ValueError("incorrect remaining balance")
    cost = sum(x["seconds"] for x in charges)
    if not isclose(
        cost - delta["ledger_seconds"],
        charges[414 - w["tail"] - 1]["seconds"],
        abs_tol=1e-9,
    ):
        raise ValueError("unexplained charge outside III pools")
    if cost != data["active"] or not 0 <= w["charged"] - cost == data["remaining"]:
        raise ValueError("incorrect overnight balance")
    if git:
        for revision, manifest in sources.items():
            confirm(revision, manifest)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--private",
        action="store_true",
        help="read the closed local receipts and verify Git",
    )
    cli.add_argument(
        "--through",
        type=int,
        help="stop private replay at a recorded closed ledger row",
    )
    cli.add_argument(
        "--git",
        action="store_true",
        help="check the published manifests in a full Git clone",
    )
    args = cli.parse_args()
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute to close")
            rows = entries()
            if args.through is not None:
                rows = [r for r in rows if r["id"] <= args.through]
                if not rows or rows[-1]["id"] != args.through:
                    raise ValueError("missing release row")
            data = collect(rows)
    else:
        if args.through is not None:
            cli.error("--through requires --private")
        data = read_json(FILE)
    verify(data, git=args.git or args.private)
    print(
        json.dumps(
            (
                data
                if args.private
                else report.select(data, "active", "remaining", "after")
            ),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
