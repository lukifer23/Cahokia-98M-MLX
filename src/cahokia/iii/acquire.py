"""Fetch only pinned production inputs into the private III catalog directory."""

import argparse
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.request import urlopen
from urllib.error import URLError

from cahokia.campaign import compute_session

from .accounting import admit_time, exclusive
from .admission import item, run_path
from .artifacts import SHA, check, root, sha, sign, space, sync, write_json
from .limits import Limits
from .provenance import clean_revision

HUB = "https://huggingface.co"
OER = {
    "libretexts": "70388bca52b4a93515e14b1d56618fd7944988fd",
    "pressbooks": "1a1d3b50d77f834370f8eb4c0d174668dd1676bb",
    "oercommons": "506b6159dadcbc0dc67611cea024eedb04232fb2",
}
DOAB = "defb24ca72ef6aba6ce0228b669eec06dcfbffbc"
SE = "5ec3aa2e65b7c61b7c18f1ff18ccbc4d3279a23c"
WIKI = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
CODE = "9456261576d61e16b127fc97699663d6bf75b52a"
SITES = (
    "math",
    "cs",
    "scicomp",
    "physics",
    "english",
    "ell",
    "biology",
    "chemistry",
    "history",
    "astronomy",
    "earthscience",
    "stats",
    "softwareengineering",
    "puzzling",
)


def locations():
    for n, rev in OER.items():
        yield n, "common-pile/" + n + "_filtered", rev, n + "-0000.json.gz"
    for i in range(5):
        yield f"books{i}", "common-pile/doab_filtered", DOAB, f"doab-{i:04}.json.gz"
    for n in SITES:
        yield n, "common-pile/stackexchange", SE, n + ".stackexchange.com/documents/00000_se.jsonl.gz"
    for i in range(41):
        yield f"wiki{i}", "wikimedia/wikipedia", WIKI, f"20231101.en/train-{i:05}-of-00041.parquet"
    for i in range(10):
        yield f"python{i}", "codeparrot/codeparrot-clean", CODE, f"default/partial-train/{i:04}.parquet"


def address(repo, revision, path):
    return f"{HUB}/datasets/{repo}/resolve/{revision}/{path}"


def resolve(names):
    valid = {n for n, *_ in locations()}
    if not names or not set(names) <= valid or len(set(names)) != len(names):
        raise ValueError("unknown or duplicate acquisition source")
    manifests = {}
    sources = {}
    for name, repo, revision, path in locations():
        if name not in names:
            continue
        if repo not in manifests:
            with urlopen(
                f"{HUB}/api/datasets/{repo}/revision/{revision}?blobs=true", timeout=30
            ) as f:
                doc = json.load(f)
            if doc["sha"] != revision or doc["gated"] or doc["private"]:
                raise ValueError("expected exact public revision")
            manifests[repo] = {r["rfilename"]: r for r in doc["siblings"]}
        row = manifests[repo][path]
        size = row["size"]
        lfs = row["lfs"]
        if size <= 0 or size != lfs["size"] or not SHA.fullmatch(lfs["sha256"]):
            raise ValueError("missing upstream file identity")
        sources[name] = dict(
            repo=repo,
            revision=revision,
            path=path,
            size=size,
            sha256=lfs["sha256"],
            local=name + Path(path).suffix,
        )
    return sources


def proposal(name, names, seconds, recover=False):
    folder = root("input", name)
    files = resolve(names)
    growth = 0
    for spec in files.values():
        path = folder / spec["local"]
        if path.is_symlink() or (path.exists() and path.stat().st_size != spec["size"]):
            raise ValueError("unexpected retained file")
        if not path.exists():
            growth += spec["size"]
    space(growth)
    return sign(
        dict(
            action="iii-acquire-v1",
            name=name,
            files=files,
            growth=growth,
            seconds=seconds,
            revision=clean_revision(),
            budget=admit_time("acquire", seconds, recover=recover),
        )
    )


def download(folder, spec, limits):
    dest = folder / spec["local"]
    if dest.exists():
        if sha(dest, tick=limits.check) != spec["sha256"]:
            raise ValueError("incompatible retained input")
        return 0
    url = address(spec["repo"], spec["revision"], spec["path"])
    # Signed redirects are transient. Store only the immutable upstream URL.
    with NamedTemporaryFile(dir=folder, prefix=".download-") as f:
        for attempt in range(3):
            limits.check(margin=10)
            f.seek(0)
            f.truncate()
            h = hashlib.sha256()
            try:
                with urlopen(url, timeout=min(45, limits.left - 2)) as response:
                    if response.status != 200 or not response.url.startswith("https://"):
                        raise ValueError("unexpected materialization")
                    while chunk := response.read(2**20):
                        limits.check(margin=2)
                        if f.tell() + len(chunk) > spec["size"]:
                            raise ValueError("transfer exceeds upstream length")
                        h.update(chunk)
                        f.write(chunk)
                if f.tell() == spec["size"]:
                    break
            except (TimeoutError, ConnectionError, IncompleteRead, URLError) as exc:
                if attempt == 2:
                    raise RuntimeError(
                        f"transfer failed for {dest.name} ({getattr(exc,'code',type(exc).__name__)})"
                    ) from None
            time.sleep(1 + attempt)
        if f.tell() != spec["size"] or h.hexdigest() != spec["sha256"]:
            raise ValueError("upstream checksum mismatch")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, dest)
        sync(folder)
    return spec["size"]


def acquire(plan, approval):
    check(plan)
    if plan["identity"] != approval:
        raise PermissionError("acquisition plan changed")
    begin = time.monotonic()
    folder = root("input", plan["name"])
    receipt = {}
    with (
        exclusive(run_path() / "run.lock"),
        compute_session("iii-acquire", receipt=receipt) as left,
    ):
        if receipt["ledger_row_id"] != plan["budget"]["tail"] + 1 or left < plan["seconds"]:
            raise RuntimeError("campaign moved before acquisition")
        limits = Limits(begin + plan["seconds"])
        limits.check()
        space(plan["growth"])
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(
            item(root("decisions", plan["name"]) / "downloads", approval),
            sign(dict(plan=plan, ledger=receipt)),
        )
        for name, spec in plan["files"].items():
            limits.check()
            n = download(folder, spec, limits)
            print(
                json.dumps(
                    dict(name=name, new_bytes=n, seconds=round(time.monotonic() - begin, 2))
                ),
                flush=True,
            )
        limits.check()
        if clean_revision() != plan["revision"]:
            raise RuntimeError("acquisition release changed")
    return dict(approved=approval, ledger=receipt)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("sources", nargs="+")
    cli.add_argument("--seconds", type=int, required=True)
    cli.add_argument("--recover", action="store_true")
    cli.add_argument("--approve")
    args = cli.parse_args()
    plan = proposal(args.name, args.sources, args.seconds, args.recover)
    print(json.dumps(plan if args.approve is None else acquire(plan, args.approve), indent=2))


if __name__ == "__main__":
    main()
