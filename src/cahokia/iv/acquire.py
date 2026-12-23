"""Acquire fresh, bounded public snapshots into the IV workspace."""

import argparse
from pathlib import Path
import re
import time

from cahokia.iii.acquire import download
from cahokia.iii.config import fingerprint

from .campaign import ROOT, home, put, read, session

SOURCES = ROOT / "configs/iv-sources.json"


def catalog():
    files = read(SOURCES)
    for name, row in files.items():
        path = Path(row["path"])
        if not (
            re.fullmatch("[a-z]+[0-9]*", name)
            and row["local"] == name + path.suffix
            and path.suffix in (".gz", ".parquet")
            and re.fullmatch(r"[\w./-]+", row["path"])
            and not path.is_absolute()
            and ".." not in path.parts
            and re.fullmatch(r"[\w-]+/[\w-]+", row["repo"])
            and re.fullmatch("[a-f0-9]{40}", row["revision"])
            and re.fullmatch("[a-f0-9]{64}", row["sha256"])
            and 0 < row["size"] < 1 << 30
        ):
            raise ValueError("invalid IV snapshot")
    return files


class Transfer:
    """Use the checked downloader without any prior corpus or campaign state."""

    def __init__(self, owner):
        self.owner = owner

    @property
    def left(self):
        return self.owner.left

    def check(self, margin):
        if self.owner.tick(margin=max(margin, 60)):
            raise InterruptedError(self.owner.pause)


def acquire(s, names=()):
    files = catalog()
    if names and (not set(names) <= files.keys() or len(set(names)) != len(names)):
        raise ValueError("unknown or duplicate source")
    selected = names or list(files)
    folder = home() / "input"
    if folder.resolve() != folder:
        raise ValueError("redirected directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    transfers = Transfer(s)
    done = {}
    for name in selected:
        record = files[name]
        path = folder / record["local"]
        if path.is_symlink() or (path.exists() and path.stat().st_size != record["size"]):
            raise ValueError("unexpected retained file")
        s.tick(growth=record["size"])
        start = time.monotonic()
        s.show(state="acquiring", source=name, completed=len(done), total=len(selected))
        amount = download(folder, record, transfers)
        done[name] = dict(bytes=amount, verified=record["sha256"], elapsed=time.monotonic() - start)
        print(name, amount, round(done[name]["elapsed"], 3), flush=True)
        put(
            home() / "acquisitions" / f"{s.id}.json", dict(catalog=fingerprint(files), entries=done)
        )
    s.show(
        state="verified", completed=len(done), transferred=sum(x["bytes"] for x in done.values())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    with session("acquire", reserve=26 * 3600, seconds=12 * 3600) as owner:
        acquire(owner, parser.parse_args().names)
