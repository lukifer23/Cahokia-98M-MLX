"""Pin a verified checkpoint without publishing weights or making another physical copy."""

import os
import re
import tempfile
from pathlib import Path

from cahokia.training.checkpoint import FILES, GENERATION, fsync_path, generations, verify_generation


def pin_checkpoint(root, destination_root, name, *, update=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("invalid milestone name")
    if update is None:
        pointer = (root / "latest").read_text().strip()
        if not GENERATION.fullmatch(pointer):
            raise ValueError("invalid latest checkpoint pointer")
        source = root / pointer
    else:
        source = next((path for path in generations(root) if int(path.name[1:13]) == update), None)
        if source is None:
            raise ValueError("requested update is outside the rolling recovery window")
    destination_root.mkdir(parents=True, exist_ok=True)
    destination = destination_root / name
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination_root, prefix=".pin-") as directory:
        staging = Path(directory) / name
        staging.mkdir()
        # Immutable hardlinks survive rotation of the original checkpoint directory.
        for filename in (*FILES, "complete.json"):
            member = source / filename
            if member.is_symlink():
                raise ValueError("checkpoint must contain regular immutable files")
            os.link(member, staging / filename)
        state = verify_generation(staging)
        fsync_path(staging)
        staging.rename(destination)
        fsync_path(destination_root)
    return {
        "name": name, "update": state["update"], "targets_seen": state["targets_seen"],
        "source_generation": source.name, "path": str(destination),
        "logical_bytes": sum(file.stat().st_size for file in destination.iterdir()),
    }
