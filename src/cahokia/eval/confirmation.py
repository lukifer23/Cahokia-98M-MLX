"""Load and verify the local independent Python evaluation panel."""
import json

from cahokia.campaign import artifact_home
from cahokia.data.fineweb import sha256_file

CONFIRMATION = "11b421720693cf2136c16099d05252c74e68e6aaf9799a1bb227d4f87bb1d9d8"


def frozen_panel():
    root = artifact_home() / "runs/code-review-10629/confirmation"
    path = root / "manifest.json"
    if sha256_file(path) != CONFIRMATION:
        raise ValueError("confirmation manifest changed")
    info = json.loads(path.read_text())
    for suffix, key in (("uint16", "tokens_sha256"), ("index", "index_sha256")):
        if sha256_file(root / f"validation.{suffix}") != info[key]:
            raise ValueError("confirmation data changed")
    return root, info
