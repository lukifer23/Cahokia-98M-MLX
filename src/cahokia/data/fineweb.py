"""Prepare a bounded, replayable educational-text qualification corpus."""

import hashlib
import json
import re
import struct
import tempfile
from array import array
from pathlib import Path

from huggingface_hub import HfFileSystem
from pyarrow import parquet

from cahokia.data.tokenizer import CONTROLS, encode_text, train_tokenizer

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
LICENSE = "ODC-BY-1.0"
SHARD = "sample/10BT/000_00000.parquet"
BYTE_LIMIT = 64 * 1024**2
DOCUMENT_LIMIT = 25_000
SEED = "cahokia-fineweb-qualification-v1"


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _documents(count):
    source = f"datasets/{REPO}@{REVISION}/{SHARD}"
    seen = set()
    accepted = total_bytes = 0
    fs = HfFileSystem(skip_instance_cache=True)
    with fs.open(source, "rb", block_size=2**20, cache_type="readahead") as handle:
        rows = parquet.ParquetFile(handle).iter_batches(batch_size=256, columns=["id", "text"])
        cursor = 0
        for batch in rows:
            for row in batch.to_pylist():
                cursor += 1
                text = row["text"]
                if not text:
                    continue
                size = len(text.encode("utf-8"))
                if not 128 <= size <= 1024**2:
                    continue
                signature = hashlib.sha256(re.sub(r"\s+", " ", text).strip().casefold().encode()).digest()
                if signature in seen:
                    continue
                if total_bytes + size > BYTE_LIMIT:
                    return
                seen.add(signature)
                total_bytes += size
                accepted += 1
                key = hashlib.sha256(f"{SEED}/{row['id']}".encode()).digest()
                split = "validation" if int.from_bytes(key[:2], "little") % 50 == 0 else "train"
                yield key, cursor, split, text, size
                if accepted == count:
                    return


def prepare_fineweb(destination, documents):
    if not 1000 <= documents <= DOCUMENT_LIMIT:
        raise ValueError(f"documents must be 1000–{DOCUMENT_LIMIT}")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # TemporaryDirectory owns only this attempt. Its contents never replace a published corpus.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".prepare-") as directory:
        output = Path(directory) / "dataset"
        output.mkdir()
        rows = sorted(_documents(documents), key=lambda row: row[0])
        if not rows:
            raise ValueError("no eligible documents")
        tokenizer = train_tokenizer(row[3] for row in rows if row[2] == "train")
        tokenizer.save(str(output / "tokenizer.json"))
        splits = {}
        for split in ("train", "validation"):
            count = tokens = byte_count = 0
            with (output / f"{split}.uint16").open("wb") as ids, (output / f"{split}.index").open("wb") as index:
                for _, cursor, target, text, size in rows:
                    if split != target:
                        continue
                    encoded = encode_text(tokenizer, text)
                    record = array("H", [0, *encoded, 1])
                    if struct.pack("=H", 1) != b"\x01\x00":
                        record.byteswap()
                    record.tofile(ids)
                    index.write(struct.pack("<QQQI", tokens, len(record), cursor, size))
                    count += 1
                    tokens += len(record)
                    byte_count += size
            if not count:
                raise ValueError(f"no documents in {split} split")
            splits[split] = {"documents": count, "tokens": tokens, "utf8_bytes": byte_count}
        manifest = {
            "format": 1,
            "source": {"repo": REPO, "revision": REVISION, "path": SHARD, "license": LICENSE, "domain": "educational"},
            "requested_documents": documents,
            "source_rows_scanned": max(row[1] for row in rows),
            "order_seed": SEED,
            "special_ids": dict(zip(CONTROLS, range(len(CONTROLS)), strict=True)),
            "normalization": "none",
            "splits": splits,
            "sha256": {path.name: sha256_file(path) for path in sorted(output.iterdir())},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(destination)
    return manifest


def verify_dataset(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    names = {"tokenizer.json", "train.uint16", "validation.uint16", "train.index", "validation.index"}
    if manifest["format"] != 1 or set(manifest["sha256"]) != names:
        raise ValueError("invalid corpus manifest")
    for name, digest in manifest["sha256"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"checksum mismatch in {name}")
    for split, info in manifest["splits"].items():
        expected = {"uint16": 2 * info["tokens"], "index": struct.calcsize("<QQQI") * info["documents"]}
        for suffix, size in expected.items():
            if (directory / f"{split}.{suffix}").stat().st_size != size:
                raise ValueError(f"size mismatch for {split}.{suffix}")
    return manifest
