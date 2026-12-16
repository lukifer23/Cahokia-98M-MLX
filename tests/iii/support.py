"""Public, deterministic byte-BPE training input. No private artifacts required."""

from contextlib import contextmanager
from functools import lru_cache
from itertools import product
import os
from pathlib import Path
from string import ascii_lowercase
import tempfile

from cahokia.iii.tokenizer import fit


@contextmanager
def public_home():
    """Run public fixture guards against their own files. Acquire any CPU lock first."""
    previous = os.environ.get("CAHOKIA_HOME")
    with tempfile.TemporaryDirectory(prefix="public-fixture-") as tmp:
        folder = Path(tmp).resolve()
        os.environ["CAHOKIA_HOME"] = str(folder)
        try:
            yield folder
        finally:
            if previous is None:
                os.environ.pop("CAHOKIA_HOME", None)
            else:
                os.environ["CAHOKIA_HOME"] = previous


def vocabulary_documents():
    words = ["".join(g) for g in product(ascii_lowercase, repeat=3)]
    return [" ".join(words[i : i + 448]) for i in range(0, len(words), 448)]


@lru_cache(maxsize=1)
def tokenizer():
    return fit(vocabulary_documents())


def group_for(key, split_name, seed=101):
    from cahokia.iii.sources import split, group_digest

    for i in range(10000):
        group = f"{key}_{i}"
        if split(seed, group_digest(group)) == split_name:
            return group
    raise ArithmeticError("could not select group")


def source_catalog(folder, targets=73728, *, groups=1):
    """Deterministic, authored public rows in both supported file formats."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from cahokia.iii.artifacts import write_json, sha
    from cahokia.iii.sources import CATALOG
    from cahokia.iii.config import canonical, fingerprint

    folder.mkdir(parents=True, exist_ok=True)
    lexicon = vocabulary_documents()

    def fields_for(domain):
        names = ["id", "group", "text"] + (["license", "generated"] if domain == "python" else [])
        return {k: k for k in names}

    def entry(i, domain, part, words):
        text = (
            words
            if domain == "educational"
            else "def lexicon():\n    return " + repr(words.split()) + "\n"
        )
        return dict(
            id=str(i),
            group=group_for(domain + str(i), part),
            text=text,
            license="MIT",
            generated=False,
        )

    shards = []
    for domain in ("educational", "python"):
        rows = [
            entry(-1, domain, "dev", " ".join(reversed(lexicon[0].split()))),
            entry(-2, domain, "sealed", " ".join(reversed(lexicon[1].split()))),
        ]
        for i in range(1, groups):
            rows.append(entry(-2 - i, domain, "dev", " ".join(reversed(lexicon[i + 1].split()))))
        if domain == "python":
            rows.append(dict(rows[0], license="unlicensed"))
        rows.append(dict(rows[0], text="Bad text"))
        rows.extend(entry(i, domain, "train", text) for i, text in enumerate(lexicon))
        rows.insert(6, rows[4])
        for i, text in enumerate(lexicon):
            words = text.split()
            rows.append(entry(i + 200, domain, "train", " ".join(words[1::2] + words[::2])))
        if targets > 73728:
            from random import Random

            for step in range(12):
                for i, text in enumerate(lexicon):
                    terms = text.split()
                    Random(step * len(lexicon) + i).shuffle(terms)
                    rows.append(
                        entry(500 + step * len(lexicon) + i, domain, "train", " ".join(terms))
                    )
        if domain == "python":
            path = folder / "code.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
        else:
            path = folder / "edu.jsonl"
            path.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))
        shards.append(
            dict(
                name=domain,
                domain=domain,
                path=path.name,
                uri="local:public-test-vocabulary",
                revision="public-v1",
                license="MIT",
                allow_training=True,
                sha256=sha(path),
                fields=fields_for(domain),
            )
        )
    catalog = dict(
        version=CATALOG,
        seed=101,
        train_targets=targets,
        sample_bytes=70000,
        peak_bytes=16 * 1024**2,
        development_groups=groups,
        mix=dict(educational=50, python=50),
        exclude=dict(groups=[], documents=[], anchors=[]),
        shards=shards,
    )
    write_json(folder / "catalog.json", catalog)
    return fingerprint(catalog)
