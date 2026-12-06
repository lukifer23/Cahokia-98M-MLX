"""Build local supervised instruction IDs with explicit assistant labels."""

import hashlib
import json
import random
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
from huggingface_hub import HfFileSystem
from pyarrow import parquet

from cahokia.compute import Arithmetic, Call
from cahokia.data.chat import CHAT_TEMPLATE_SHA256, Message, instruction_tokens
from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.records import Answer

REPO = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
REVISION = "14f543216b9ba42b6b951dc5bd199460d193b162"
SHARD = "data/train_sft-00000-of-00001.parquet"
SEED = 8_217_612
FAMILIES = ("yard_net_transfer", "stock_free_units", "local_arithmetic", "deterministic_text")
SCHEMA = pa.schema([("family", pa.string()), ("ids", pa.large_list(pa.uint16())),
                    ("assistant", pa.large_list(pa.bool_()))])


def upstream_conversations():
    fs = HfFileSystem(skip_instance_cache=True)
    uri = f"datasets/{REPO}@{REVISION}/{SHARD}"
    with fs.open(uri, "rb", block_size=2**20, cache_type="readahead") as handle:
        for batch in parquet.ParquetFile(handle).iter_batches(batch_size=64, columns=["topic", "messages"]):
            for row in batch.to_pylist():
                if row["topic"] in {"Healthcare", "Medical", "Legal", "Finance"}:
                    continue
                yield "everyday", [Message(x["role"], x["content"]) for x in row["messages"]]


def compute_messages(prompt, call, runtime, use_tool):
    result = runtime.execute(call)
    answer = str(result.value) if result.error is None else "overflow"
    trace = [Message("call", call.text()), Message("result", result.text())] if use_tool else []
    return [Message("user", prompt), *trace, Message("assistant", answer)]


def synthetic(total, runtime):
    rng = random.Random(SEED)
    for index in range(total):
        family = FAMILIES[index % len(FAMILIES)]
        ordinal = index // len(FAMILIES)
        first, second = rng.randint(12, 700), rng.randint(1, 85)
        if family == "local_arithmetic":
            op = ("add", "sub", "cmp", "sum")[ordinal % 4]
            literals = (first, -second if ordinal % 3 == 0 else second)
            if op == "sum":
                literals += tuple(rng.randint(-95, 150) for _ in range(1 + ordinal % 5))
            description = {"add": "Add the two quantities", "sub": "Subtract the second value from the first",
                           "cmp": "Compare first to second, using -1, 0 or 1", "sum": "Sum the listed signed quantities"}
            prompt = description[op] + " [" + ", ".join(map(str, literals)) + "]. Answer with an integer."
            yield family, compute_messages(prompt, Call(op, literals), runtime, ordinal % 3 != 0)
        elif family == "deterministic_text":
            label = ("maple", "birch", "cedar", "ash", "pine")[ordinal % 5]
            text = f"{label}-{first}-  {second}"
            prompt = f"Convert the label to uppercase and preserve all whitespace and punctuation. Label: {text}"
            yield family, [Message("user", prompt), Message("assistant", text.upper())]
        else:
            domain = "yard" if family == "yard_net_transfer" else "bin"
            item = f"{domain}-{rng.randrange(100000, 999999)}"
            gate = rng.choice((True, False))
            missing = ordinal % 7 == 0
            computed = None if missing or gate else first - second
            threshold = first - second + rng.choice((-1, 0, 1))
            decision = "abstain" if missing else "reject" if gate or computed < threshold else "accept"
            rule = "released_balance"
            field = "detained" if domain == "yard" else "reserved"
            amount = "units_received" if domain == "yard" else "physical_count"
            row_ids = [f"ticket-{index * 13 + k}" for k in (8, 5, 2)]
            header = [
                f"Reconcile {item}. Apply rule {rule}. Missing fields require abstention. "
                f"A {field} item is rejected without a calculation. Otherwise subtract damaged from {amount}. "
                f"Accept when free units are at least {threshold}, otherwise reject.",
                f"Reply with facts, evidence, missing, computed, rule, decision as one JSON object.",
            ]
            relevant = [
                f"{row_ids[0]} | {item} | transfer sheet {amount}={first}",
                f"{row_ids[1]} | {item} | damaged tally {'unavailable' if missing else second}",
                f"{row_ids[2]} | {item} | final release flag {field}={str(gate).lower()}",
            ]
            count = 82 if ordinal % 9 == 0 else 5
            records = [f"other-{ordinal}-{k}: {domain}-{rng.randrange(2000, 9000)} "
                       f"received {rng.randrange(5, 200)}, awaiting routine check." for k in range(count)]
            for position, row in reversed(list(zip((1, count // 2, count - 1), relevant, strict=True))):
                records.insert(position, row)
            gold = Answer({amount: first, "damaged": None if missing else second, field: gate}, row_ids,
                          ["damaged"] if missing else [], computed, rule, decision)
            trace = []
            if computed is not None and ordinal % 3 == 0:
                call = Call("sub", (first, second))
                result = runtime.execute(call)
                if result.value != computed:
                    raise ValueError("training answer disagrees with arithmetic")
                trace = [Message("call", call.text()), Message("result", result.text())]
            yield family, [Message("user", "\n".join([*header, *records])), *trace,
                           Message("assistant", json.dumps(asdict(gold), separators=(",", ":")))]


def build_instructions(destination, tokenizer_path, *, synthetic_count):
    if destination.exists():
        raise FileExistsError(destination)
    if not 256 <= synthetic_count <= 16384:
        raise ValueError("synthetic example count must be 256–16384")
    tokenizer = load_tokenizer(tokenizer_path)
    runtime = Arithmetic()
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    family_counts = Counter()
    token_counts = Counter()
    target_counts = Counter()
    long_counts = Counter()
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".instructions-") as scratch:
        stage = Path(scratch) / "dataset"
        stage.mkdir()
        file = stage / "train.arrow"
        with pa.OSFile(str(file), "wb") as handle, pa.ipc.new_file(handle, SCHEMA) as writer:
            rows = []
            for source in (upstream_conversations(), synthetic(synthetic_count, runtime)):
                for family, messages in source:
                    digest = hashlib.sha256(json.dumps([asdict(message) for message in messages],
                                                         ensure_ascii=False).encode()).digest()
                    if digest in seen:
                        continue
                    try:
                        encoded = instruction_tokens(tokenizer, messages)
                    except ValueError:
                        if family != "everyday":
                            raise
                        continue
                    if len(encoded.tokens) > 4097:
                        if family != "everyday":
                            raise ValueError(f"synthetic transcript exceeds the training context: {family}")
                        continue
                    seen.add(digest)
                    useful = sum(encoded.train_token)
                    family_counts[family] += 1
                    token_counts[family] += len(encoded.tokens)
                    target_counts[family] += useful
                    long_counts[family] += len(encoded.tokens) > 1025
                    rows.append({"family": family, "ids": encoded.tokens, "assistant": encoded.train_token})
                    if len(rows) == 128:
                        writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))
                        rows.clear()
            if rows:
                writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))
        if family_counts.keys() != {"everyday", *FAMILIES}:
            raise ValueError("some instruction families contributed no examples")
        manifest = {
            "format": 1, "source": {"repo": REPO, "revision": REVISION, "path": SHARD, "license": "Apache-2.0"},
            "generator_sha256": sha256_file(Path(__file__)), "seed": SEED,
            "tokenizer_sha256": sha256_file(tokenizer_path), "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "examples": dict(family_counts), "stored_ids": dict(token_counts), "assistant_targets": dict(target_counts),
            "long_examples": dict(long_counts), "sha256": sha256_file(file),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    return manifest
