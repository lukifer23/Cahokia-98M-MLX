"""Build local supervised instruction IDs with explicit assistant labels."""

import hashlib
import json
import random
import tempfile
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import pyarrow as pa
from huggingface_hub import HfFileSystem
from pyarrow import parquet

from cahokia.compute import Arithmetic, Call
from cahokia.data.chat import CHAT_TEMPLATE_SHA256, Message, instruction_tokens
from cahokia.data.fineweb import sha256_file
from cahokia.data.tokenizer import encode_text, load_tokenizer
from cahokia.eval.records import Answer

REPO = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
REVISION = "14f543216b9ba42b6b951dc5bd199460d193b162"
SHARD = "data/train_sft-00000-of-00001.parquet"
SEED = 8_217_612
INSTRUCTION_FORMAT = 3
MAX_INSTRUCTION_CONTEXT = 8192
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
    # Retain the original training-only reward task distribution.
    for family, messages, _ in instruction_examples(total, runtime):
        yield family, messages


def arithmetic_conditions(ordinal):
    # A shuffled factorial block exposes all sign/tool combinations within each operation.
    operation = ordinal % 4
    block, offset = divmod(ordinal // 4, 4)
    rng = random.Random(f"{SEED}:arithmetic-conditions-v2:{operation}:{block}")
    conditions = list(product((False, True), repeat=2))
    rng.shuffle(conditions)
    return conditions[offset]


def instruction_examples(total, runtime, *, tokenizer=None):
    rng = random.Random(SEED)
    calculation_ordinals = Counter()
    for index in range(total):
        family = FAMILIES[index % len(FAMILIES)]
        ordinal = index // len(FAMILIES)
        first, second = rng.randint(12, 700), rng.randint(1, 85)
        if family == "local_arithmetic":
            op = ("add", "sub", "cmp", "sum")[ordinal % 4]
            negative, use_tool = arithmetic_conditions(ordinal) if tokenizer is not None else (
                ordinal % 3 == 0, ordinal % 3 != 0,
            )
            literals = (first, -second if negative else second)
            if op == "sum":
                literals += tuple(rng.randint(-95, 150) for _ in range(1 + ordinal % 5))
            description = {"add": "Add the two quantities", "sub": "Subtract the second value from the first",
                           "cmp": "Compare first to second, using -1, 0 or 1", "sum": "Sum the listed signed quantities"}
            prompt = description[op] + " [" + ", ".join(map(str, literals)) + "]. Answer with an integer."
            yield family, compute_messages(prompt, Call(op, literals), runtime, use_tool), {
                "operation": op, "second_sign": "negative" if negative else "positive",
                "tool": "assisted" if use_tool else "unaided",
            }
        elif family == "deterministic_text":
            label = ("maple", "birch", "cedar", "ash", "pine")[ordinal % 5]
            text = f"{label}-{first}-  {second}"
            prompt = f"Convert the label to uppercase and preserve all whitespace and punctuation. Label: {text}"
            yield family, [Message("user", prompt), Message("assistant", text.upper())], {}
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
            long_evidence = tokenizer is not None and ordinal % 27 == 0
            count = 285 if long_evidence else 82 if ordinal % 9 == 0 else 5
            records = [f"other-{ordinal}-{k}: {domain}-{rng.randrange(2000, 9000)} "
                       f"received {rng.randrange(5, 200)}, awaiting routine check." for k in range(count)]
            for position, row in reversed(list(zip((1, count // 2, count - 1), relevant, strict=True))):
                records.insert(position, row)
            gold = Answer({amount: first, "damaged": None if missing else second, field: gate}, row_ids,
                          ["damaged"] if missing else [], computed, rule, decision)
            trace = []
            metadata = {}
            use_tool = computed is not None and ordinal % 3 == 0
            if tokenizer is not None and computed is not None:
                length = "long" if long_evidence else "medium" if count == 82 else "short"
                key = family, length
                # Balance the eligible calculations within each family and length with a seeded starting arm.
                arm = random.Random(f"{SEED}:record-assistance-v3:{family}:{length}").randrange(2)
                use_tool = (calculation_ordinals[key] + arm) % 2 == 0
                calculation_ordinals[key] += 1
                metadata.update(record_length=length, record_tool="assisted" if use_tool else "unaided")
            if use_tool:
                call = Call("sub", (first, second))
                result = runtime.execute(call)
                if result.value != computed:
                    raise ValueError("training answer disagrees with arithmetic")
                trace = [Message("call", call.text()), Message("result", result.text())]
            if long_evidence:
                left, right = records.index(relevant[0]), records.index(relevant[-1])
                distance = len(encode_text(tokenizer, "\n".join(records[left:right]) + "\n"))
                if distance < 4096:
                    raise ValueError("long instruction evidence must span at least 4096 tokens")
                metadata["evidence_distance_tokens"] = distance
            yield family, [Message("user", "\n".join([*header, *records])), *trace,
                           Message("assistant", json.dumps(asdict(gold), separators=(",", ":")))], metadata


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
    eight_k_counts = Counter()
    arithmetic_counts = Counter()
    record_calculation_counts = Counter()
    minimum_evidence_distance = {}
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".instructions-") as scratch:
        stage = Path(scratch) / "dataset"
        stage.mkdir()
        file = stage / "train.arrow"
        with pa.OSFile(str(file), "wb") as handle, pa.ipc.new_file(handle, SCHEMA) as writer:
            rows = []
            upstream = ((family, messages, {}) for family, messages in upstream_conversations())
            for source in (upstream, instruction_examples(synthetic_count, runtime, tokenizer=tokenizer)):
                for family, messages, metadata in source:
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
                    if len(encoded.tokens) > MAX_INSTRUCTION_CONTEXT + 1:
                        if family != "everyday":
                            raise ValueError(f"synthetic transcript exceeds the training context: {family}")
                        continue
                    seen.add(digest)
                    useful = sum(encoded.train_token)
                    family_counts[family] += 1
                    token_counts[family] += len(encoded.tokens)
                    target_counts[family] += useful
                    long_counts[family] += len(encoded.tokens) > 1025
                    eight_k_counts[family] += len(encoded.tokens) > 4097
                    if "operation" in metadata:
                        arithmetic_counts[(metadata["operation"], metadata["second_sign"], metadata["tool"])] += 1
                    if "record_tool" in metadata:
                        record_calculation_counts[family, metadata["record_length"], metadata["record_tool"]] += 1
                    if "evidence_distance_tokens" in metadata:
                        if len(encoded.tokens) <= 4097:
                            raise ValueError("distant evidence example did not fill the 8K training bucket")
                        distance = metadata["evidence_distance_tokens"]
                        minimum_evidence_distance[family] = min(distance, minimum_evidence_distance.get(family, distance))
                    rows.append({"family": family, "ids": encoded.tokens, "assistant": encoded.train_token})
                    if len(rows) == 128:
                        writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))
                        rows.clear()
            if rows:
                writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=SCHEMA))
        if family_counts.keys() != {"everyday", *FAMILIES}:
            raise ValueError("some instruction families contributed no examples")
        if set(minimum_evidence_distance) != {"yard_net_transfer", "stock_free_units"}:
            raise ValueError("both document families need distant 8K examples")
        expected = set(product(("add", "sub", "cmp", "sum"), ("positive", "negative"), ("assisted", "unaided")))
        if set(arithmetic_counts) != expected:
            raise ValueError("incomplete arithmetic operation/sign/tool coverage")
        manifest = {
            "format": INSTRUCTION_FORMAT, "max_context": MAX_INSTRUCTION_CONTEXT, "source": {"repo": REPO, "revision": REVISION, "path": SHARD, "license": "Apache-2.0"},
            "generator_sha256": sha256_file(Path(__file__)), "seed": SEED,
            "tokenizer_sha256": sha256_file(tokenizer_path), "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "examples": dict(family_counts), "stored_ids": dict(token_counts), "assistant_targets": dict(target_counts),
            "long_examples": dict(long_counts), "eight_k_bucket_examples": dict(eight_k_counts),
            "minimum_evidence_distance_tokens": minimum_evidence_distance,
            "arithmetic_examples": [{"operation": key[0], "second_sign": key[1], "tool": key[2], "count": value}
                                    for key, value in sorted(arithmetic_counts.items())],
            "record_calculation_examples": [
                {"family": family, "record_length": length, "tool": arm,
                 "count": record_calculation_counts[family, length, arm]}
                for family, length, arm in product(
                    ("yard_net_transfer", "stock_free_units"), ("short", "medium", "long"), ("assisted", "unaided"))
            ],
            "sha256": sha256_file(file),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    return manifest
