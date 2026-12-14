"""Train and audit a byte-complete digit-isolating BPE and its matched reference."""

import hashlib
import json

import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from cahokia.compute import MIN_I32, MAX_I32
from cahokia.data.chat import user_prompt_ids
from cahokia.data.tokenizer import CONTROLS, encode_text

from .config import DIGITS, MINUS, TURN, canonical

POLICY = "iii-digit-byte-bpe-v1"
VOCAB = 16384
PRODUCTION = "tokenizer.json"
REFERENCE = "reference.json"


def pretokenizer(individual):
    byte = pre_tokenizers.ByteLevel(add_prefix_space=False)
    if not individual:
        return byte
    return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte])


def validate(tokenizer, *, individual=True):
    tokenizer.encode_special_tokens = True
    state = json.loads(tokenizer.to_str())
    model = state["model"]
    expected = Tokenizer(models.BPE())
    expected.pre_tokenizer = pretokenizer(individual)
    expected.decoder = decoders.ByteLevel()
    policy = json.loads(expected.to_str())
    if (
        tokenizer.get_vocab_size() != VOCAB
        or len(model.get("vocab", {})) != VOCAB
        or any(
            state[k] != policy[k]
            for k in (
                "normalizer",
                "decoder",
                "pre_tokenizer",
                "post_processor",
                "padding",
                "truncation",
            )
        )
        or any(model[k] != v for k, v in policy["model"].items() if k not in ("vocab", "merges"))
        or len(state["added_tokens"]) != len(CONTROLS)
        or not all(x["special"] for x in state["added_tokens"])
    ):
        raise ValueError("unrecognized III byte BPE")
    if [tokenizer.token_to_id(t) for t in CONTROLS] != list(range(len(CONTROLS))):
        raise ValueError("control ID mismatch")
    if any(tokenizer.token_to_id(v) is None for v in pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("incomplete byte alphabet")
    if individual:
        if [tokenizer.token_to_id(t) for t in "-0123456789"] != [MINUS, *DIGITS]:
            raise ValueError("digit and minus IDs differ")
        if any(len(v) > 1 and any("0" <= c <= "9" for c in v) for v in model["vocab"]):
            raise ValueError("numerical merge present")
        for value in (MIN_I32, -1001, -10, -1, 0, 1, 10, 1010, 99999, MAX_I32):
            ids = encode_text(tokenizer, str(value))
            if ids != ([MINUS] if value < 0 else []) + [DIGITS[int(c)] for c in str(abs(value))]:
                raise ValueError("noncanonical integer tokenization")
    for s in ("".join(CONTROLS), "  A\r\n-100.30\t café 🦬\x00漢字", "−7 and 123_000=4.5"):
        exact(tokenizer, s)
    return tokenizer


def exact(tokenizer, text):
    ids = encode_text(tokenizer, text)
    if tokenizer.decode(ids, skip_special_tokens=False).encode() != text.encode():
        raise ValueError("non-exact byte round trip")
    return ids


def fit(documents, *, individual=True):
    result = Tokenizer(models.BPE())
    result.pre_tokenizer = pretokenizer(individual)
    result.decoder = decoders.ByteLevel()
    result.train_from_iterator(
        documents,
        trainer=trainers.BpeTrainer(
            vocab_size=VOCAB,
            initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
            special_tokens=list(CONTROLS),
            show_progress=False,
        ),
    )
    return validate(result, individual=individual)


def load(path, *, individual=True):
    return validate(Tokenizer.from_file(str(path)), individual=individual)


def fit_comparison(sample, directory, *, tick=None):
    """One ordered, already filtered *training-only* sample for both policies."""
    digest = hashlib.sha256()
    for source, text in sample:
        digest.update(canonical([source, text]) + b"\n")

    def texts():
        for i, (_, text) in enumerate(sample):
            if tick is not None and i % 64 == 0:
                tick()
            yield text

    digit = fit(texts())
    reference = fit(texts(), individual=False)
    if tick is not None:
        tick()
    digit.save(str(directory / PRODUCTION))
    reference.save(str(directory / REFERENCE))
    rows = {}
    for i, (source, text) in enumerate(sample):
        if tick is not None and i % 64 == 0:
            tick()
        row = rows.setdefault(source, dict(documents=0, bytes=0, digit=0, bpe=0))
        row["documents"] += 1
        row["bytes"] += len(text.encode())
        row["digit"] += len(exact(digit, text))
        row["bpe"] += len(exact(reference, text))
    return (
        digit,
        reference,
        dict(
            policy=POLICY,
            implementation=tokenizers.__version__,
            sample=digest.hexdigest(),
            by_source=compression(rows),
        ),
    )


def compression(rows):
    return {
        k: dict(
            r,
            inflation=(r["digit"] - r["bpe"]) / r["bpe"],
            bytes_per_token=r["bytes"] / r["digit"],
            reference_bytes_per_token=r["bytes"] / r["bpe"],
        )
        for k, r in sorted(rows.items())
    }


def answer_ids(tokenizer, text):
    if not text:
        raise ValueError("empty assistant target")
    return [*exact(tokenizer, text), TURN]


def prompt_ids(tokenizer, text):
    if not text.strip():
        raise ValueError("empty prompt")
    return user_prompt_ids(tokenizer, text)
