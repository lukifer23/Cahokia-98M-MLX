"""Fresh byte BPE. Its wire IDs are proven at load time, including the reader ABI."""

from hashlib import sha256
import json

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers as pre, trainers

from cahokia.data.tokenizer import CONTROLS, encode_text
from cahokia.iii.config import DIGITS, MINUS

from .spec import VOCAB

POLICY = "assembly-byte-bpe-1"
PROBES = (
    "".join(CONTROLS),
    "  def café(x):\r\n\treturn x-1  # Δ\n\n    \t",
    "“Today’s” +-+$−23 🐦  中文\u0301 \0 $-28.70\n",
    "-2147483648 +2147483647 00001234  1,234",
)


def fresh():
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre.Sequence(
        [
            pre.Split(Regex(r"[-+−$]"), behavior="isolated"),
            pre.Digits(individual_digits=True),
            pre.ByteLevel(add_prefix_space=False, trim_offsets=False),
        ]
    )
    t.decoder = decoders.ByteLevel()
    return t


def validate(t):
    t.encode_special_tokens = True
    info = json.loads(t.to_str())
    expected = json.loads(fresh().to_str())
    model = info["model"]
    if (
        t.get_vocab_size() != VOCAB
        or len(model["vocab"]) != VOCAB
        or any(info[k] != expected[k] for k in expected if k not in ("model", "added_tokens"))
        or any(model[k] != expected["model"][k] for k in model if k not in ("vocab", "merges"))
        or len(info["added_tokens"]) != len(CONTROLS)
        or not all(
            x["special"] and x["content"] == CONTROLS[i] and x["id"] == i
            for i, x in enumerate(info["added_tokens"])
        )
        or any(b not in model["vocab"] for b in pre.ByteLevel.alphabet())
    ):
        raise ValueError("invalid Assembly byte tokenizer")
    # This is a compatibility assertion on a new fit. No previous merges are loaded.
    if [t.token_to_id(c) for c in "-0123456789"] != [MINUS, *DIGITS] or any(
        len(word) > 1 and set(word).intersection("0123456789-+$")
        for word in model["vocab"]
        if word not in CONTROLS
    ):
        raise ValueError("invalid digit or sign ABI")
    for text in PROBES:
        ids = encode_text(t, text)
        if text != t.decode(ids, skip_special_tokens=False):
            raise ValueError("non-reversible byte tokenizer")
    for n in (-2147483648, -7, 0, 1, 22, 2147483647):
        if encode_text(t, str(n)) != ([MINUS] if n < 0 else []) + [
            DIGITS[int(c)] for c in str(abs(n))
        ]:
            raise ValueError("non-canonical reader token")
    return t


def fit(documents):
    """Consume training documents only and identify the exact byte sequence used."""
    t = fresh()
    digest = sha256()

    def measured():
        for text in documents:
            b = text.encode()
            digest.update(len(b).to_bytes(8, "little"))
            digest.update(b)
            yield text

    t.train_from_iterator(
        measured(),
        trainer=trainers.BpeTrainer(
            vocab_size=VOCAB,
            min_frequency=2,
            initial_alphabet=sorted(pre.ByteLevel.alphabet()),
            special_tokens=list(CONTROLS),
            show_progress=False,
            max_token_length=48,
        ),
    )
    return validate(t), digest.hexdigest()


def load(path):
    return validate(Tokenizer.from_file(str(path)))
