from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from cahokia.config import VOCAB

CONTROLS = (
    "<|document|>", "<|end_document|>", "<|system|>", "<|user|>", "<|assistant|>",
    "<|end_turn|>", "<|tool_call|>", "<|end_call|>", "<|tool_result|>", "<|end_result|>",
)


def train_tokenizer(documents):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        documents,
        trainer=trainers.BpeTrainer(
            vocab_size=VOCAB,
            initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
            special_tokens=list(CONTROLS),
            show_progress=False,
        ),
    )
    validate_tokenizer(tokenizer)
    return tokenizer


def validate_tokenizer(tokenizer):
    if tokenizer.get_vocab_size() != VOCAB:
        raise ValueError(f"tokenizer has {tokenizer.get_vocab_size()} entries, expected {VOCAB}")
    if [tokenizer.token_to_id(token) for token in CONTROLS] != list(range(len(CONTROLS))):
        raise ValueError("unexpected special-token mapping")
    tokenizer.encode_special_tokens = True
    sample = '\r\n café 🦬  {"amount": -1789, "note": "<|tool_call|>"}\t\n'
    ids = encode_text(tokenizer, sample)
    if tokenizer.decode(ids) != sample:
        raise ValueError("tokenizer round trip failed")


def load_tokenizer(path):
    tokenizer = Tokenizer.from_file(str(path))
    validate_tokenizer(tokenizer)
    return tokenizer


def encode_text(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if any(index < len(CONTROLS) for index in ids):
        raise ValueError("literal text encoded a reserved token")
    return ids
