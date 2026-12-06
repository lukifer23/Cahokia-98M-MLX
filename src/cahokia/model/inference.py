"""Sequential cached decoding from a verified local checkpoint."""

import hashlib
import time

import mlx.core as mx

from cahokia.config import ModelConfig
from cahokia.data.tokenizer import CONTROLS, encode_text, load_tokenizer
from cahokia.model import Cahokia
from cahokia.training.checkpoint import verify_generation

CHAT_TEMPLATE = "<|user|>{literal_user_text}<|end_turn|><|assistant|>"
CHAT_TEMPLATE_SHA256 = hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest()


def load_checkpoint(generation, tokenizer_path):
    from cahokia.data.fineweb import sha256_file

    if not mx.metal.is_available():
        raise RuntimeError("checkpoint inference requires Metal")
    mx.set_default_device(mx.gpu)
    state = verify_generation(generation)
    if state["tokenizer_sha256"] != sha256_file(tokenizer_path):
        raise ValueError("tokenizer differs from the checkpoint")
    tokenizer = load_tokenizer(tokenizer_path)
    model = Cahokia(ModelConfig(**state["model"]))
    model.load_weights(str(generation / "model.safetensors"))
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer, state


def user_prompt_ids(tokenizer, prompt):
    control = {token: tokenizer.token_to_id(token) for token in CONTROLS}
    return [control["<|user|>"], *encode_text(tokenizer, prompt),
            control["<|end_turn|>"], control["<|assistant|>"]]


def generate(model, tokenizer, prompt, *, depth, max_new_tokens, chunk_size=512):
    ids = user_prompt_ids(tokenizer, prompt)
    capacity = len(ids) + max_new_tokens
    if max_new_tokens < 1 or chunk_size < 1 or capacity > model.config.context_limit:
        raise ValueError("prompt and answer budget exceed model context")
    generated = []
    cache = model.new_cache(depth, capacity=capacity)
    stop = {tokenizer.token_to_id(token) for token in ("<|end_turn|>", "<|end_document|>")}
    mx.reset_peak_memory()
    started = time.monotonic()
    for offset in range(0, len(ids), chunk_size):
        logits = model(mx.array([ids[offset:offset + chunk_size]]), depth, cache=cache, last_only=True)
        mx.eval(logits, cache.slots)
    first = None
    for step in range(max_new_tokens):
        token = int(mx.argmax(logits[0, 0]).item())
        end = time.monotonic()
        if first is None:
            first = end
        if token in stop:
            break
        generated.append(token)
        if step + 1 < max_new_tokens:
            logits = model(mx.array([[token]]), depth, cache=cache, last_only=True)
            mx.eval(logits, cache.slots)
    return {
        "response": tokenizer.decode(generated, skip_special_tokens=False), "prompt_tokens": len(ids),
        "generated_tokens": len(generated), "latency_seconds": end - started,
        "first_token_seconds": first - started,
        "decode_tokens_per_second": (len(generated) - 1) / (end - first) if len(generated) > 1 else None,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "mlx_active_bytes": mx.get_active_memory(), "depth": depth,
    }
