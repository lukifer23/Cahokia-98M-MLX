"""Sequential cached decoding from a verified local checkpoint."""

import time

import mlx.core as mx

from cahokia.config import ModelConfig
from cahokia.data.chat import control_ids, user_prompt_ids
from cahokia.data.tokenizer import encode_text, load_tokenizer
from cahokia.model import Cahokia

# The largest result is a signed i32 represented in short JSON with two delimiters.
MAX_RESULT_TOKENS = 48


def load_checkpoint(generation, tokenizer_path):
    from cahokia.data.fineweb import sha256_file
    from cahokia.training.checkpoint import verify_generation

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


def generate(model, tokenizer, prompt, *, depth, max_new_tokens, chunk_size=512, arithmetic=None, context_limit=None):
    if arithmetic is not None:
        from cahokia.compute import MAX_CALLS, MAX_CALL_TOKENS, parse_call

    ids = user_prompt_ids(tokenizer, prompt)
    limit = min(context_limit, model.config.context_limit) if context_limit else model.config.context_limit
    capacity = len(ids) + max_new_tokens
    if max_new_tokens < 1 or chunk_size < 1 or capacity > limit:
        raise ValueError("prompt and answer budget exceed model context")
    if arithmetic is not None:
        capacity = min(limit, capacity + MAX_CALLS * MAX_RESULT_TOKENS)
    cache = model.new_cache(depth, capacity=capacity)
    control = control_ids(tokenizer)
    stop = {control["end_turn"], control["end_document"]}
    ordinary_ids = mx.arange(tokenizer.get_vocab_size()) >= len(control)
    normal = ordinary_ids | (mx.arange(tokenizer.get_vocab_size()) == control["end_turn"])
    normal |= mx.arange(tokenizer.get_vocab_size()) == control["end_document"]
    with_call = normal | (mx.arange(tokenizer.get_vocab_size()) == control["tool_call"])
    in_call = ordinary_ids | (mx.arange(tokenizer.get_vocab_size()) == control["end_call"])

    def consume(tokens):
        logits = model(mx.array([tokens]), depth, cache=cache, last_only=True)
        mx.eval(logits, cache.slots)
        return logits

    answer = []
    events = []
    call_ids = None
    emitted = 0
    injected = 0
    first = None
    mx.reset_peak_memory()
    started = time.monotonic()
    for offset in range(0, len(ids), chunk_size):
        logits = consume(ids[offset:offset + chunk_size])
    for step in range(max_new_tokens):
        if cache.length >= capacity:
            break
        if call_ids is not None:
            allowed = in_call
        elif arithmetic is not None and len(events) < MAX_CALLS and capacity - cache.length > MAX_RESULT_TOKENS + 2:
            allowed = with_call
        else:
            allowed = normal
        token = int(mx.argmax(mx.where(allowed, logits[0, 0], -mx.inf)).item())
        emitted += 1
        if first is None:
            first = time.monotonic()
        if token in stop:
            break
        suffix = [token]
        if token == control["tool_call"]:
            call_ids = []
        elif token == control["end_call"] and call_ids is not None:
            text = tokenizer.decode(call_ids, skip_special_tokens=False)
            event = {"request": text}
            try:
                call = parse_call(text)
            except ValueError:
                result_text = '{"error":"invalid_call"}'
            else:
                result = arithmetic.execute(call)
                result_text = result.text()
                event.update(fuel=result.fuel, seconds=result.seconds)
            external = [control["tool_result"], *encode_text(tokenizer, result_text), control["end_result"]]
            if len(external) > MAX_RESULT_TOKENS:
                raise RuntimeError("arithmetic result exceeded the transcript budget")
            if 1 + len(external) > capacity - cache.length:
                events.append({**event, "result": None, "error": "context_budget"})
                call_ids = None
                break
            injected += len(external)
            suffix.extend(external)
            events.append({**event, "result": result_text})
            call_ids = None
        elif call_ids is not None:
            call_ids.append(token)
            if len(call_ids) >= MAX_CALL_TOKENS:
                events.append({"request": None, "result": None, "error": "call_token_budget"})
                call_ids = None
                break
        else:
            answer.append(token)
        if step + 1 < max_new_tokens:
            logits = consume(suffix)
    if call_ids is not None:
        events.append({"request": None, "result": None, "error": "incomplete_call"})
    end = time.monotonic()
    return {
        "response": tokenizer.decode(answer, skip_special_tokens=False), "prompt_tokens": len(ids),
        "generated_tokens": emitted, "external_result_tokens": injected, "tool_calls": events,
        "latency_seconds": end - started, "first_token_seconds": first - started,
        "decode_tokens_per_second": (emitted - 1) / (end - first) if emitted > 1 and end > first else None,
        "mlx_peak_bytes": mx.get_peak_memory(), "mlx_active_bytes": mx.get_active_memory(), "depth": depth,
    }
