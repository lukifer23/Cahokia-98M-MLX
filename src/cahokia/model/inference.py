"""Sequential cached decoding from a verified local checkpoint."""

import math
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
    # Varying prefix and document lengths can retain many differently sized
    # buffers. Match the training worker's bound on reusable allocations.
    mx.set_cache_limit(2 * 1024**3)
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


def document_prefix_ids(tokenizer, prefix):
    if not prefix:
        raise ValueError("document prefix must contain text")
    return [control_ids(tokenizer)["document"], *encode_text(tokenizer, prefix)]


def document_reference_ids(tokenizer, prefix, continuation):
    prefix_ids = document_prefix_ids(tokenizer, prefix)
    joined_ids = document_prefix_ids(tokenizer, prefix + continuation)
    if joined_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("prefix and reference boundary splits a token")
    answer = joined_ids[len(prefix_ids):]
    if not answer:
        raise ValueError("reference continuation must contain tokens")
    return prefix_ids, answer


def score_document_reference(model, prefix_ids, reference_ids, *, depth):
    from cahokia.eval.language import reference_target_nll

    tokens = [*prefix_ids, *reference_ids]
    if len(tokens) > model.config.context_limit:
        raise ValueError("document reference exceeds model context")
    states = model.hidden(mx.array([tokens[:-1]], dtype=mx.int32), depth)
    targets = mx.array([reference_ids], dtype=mx.int32)
    loss = mx.sum(reference_target_nll(model.logits(states[:, -len(reference_ids):]), targets)).item()
    if not math.isfinite(loss):
        raise ArithmeticError("nonfinite reference likelihood")
    return {"targets": len(reference_ids), "loss_nats": loss, "nats_per_target": loss / len(reference_ids)}


def generate(
    model, tokenizer, prompt, *, depth, max_new_tokens, chunk_size=512, arithmetic=None,
    context_limit=None, temperature=0.0, seed=0, tool_condition="tokens", document_prefix=False,
):
    if not math.isfinite(temperature) or temperature < 0 or temperature > 2:
        raise ValueError("sampling temperature must be between zero and two")
    if document_prefix and arithmetic is not None:
        raise ValueError("plain document completion has no tool transcript")
    if arithmetic is not None:
        if temperature:
            raise ValueError("sampling receipts currently support unaided rollouts")
        from cahokia.compute import MAX_CALLS, MAX_CALL_TOKENS, TOOL_CONDITIONS, observed_result, parse_call

        if tool_condition not in TOOL_CONDITIONS:
            raise ValueError("unknown arithmetic condition")
    elif tool_condition != "tokens":
        raise ValueError("tool conditions require the arithmetic runtime")

    ids = document_prefix_ids(tokenizer, prompt) if document_prefix else user_prompt_ids(tokenizer, prompt)
    limit = min(context_limit, model.config.context_limit) if context_limit else model.config.context_limit
    capacity = len(ids) + max_new_tokens
    if max_new_tokens < 1 or chunk_size < 1 or capacity > limit:
        raise ValueError("prompt and answer budget exceed model context")
    if arithmetic is not None:
        capacity = min(limit, capacity + MAX_CALLS * MAX_RESULT_TOKENS)
    cache = model.new_cache(depth, capacity=capacity)
    control = control_ids(tokenizer)
    stop = {control["end_document"]} if document_prefix else {control["end_turn"], control["end_document"]}
    vocabulary = mx.arange(tokenizer.get_vocab_size())
    ordinary_ids = vocabulary >= len(control)
    normal = ordinary_ids | (vocabulary == control["end_document"])
    if not document_prefix:
        normal |= vocabulary == control["end_turn"]
    with_call = normal | (mx.arange(tokenizer.get_vocab_size()) == control["tool_call"])
    in_call = ordinary_ids | (mx.arange(tokenizer.get_vocab_size()) == control["end_call"])

    def consume(tokens, result_bridge=None):
        logits = model(mx.array([tokens]), depth, cache=cache, last_only=True, result_bridge=result_bridge)
        mx.eval(logits, cache.slots)
        return logits

    answer = []
    sampled_ids = []
    behavior_logprobs = []
    rng = mx.random.key(seed) if temperature else None
    events = []
    call_ids = None
    emitted = 0
    injected = 0
    first = None
    terminal = None
    mx.reset_peak_memory()
    started = time.monotonic()
    for offset in range(0, len(ids), chunk_size):
        logits = consume(ids[offset:offset + chunk_size])
    prefill_done = time.monotonic()
    for step in range(max_new_tokens):
        if cache.length >= capacity:
            break
        if call_ids is not None:
            allowed = in_call
        elif arithmetic is not None and len(events) < MAX_CALLS and capacity - cache.length > MAX_RESULT_TOKENS + 2:
            allowed = with_call
        else:
            allowed = normal
        masked = mx.where(allowed, logits[0, 0], -mx.inf)
        if rng is None:
            token = int(mx.argmax(masked).item())
        else:
            rng, sample_key = mx.random.split(rng)
            logits_fp32 = masked.astype(mx.float32) / temperature
            selected = mx.random.categorical(logits_fp32, key=sample_key)
            logprob = logits_fp32[selected] - mx.logsumexp(logits_fp32)
            mx.eval(selected, logprob)
            token = int(selected.item())
            probability = float(logprob.item())
            if not math.isfinite(probability):
                raise ArithmeticError("nonfinite behavior log probability")
            sampled_ids.append(token)
            behavior_logprobs.append(probability)
        emitted += 1
        if first is None:
            first = time.monotonic()
        if token in stop:
            terminal = token
            break
        suffix = [token]
        result_bridge = None
        if token == control["tool_call"]:
            call_ids = []
        elif token == control["end_call"] and call_ids is not None:
            text = tokenizer.decode(call_ids, skip_special_tokens=False)
            event = {"request": text}
            try:
                call = parse_call(text)
            except ValueError:
                result_text = '{"error":"invalid_call"}'
                result = None
            else:
                result_text, result, executed = observed_result(arithmetic, call, tool_condition)
                event.update(fuel=result.fuel, seconds=result.seconds)
                if tool_condition != "tokens":
                    event.update(condition=tool_condition, verified_result=result.text(), executed_call=executed.text())
            external = [control["tool_result"], *encode_text(tokenizer, result_text), control["end_result"]]
            if len(external) > MAX_RESULT_TOKENS:
                raise RuntimeError("arithmetic result exceeded the transcript budget")
            if 1 + len(external) > capacity - cache.length:
                events.append({**event, "result": None, "error": "context_budget"})
                call_ids = None
                break
            injected += len(external)
            suffix.extend(external)
            if (tool_condition == "hidden" and result is not None and result.error is None
                    and step + 1 < max_new_tokens):
                digits = mx.array(encode_text(tokenizer, str(result.value)))
                vector = model.input_embeddings(digits).astype(mx.float32).mean(axis=0)
                result_bridge = (len(suffix) - 1, vector)
                event["bridge_position"] = cache.length + len(suffix) - 1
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
            logits = consume(suffix, result_bridge)
    if call_ids is not None:
        events.append({"request": None, "result": None, "error": "incomplete_call"})
    end = time.monotonic()
    result = {
        "response": tokenizer.decode(answer, skip_special_tokens=False), "prompt_tokens": len(ids),
        "generated_tokens": emitted, "external_result_tokens": injected, "tool_calls": events,
        "latency_seconds": end - started, "first_token_seconds": first - started,
        "prefill_seconds": prefill_done - started, "decode_seconds": end - prefill_done,
        "decode_tokens_per_second": (emitted - 1) / (end - first) if emitted > 1 and end > first else None,
        "mlx_peak_bytes": mx.get_peak_memory(), "mlx_active_bytes": mx.get_active_memory(), "depth": depth,
    }
    trigrams = list(zip(answer, answer[1:], answer[2:]))
    result.update(terminated=terminal is not None, content_tokens=len(answer),
                  repeated_token_trigram_fraction=1 - len(set(trigrams)) / len(trigrams) if trigrams else None)
    if document_prefix:
        result.update(mode="document-prefix-v1", termination="end_document" if terminal is not None else "token_limit")
    if rng is not None:
        result.update(prompt_ids=ids, sampled_ids=sampled_ids, behavior_logprobs=behavior_logprobs,
                      temperature=temperature, sample_seed=seed, terminated=sampled_ids[-1] in stop)
    return result
