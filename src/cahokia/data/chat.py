"""Canonical instruction transcript and assistant-only next-token labels."""

import hashlib
from dataclasses import dataclass

from cahokia.data.tokenizer import CONTROLS, encode_text

CHAT_TEMPLATE = (
    "cahokia-chat-v1: optional system, then user/assistant turns; external prefixes and tool results masked; "
    "assistant may emit tool_call JSON end_call, receives tool_result JSON end_result, then continues; "
    "assistant text terminates with end_turn"
)
CHAT_TEMPLATE_SHA256 = hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest()


def control_ids(tokenizer):
    return {token.removeprefix("<|").removesuffix("|>"): tokenizer.token_to_id(token) for token in CONTROLS}


def user_prompt_ids(tokenizer, prompt):
    control = control_ids(tokenizer)
    return [control["user"], *encode_text(tokenizer, prompt), control["end_turn"], control["assistant"]]


@dataclass(frozen=True)
class Message:
    role: str
    text: str


@dataclass(frozen=True)
class SupervisedTokens:
    tokens: list[int]
    train_token: list[bool]

    def shifted(self):
        return self.tokens[:-1], self.tokens[1:], self.train_token[1:]


def instruction_tokens(tokenizer, messages):
    control = control_ids(tokenizer)
    tokens = []
    mask = []
    expected = "user"
    continuations = 0

    def extend(ids, train):
        tokens.extend(ids)
        mask.extend([train] * len(ids))

    for index, message in enumerate(messages):
        text = encode_text(tokenizer, message.text)
        role = message.role
        if role == "system" and index == 0:
            extend([control["system"], *text, control["end_turn"]], False)
        elif role == "user" and expected == "user":
            extend([control["user"], *text, control["end_turn"], control["assistant"]], False)
            expected = "assistant"
            continuations = 0
        elif role == "call" and expected == "assistant" and continuations < 2:
            extend([control["tool_call"], *text, control["end_call"]], True)
            expected = "result"
            continuations += 1
        elif role == "result" and expected == "result":
            extend([control["tool_result"], *text, control["end_result"]], False)
            expected = "assistant"
        elif role == "assistant" and expected == "assistant" and text:
            extend([*text, control["end_turn"]], True)
            expected = "user"
        else:
            raise ValueError(f"invalid instruction role order at message {index}")
    if not tokens or expected != "user" or not any(mask):
        raise ValueError("instruction transcript must end after a complete assistant turn")
    return SupervisedTokens(tokens, mask)
