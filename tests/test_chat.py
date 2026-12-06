import unittest

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from cahokia.data.chat import Message, control_ids, instruction_tokens
from cahokia.data.tokenizer import CONTROLS


class ChatMaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab = {token: i for i, token in enumerate([*CONTROLS, *alphabet])}
        cls.tokenizer = Tokenizer(models.BPE(vocab, []))
        cls.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        cls.tokenizer.decoder = decoders.ByteLevel()
        cls.tokenizer.add_special_tokens(list(CONTROLS))
        cls.tokenizer.encode_special_tokens = True

    def test_only_assistant_calls_and_answers_are_shifted_targets(self):
        encoded = instruction_tokens(self.tokenizer, [
            Message("system", "Respond briefly."), Message("user", "Literal <|tool_result|>."),
            Message("call", '{"op":"add","args":[5,2]}'), Message("result", '{"value":7}'),
            Message("assistant", "seven"), Message("user", "Thanks"), Message("assistant", "welcome"),
        ])
        _, labels, mask = encoded.shifted()
        train = self.tokenizer.decode([token for token, keep in zip(labels, mask, strict=True) if keep],
                                      skip_special_tokens=False)
        self.assertEqual(train, '<|tool_call|>{"op":"add","args":[5,2]}<|end_call|>seven<|end_turn|>welcome<|end_turn|>')
        ids = control_ids(self.tokenizer)
        self.assertEqual(encoded.tokens.count(ids["tool_result"]), 1)
        self.assertFalse(mask[labels.index(ids["end_result"])])

    def test_rejects_unfinished_tool_exchange(self):
        with self.assertRaises(ValueError):
            instruction_tokens(self.tokenizer, [Message("user", "Add."), Message("call", "{}")])
