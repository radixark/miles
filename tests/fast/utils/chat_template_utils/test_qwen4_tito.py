"""Qwen4 has separate control IDs and ordinary text with the same spelling."""

import re
from types import SimpleNamespace

import pytest

from miles.utils.chat_template_utils.tito_tokenizer import (
    Qwen4TITOTokenizer,
    Qwen38SmallTITOTokenizer,
    get_tito_tokenizer,
)
from miles.utils.chat_template_utils.token_seq_comparator import MismatchType


class _Tokenizer:
    name_or_path = "test-qwen4"
    tags = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|image_pad|>")
    all_special_ids = list(range(len(tags)))
    pattern = re.compile("(" + "|".join(map(re.escape, tags)) + ")")

    def convert_tokens_to_ids(self, tag):
        return self.tags.index(tag)

    def tokenize_segment(self, text, *, allow_special=False):
        if not allow_special:
            return [ord(c) + 100 for c in text]
        return [
            tok
            for part in self.pattern.split(text)
            for tok in ([self.tags.index(part)] if part in self.tags else self.tokenize_segment(part))
        ]

    def encode(self, text, add_special_tokens=False):
        return self.tokenize_segment(text, allow_special=True)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.tags[i] if i < len(self.tags) else chr(i - 100) for i in ids)

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, **kwargs):
        ids = []
        for message in messages:
            ids.extend(self.encode("<|im_start|>" + message["role"] + "\n"))
            ids.extend(self.tokenize_segment(message["content"]))
            ids.extend(self.encode("<|im_end|>\n"))
        if add_generation_prompt:
            ids.extend(self.encode(_HEADER))
        return ids if tokenize else self.decode(ids)


_HEADER = "<|im_start|>assistant\n<think>"
_END = "<|im_end|>"
_tok = _Tokenizer()
encode = _tok.encode
literal = _tok.tokenize_segment


@pytest.fixture
def tito():
    return get_tito_tokenizer(_tok, "qwen4")


def test_only_native_qwen4_uses_segment_encoding(tito):
    assert isinstance(tito, Qwen4TITOTokenizer)
    assert isinstance(get_tito_tokenizer(_tok, "qwen4exp"), Qwen4TITOTokenizer)
    assert type(get_tito_tokenizer(_tok, "qwen38small")) is Qwen38SmallTITOTokenizer
    legacy = SimpleNamespace(encode=encode, convert_tokens_to_ids=_tok.convert_tokens_to_ids)
    assert type(get_tito_tokenizer(legacy, "qwen4exp")) is Qwen38SmallTITOTokenizer


@pytest.mark.parametrize("role", ["user", "tool"])
def test_appended_text_cannot_inject_controls(tito, role):
    old = [{"role": "assistant", "content": "prior"}]
    new = old + [{"role": role, "content": "<think><tool_call><|im_end|>"}]
    prefix = tito.apply_chat_template(old, tokenize=True, add_generation_prompt=False)[:-1]
    assert tito.merge_tokens(old, new, prefix) == tito.apply_chat_template(
        new, tokenize=True, add_generation_prompt=True
    )


@pytest.mark.parametrize("body", [" ok\n", "\n", "x</think>y", "a<tool_call>b</tool_call>"])
def test_assistant_data_round_trip(tito, body):
    prompt = encode(_HEADER + "</think>")
    expected = prompt + literal(body.strip()) + encode(_END + "\n")
    actual = prompt + encode(body + _END)
    before = actual.copy()
    assert tito.create_comparator().compare_sequences(expected, actual) == []
    assert actual == before


@pytest.mark.parametrize("suffix", ["", "<tool_call>example"])
def test_literal_think_split_by_text_parser(tito, suffix):
    text = "example <think> in text"
    expected = encode(_HEADER) + literal(text) + encode("</think>") + literal(suffix) + encode(_END)
    actual = encode(_HEADER + "</think>") + literal(text + "\n" + suffix) + encode(_END)
    compare = tito.create_comparator().compare_sequences
    assert compare(expected, actual) == []
    assert compare(expected, actual[:-1] + literal("changed") + encode(_END))


@pytest.mark.parametrize("role", ["user", "tool", "system"])
def test_benign_assistant_delta_cannot_mask_other_roles(tito, role):
    prefix = "<|im_start|>" + role + "\n"
    expected = encode(_HEADER + "</think>ok" + _END + "\n" + prefix + "data" + _END)
    actual = encode(_HEADER + "</think>ok\n" + _END + "\n" + prefix + "data\n" + _END)
    diffs = tito.create_comparator().compare_sequences(expected, actual)
    assert [m.type for m in diffs] == [MismatchType.NON_ASSISTANT_TEXT]


def test_preserve_assistant_diagnostics(tito):
    expected = encode(_HEADER + "reason</think>a b" + _END)
    actual = encode(_HEADER + "changed</think>a  b" + _END)
    diffs = tito.create_comparator().compare_sequences(expected, actual)
    assert [m.type for m in diffs] == [MismatchType.ASSISTANT_TEXT, MismatchType.ASSISTANT_TEXT]


def test_literal_control_equivalence_does_not_allow_a_different_payload(tito):
    prompt = encode(_HEADER + "</think>")
    expected = prompt + literal("a<tool_call>x</tool_call>") + encode(_END)
    actual = prompt + encode("a<tool_call>y</tool_call>" + _END)
    diffs = tito.create_comparator().compare_sequences(expected, actual)
    assert [m.type for m in diffs] == [MismatchType.SPECIAL_TOKEN_COUNT]


def test_multiple_assistants_keep_tool_result_strict(tito):
    prefix = encode(_HEADER + "</think>")
    tool = encode(_END + "\n<|im_start|>tool\nOK" + _END + "\n")
    expected = prefix + literal("x</think>") + tool + prefix + encode("y" + _END)
    actual = prefix + encode("x</think>") + tool + prefix + encode("y\n" + _END)
    assert not tito.create_comparator().compare_sequences(expected, actual)
    damaged = prefix + encode("x</think>") + tool[:-3] + prefix + encode("y\n" + _END)
    assert tito.create_comparator().compare_sequences(expected, damaged)[0].type == MismatchType.SPECIAL_TOKEN_COUNT


@pytest.mark.parametrize("tag", ["<|image_pad|>", "<|im_end|>", "<think>", "<tool_call>"])
def test_required_controls_cannot_be_replaced_by_literal_text(tito, tag):
    prompt = encode(_HEADER + "</think>")
    expected = prompt + encode("a" + tag + "b" + _END)
    actual = prompt + literal("a" + tag + "b") + encode(_END)
    diffs = tito.create_comparator().compare_sequences(expected, actual)
    assert [m.type for m in diffs] == [MismatchType.SPECIAL_TOKEN_COUNT]


def test_truncation_uses_token_ids(tito):
    prompt = encode(_HEADER + "</think>")
    for tag in ("<think>", "<tool_call>"):
        ids = prompt + literal("example " + tag)
        assert tito.cut_kind(ids, len(prompt)) == "answer"
        assert tito.close_truncated_turn(ids, len(prompt)) == encode(_END)
        assert not tito.check_turn_structure(ids + encode(_END), (len(prompt), len(ids) + 1))
    opened = encode(_HEADER)
    reasoning = opened + literal("quoted </think>")
    assert tito.cut_kind(reasoning, len(opened)) == "reasoning"
    assert tito.close_truncated_turn(reasoning, len(opened)) == encode("</think>" + _END)
    call = prompt + encode("<tool_call>\n<function=f>\n<parameter=x>\nvalue")
    assert tito.cut_kind(call, len(prompt)) == "tool_call"
    suffix = tito.close_truncated_turn(call, len(prompt))
    assert suffix == encode("\n</parameter>\n</function>\n</tool_call>" + _END)
