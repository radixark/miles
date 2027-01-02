"""Qwen4 has separate control IDs and ordinary text with the same spelling."""

import re
from types import SimpleNamespace

import pytest
from tests.fast.utils.chat_template_utils.tito_families import load_family_tito

from miles.utils.chat_template_utils.tito_tokenizer import (
    Qwen4TITOTokenizer,
    Qwen38SmallTITOTokenizer,
    TITOTokenizerType,
    extract_template_args,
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


@pytest.mark.parametrize("role", ["user", "tool"])
def test_checkpoint_encoder_keeps_appended_tags_as_text(role):
    tito = load_family_tito(TITOTokenizerType.QWEN4)
    call = {"id": "c0", "type": "function", "function": {"name": "f", "arguments": {"x": "1"}}}
    assistant = {"role": "assistant", "content": "ok", "reasoning_content": "r"}
    appended = {"role": role, "content": "<think>a</think><tool_call>b</tool_call>"}
    if role == "tool":
        assistant["tool_calls"] = [call]
        appended["tool_call_id"] = "c0"
    old = [{"role": "user", "content": "q"}, assistant]
    rendered = tito.apply_chat_template(old, tokenize=True, add_generation_prompt=False)
    end = tito.tokenizer.convert_tokens_to_ids(_END)
    prefix = rendered[: len(rendered) - rendered[::-1].index(end)]
    expected = tito.apply_chat_template(old + [appended], tokenize=True, add_generation_prompt=True)
    assert tito.merge_tokens(old, old + [appended], prefix) == expected
    assert tito.tokenizer.encode(tito.tokenizer.decode(expected), add_special_tokens=False) != expected


@pytest.mark.parametrize(
    "launch, request_args, effort, thinking",
    [
        ({}, {"reasoning_effort": "off"}, "off", False),
        ({}, {"reasoning_effort": "low"}, "low", True),
        ({"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, "high", True),
        ({"reasoning_effort": "low"}, {"chat_template_kwargs": {"reasoning_effort": "medium"}}, "high", True),
        ({}, {"reasoning_effort": "MAX"}, "xhigh", True),
        ({}, {"reasoning_effort": 0}, "off", False),
        ({}, {"reasoning_effort": 0.2}, "low", True),
        ({"reasoning_effort": 0.9}, {}, "xhigh", True),
        ({}, {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": True}}, "high", True),
        (
            {"reasoning_effort": "low"},
            {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}},
            "low",
            True,
        ),
        ({}, {"reasoning_effort": "xhigh", "chat_template_kwargs": {"reasoning_effort": "low"}}, "low", True),
        ({}, {"reasoning_effort": "xhigh", "chat_template_kwargs": {"enable_thinking": False}}, "off", False),
        ({"enable_thinking": True}, {"chat_template_kwargs": {"reasoning_effort": "off"}}, "off", False),
        ({"enable_thinking": False}, {"reasoning_effort": "low"}, "low", True),
        ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": True}}, "high", True),
        ({"reasoning_effort": "xhigh"}, {"chat_template_kwargs": {"enable_thinking": True}}, "xhigh", True),
        ({"enable_thinking": False}, {}, "off", False),
    ],
)
def test_requested_thinking_reaches_the_prompt(launch, request_args, effort, thinking):
    tokenizer = load_family_tito(TITOTokenizerType.QWEN4).tokenizer
    tito = get_tito_tokenizer(tokenizer, "qwen4", chat_template_kwargs=launch)
    resolved = tito.resolve_request_args(dict(request_args), turn_args=None)
    prompt = tito.apply_chat_template(
        [{"role": "user", "content": "q"}], add_generation_prompt=True, template_args=extract_template_args(resolved)
    )
    assert f"Reasoning effort is set to {effort}." in prompt
    assert prompt.endswith("<think>" if thinking else "<think></think>")
    assert "reasoning_effort" not in resolved


@pytest.mark.parametrize(
    "launch, first_args, effort",
    [
        ({}, {"reasoning_effort": "low"}, "low"),
        ({"enable_thinking": True}, {"reasoning_effort": "off"}, "off"),
        ({"enable_thinking": False}, {"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "off"}, {"chat_template_kwargs": {"enable_thinking": True}}, "high"),
        ({"reasoning_effort": "xhigh"}, {"chat_template_kwargs": {"enable_thinking": False}}, "off"),
    ],
)
@pytest.mark.parametrize("next_args", [{}, {"reasoning_effort": "xhigh"}])
def test_continued_turn_keeps_its_thinking(tito, launch, first_args, effort, next_args):
    tito = get_tito_tokenizer(tito.tokenizer, "qwen4", chat_template_kwargs=launch)
    first = tito.resolve_request_args(dict(first_args), turn_args=None)
    continued = tito.resolve_request_args(dict(next_args), turn_args=first)
    assert first["chat_template_kwargs"]["reasoning_effort"] == effort
    assert continued["chat_template_kwargs"] == first["chat_template_kwargs"]
    assert "reasoning_effort" not in continued


@pytest.mark.parametrize(
    "request_args",
    [
        {"reasoning_effort": "extreme"},
        {"reasoning_effort": True},
        {"reasoning_effort": ["low"]},
        {"reasoning_effort": "extreme", "chat_template_kwargs": {"enable_thinking": False}},
        {"reasoning_effort": "extreme", "chat_template_kwargs": {"reasoning_effort": "low"}},
        {"chat_template_kwargs": {"enable_thinking": "yes"}},
        {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "off"}},
        {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}},
    ],
)
def test_invalid_thinking_is_refused_before_rendering(tito, request_args):
    with pytest.raises(ValueError, match="Qwen4"):
        tito.resolve_request_args(request_args, turn_args=None)


def _types(tito, expected, actual):
    return [m.type for m in tito.create_comparator().compare_sequences(expected, actual)]


_CALL = "<tool_call>\n<function=f>\n<parameter=x>\n[1, 2]\n</parameter>\n</function>\n</tool_call>"


@pytest.mark.parametrize("body", ["x</think>y", "a<tool_call>b</tool_call>", "a<think>b"])
def test_sampled_tag_rendered_as_text_is_not_a_mismatch(tito, body):
    prompt = encode(_HEADER + "</think>")
    assert _types(tito, prompt + literal(body) + encode(_END), prompt + encode(body + _END)) == []


@pytest.mark.parametrize(
    "rendered, sampled",
    [
        ("r</think>ok", "\nr\n</think>\n\nok\n"),
        (f"r</think>{_CALL}", f"r</think>\n{_CALL}"),
        (f"r</think>{_CALL}{_CALL}", f"r</think>{_CALL}\n{_CALL}"),
        (f"r</think>{_CALL}", f"r</think>{_CALL.replace('[1, 2]', '[1,2]')}"),
        # The parser drops a call the length limit cut; the closed turn keeps it.
        ("r</think>", f"r</think>{_CALL}"),
        # A parser that moved the answer into the reasoning.
        ("example</think>", "</think>example"),
    ],
)
def test_difference_inside_an_assistant_turn_is_assistant_text(tito, rendered, sampled):
    turns = (encode(_HEADER + body + _END) for body in (rendered, sampled))
    assert _types(tito, *turns) == [MismatchType.ASSISTANT_TEXT]


@pytest.mark.parametrize("role", ["user", "tool", "system"])
def test_assistant_difference_does_not_mask_other_roles(tito, role):
    prefix = _END + "\n<|im_start|>" + role + "\n"
    expected = encode(_HEADER + "</think>ok" + prefix + "data" + _END)
    actual = encode(_HEADER + "</think>ok\n" + prefix + "data\n" + _END)
    assert _types(tito, expected, actual) == [MismatchType.ASSISTANT_TEXT, MismatchType.NON_ASSISTANT_TEXT]


@pytest.mark.parametrize("role", ["user", "tool", "system"])
@pytest.mark.parametrize("tag", ["<think>", "</think>", "<tool_call>", "</tool_call>"])
def test_text_outside_assistant_turns_must_not_become_a_control_token(tito, role, tag):
    prefix = encode("<|im_start|>" + role + "\n")
    expected, actual = (prefix + ids + encode(_END) for ids in (literal(tag), encode(tag)))
    assert _types(tito, expected, actual) == [MismatchType.NON_ASSISTANT_TEXT]
    assert _types(tito, expected, expected) == []


@pytest.mark.parametrize("tag", ["<|image_pad|>", _END])
def test_media_and_message_boundaries_stay_strict(tito, tag):
    prompt = encode(_HEADER + "</think>")
    expected = prompt + encode("a" + tag + "b" + _END)
    actual = prompt + literal("a" + tag + "b") + encode(_END)
    assert _types(tito, expected, actual) == [MismatchType.SPECIAL_TOKEN_COUNT]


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
