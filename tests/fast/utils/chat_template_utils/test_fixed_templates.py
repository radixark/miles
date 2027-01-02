"""Unit tests for ``resolve_fixed_chat_template`` — one template per family.

Each ``TITOTokenizer`` subclass registers a single ``FIXED_TEMPLATE``:
template path, required kwargs, and the role surface that renderer supports.
"""

import json
import os
from unittest.mock import MagicMock

import pytest
from miles.utils.chat_template_utils import TEMPLATE_DIR, TITOTokenizerType, resolve_fixed_chat_template
from miles.utils.chat_template_utils.template import apply_chat_template, apply_chat_template_from_str
from miles.utils.chat_template_utils.tito_tokenizer import (
    ALL_APPEND_ROLES,
    DeepSeekV4TITOTokenizer,
    FixedTemplate,
    MinimaxM25TITOTokenizer,
    MinimaxM27TITOTokenizer,
    Qwen3TITOTokenizer,
    Qwen35TITOTokenizer,
    Qwen36TITOTokenizer,
    Qwen38SmallTITOTokenizer,
    TITOTokenizer,
)

_EXPECTED_FIXED_TEMPLATES = {
    TITOTokenizerType.QWEN3: ("qwen3_fixed.jinja", {"clear_thinking": False}),
    TITOTokenizerType.QWEN4: (None, {"preserve_thinking": True}),
    TITOTokenizerType.QWEN35: ("qwen3.5_fixed.jinja", {"preserve_thinking": True}),
    TITOTokenizerType.QWEN36: ("qwen3.6_fixed.jinja", {"preserve_thinking": True}),
    TITOTokenizerType.QWEN38_SMALL: (
        "qwen3.8_small_and_flash_next_fixed.jinja",
        {"preserve_thinking": True},
    ),
    TITOTokenizerType.QWEN4_EXP: (
        "qwen3.8_small_and_flash_next_fixed.jinja",
        {"preserve_thinking": True},
    ),
    TITOTokenizerType.QWENNEXT: ("qwen3_thinking_2507_and_next_fixed.jinja", {"clear_thinking": False}),
    TITOTokenizerType.GLM47: (None, {"clear_thinking": False}),
    TITOTokenizerType.GLM53: (None, {"clear_thinking": False, "enable_thinking": True}),
    TITOTokenizerType.NEMOTRON3: (None, {"truncate_history_thinking": False}),
    TITOTokenizerType.KIMI25: ("kimi_k25_fixed.jinja", {"preserve_thinking": True}),
    TITOTokenizerType.KIMI26: (None, {"preserve_thinking": True}),
    TITOTokenizerType.KIMI_K3: (None, {}),
    TITOTokenizerType.MINIMAX_M25: ("minimax_m25_fixed.jinja", {"clear_thinking": False}),
    TITOTokenizerType.MINIMAX_M27: ("minimax_m27_fixed.jinja", {"clear_thinking": False}),
    TITOTokenizerType.DEEPSEEKV32: (None, {"drop_thinking": False}),
    TITOTokenizerType.DEEPSEEKV4: (None, {}),
    TITOTokenizerType.DEEPSEEKV41: (None, {}),
    TITOTokenizerType.INKLING: ("inkling_fixed.jinja", {}),
    TITOTokenizerType.MUSE_SPARK: ("muse_spark_fixed.jinja", {}),
    TITOTokenizerType.ERGO: (None, {}),
    TITOTokenizerType.GEMMA4: ("gemma4_fixed.jinja", {"preserve_thinking": True, "enable_thinking": True}),
}


def test_every_non_default_family_is_covered():
    # New families must register a FIXED_TEMPLATE and take a row here.
    assert set(_EXPECTED_FIXED_TEMPLATES) == set(TITOTokenizerType) - {TITOTokenizerType.DEFAULT}


@pytest.mark.parametrize(
    "tito_model", list(_EXPECTED_FIXED_TEMPLATES), ids=[t.value for t in _EXPECTED_FIXED_TEMPLATES]
)
def test_family_resolves_template_and_preserve_think_kwargs(tito_model):
    # Every family pins its preserve-think kwargs unconditionally, so renders
    # stay append-only regardless of which roles the harness appends.
    expected_template, expected_kwargs = _EXPECTED_FIXED_TEMPLATES[tito_model]
    path, kwargs = resolve_fixed_chat_template(tito_model)
    if expected_template is None:
        assert path is None
    else:
        assert path == str(TEMPLATE_DIR / expected_template)
        assert os.path.isfile(path)
    assert kwargs == expected_kwargs


def test_default_family_uses_native_template():
    assert resolve_fixed_chat_template(TITOTokenizerType.DEFAULT) == (None, {})


def test_fixed_template_defaults_to_all_roles():
    fixed = FixedTemplate()
    assert fixed.allowed_append_roles == ALL_APPEND_ROLES
    assert isinstance(fixed.allowed_append_roles, frozenset)
    assert TITOTokenizer.FIXED_TEMPLATE == fixed


def test_fixed_template_rejects_unknown_role():
    with pytest.raises(ValueError, match="Unknown FixedTemplate allowed_append_roles"):
        FixedTemplate(allowed_append_roles=frozenset({"developer"}))


def test_continuation_roles_default_to_the_append_surface():
    fixed = FixedTemplate(allowed_append_roles=frozenset({"tool", "user"}))
    assert fixed.roles_after_tool_call == fixed.roles_after_no_tool_call == frozenset({"tool", "user"})
    assert fixed.roles_after({"role": "assistant", "tool_calls": [{"id": "call_0"}]}) == fixed.roles_after_tool_call
    assert fixed.roles_after({"role": "assistant", "content": "done"}) == fixed.roles_after_no_tool_call


@pytest.mark.parametrize(
    "continuation,match",
    [
        ({"roles_after_no_tool_call": frozenset({"system"})}, "outside allowed_append_roles"),
        ({"roles_after_tool_call": frozenset({"system", "tool"})}, "outside allowed_append_roles"),
        ({"roles_after_tool_call": frozenset({"user"})}, "must allow the 'tool' messages"),
    ],
)
def test_fixed_template_rejects_invalid_continuation_roles(continuation, match):
    with pytest.raises(ValueError, match=match):
        FixedTemplate(allowed_append_roles=frozenset({"tool", "user"}), **continuation)


@pytest.mark.parametrize(
    "tokenizer_cls",
    [
        DeepSeekV4TITOTokenizer,
        Qwen35TITOTokenizer,
        Qwen36TITOTokenizer,
        Qwen38SmallTITOTokenizer,
        MinimaxM25TITOTokenizer,
        MinimaxM27TITOTokenizer,
    ],
)
def test_restricted_fixed_template_excludes_mid_session_system(tokenizer_cls):
    assert tokenizer_cls.FIXED_TEMPLATE.allowed_append_roles == frozenset({"tool", "user", "assistant"})


def test_string_tito_model_accepted():
    assert resolve_fixed_chat_template("qwen3") == resolve_fixed_chat_template(TITOTokenizerType.QWEN3)


def test_kwargs_are_copied_not_shared(monkeypatch):
    # Mutating the returned kwargs must not leak into the registration.
    monkeypatch.setattr(
        Qwen3TITOTokenizer,
        "FIXED_TEMPLATE",
        FixedTemplate(template=None, extra_kwargs={"clear_thinking": False}),
    )
    _path, kwargs = resolve_fixed_chat_template(TITOTokenizerType.QWEN3)
    kwargs["clear_thinking"] = True
    assert Qwen3TITOTokenizer.FIXED_TEMPLATE.extra_kwargs == {"clear_thinking": False}


@pytest.mark.parametrize(
    ("tokenizer_cls", "chat_template_kwargs"),
    [
        (Qwen3TITOTokenizer, {"clear_thinking": True}),
        (Qwen38SmallTITOTokenizer, {"preserve_thinking": False}),
    ],
)
def test_registered_kwargs_override_conflicting_launch_values(tokenizer_cls, chat_template_kwargs):
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1]
    tito = tokenizer_cls(tokenizer, chat_template_kwargs=chat_template_kwargs)
    assert tito.chat_template_kwargs == tokenizer_cls.FIXED_TEMPLATE.extra_kwargs


@pytest.mark.parametrize(
    ("family", "expected_boolean", "expected_nothing"),
    [
        (TITOTokenizerType.QWEN35, "False", "None"),
        (TITOTokenizerType.QWEN36, "false", "null"),
    ],
)
def test_qwen35_and_qwen36_preserve_family_tool_argument_serialization(family, expected_boolean, expected_nothing):
    template_path, kwargs = resolve_fixed_chat_template(family)
    assert template_path is not None
    with open(template_path, encoding="utf-8") as template_file:
        chat_template = template_file.read()
    rendered = apply_chat_template_from_str(
        chat_template,
        [
            {"role": "user", "content": "call"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "f",
                            "arguments": {
                                "string": "value",
                                "boolean": False,
                                "number": 3,
                                "nothing": None,
                                "array": [1, 2],
                                "object": {"a": 1},
                            },
                        },
                    }
                ],
            },
        ],
        add_generation_prompt=False,
        **kwargs,
    )
    assert "<parameter=string>\nvalue\n</parameter>" in rendered
    assert f"<parameter=boolean>\n{expected_boolean}\n</parameter>" in rendered
    assert "<parameter=number>\n3\n</parameter>" in rendered
    assert f"<parameter=nothing>\n{expected_nothing}\n</parameter>" in rendered
    assert "<parameter=array>\n[1, 2]\n</parameter>" in rendered
    assert '<parameter=object>\n{"a": 1}\n</parameter>' in rendered


# Inkling names the function on tool-call and tool-result headers; Inkling2 (SGLang's renderer) names neither.
@pytest.mark.parametrize(("tool_name_headers", "header"), [(True, "f"), (False, "")])
def test_inkling_tool_headers_name_the_function_only_when_enabled(tool_name_headers, header):
    template_path, _ = resolve_fixed_chat_template(TITOTokenizerType.INKLING)
    with open(template_path, encoding="utf-8") as template_file:
        chat_template = template_file.read()
    rendered = apply_chat_template_from_str(
        chat_template,
        [
            {"role": "user", "content": "call"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}],
            },
            {"role": "tool", "tool_call_id": "c", "content": "ok"},
        ],
        add_generation_prompt=False,
        tool_name_headers=tool_name_headers,
    )
    assert f"<|message_model|>{header}<|content_invoke_tool_json|>" in rendered
    assert f"<|message_tool|>{header}<|content_text|>ok" in rendered


@pytest.mark.parametrize(("model_type", "default"), [("inkling_mm_model", True), ("inkling2", False)])
def test_inkling_tool_header_default_can_be_overridden(tmp_path, model_type, default):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    tokenizer = MagicMock(name_or_path=str(tmp_path))
    messages = [{"role": "user", "content": "call"}]

    apply_chat_template(messages, tokenizer=tokenizer)
    assert tokenizer.apply_chat_template.call_args.kwargs["tool_name_headers"] is default
    apply_chat_template(messages, tokenizer=tokenizer, tool_name_headers=not default)
    assert tokenizer.apply_chat_template.call_args.kwargs["tool_name_headers"] is not default
