"""Unit tests for ``verify_append_only_via_tito_instance`` /
``run_all_checks_via_tito``: PASS on registered TITO families, FAIL on the
unfixed Qwen3 chat template, FAIL on a test-local ``_BuggyQwen3TITOTokenizer``
that omits the ``\\n`` insertion at the ``<|im_end|>`` boundary.
"""

from copy import deepcopy

import pytest
from huggingface_hub import snapshot_download
from tests.ci.ci_register import register_cpu_ci
from transformers import AutoTokenizer

register_cpu_ci(est_time=40, suite="stage-b-cpu", labels=["rollout"])


from miles.utils.chat_template_utils import TITOTokenizerType, resolve_fixed_chat_template
from miles.utils.chat_template_utils.tito_tokenizer import GLM47TITOTokenizer, Qwen3TITOTokenizer
from miles.utils.test_utils.chat_template_verify import (
    run_all_checks_via_tito,
    verify_append_only_via_tito,
    verify_append_only_via_tito_instance,
)
from miles.utils.test_utils.mock_trajectories import ParallelToolsTrajectory, SingleToolTrajectory

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _setup_tokenizer_with_registered_template(
    model_id: str,
    family: TITOTokenizerType,
):
    """Mirror what production wiring does at startup.

    Loads tokenizer, resolves the family's ``FIXED_TEMPLATE`` (resolution is
    role-independent), and applies the fixed template (if any) onto
    ``tokenizer.chat_template``. Returns ``(tokenizer, extra_kwargs)``.

    A fresh tokenizer instance per call avoids state-mutation hazards from
    overwriting ``chat_template``.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    fixed_path, extra_kwargs = resolve_fixed_chat_template(family)
    if fixed_path is not None:
        with open(fixed_path) as f:
            tokenizer.chat_template = f.read()
    return tokenizer, dict(extra_kwargs)


# ---------------------------------------------------------------------------
# (1) PASS on registered families
# ---------------------------------------------------------------------------


_PASS_PARAMS = [
    pytest.param(TITOTokenizerType.QWEN3, "Qwen/Qwen3-0.6B", id="qwen3"),
    pytest.param(TITOTokenizerType.QWEN35, "Qwen/Qwen3.5-0.8B", id="qwen35"),
    pytest.param(TITOTokenizerType.QWEN36, "Qwen/Qwen3.6-35B-A3B", id="qwen36"),
    pytest.param(TITOTokenizerType.QWEN38_SMALL, "Qwen/Qwen3.8-27B", id="qwen38small"),
    pytest.param(TITOTokenizerType.QWEN4_EXP, "Qwen/Qwen3.8-Flash-Next", id="qwen4exp"),
    pytest.param(TITOTokenizerType.QWENNEXT, "Qwen/Qwen3-4B-Thinking-2507", id="qwennext"),
    pytest.param(TITOTokenizerType.GLM47, "zai-org/GLM-4.7-Flash", id="glm47"),
    pytest.param(TITOTokenizerType.GLM53, "zai-org/GLM-5.3", id="glm53"),
    pytest.param(TITOTokenizerType.GLM53, "zai-org/GLM-5.3-Flash", id="glm53_flash"),
]


@pytest.mark.parametrize("family,model_id", _PASS_PARAMS)
def test_via_tito_pass_on_registered_families(family, model_id):
    """Registered TITO families round-trip cleanly via decode-roundtrip."""
    tokenizer, extra_kwargs = _setup_tokenizer_with_registered_template(model_id, family)
    results = run_all_checks_via_tito(
        tokenizer,
        family,
        thinking="on" if family == TITOTokenizerType.GLM53 else "both",
        extra_template_kwargs=extra_kwargs,
    )
    failures = [r for r in results if not r.passed]
    assert not failures, (
        f"Expected all PASS for {family.value} via TITO primitive; "
        f"got {len(failures)} FAIL(s) out of {len(results)}:\n"
        + "\n".join(f"  [{r.case_name}] {r.error}" for r in failures[:5])
    )


@pytest.mark.parametrize(
    "family,model_id",
    [
        pytest.param(TITOTokenizerType.GLM47, "zai-org/GLM-4.7-Flash", id="glm47"),
        pytest.param(TITOTokenizerType.GLM53, "zai-org/GLM-5.3", id="glm53"),
    ],
)
def test_via_tito_glm_never_replaces_a_stop_token(monkeypatch, family, model_id):
    """The verifier trims the boundary token before merging, so it passes even with stop-token replacement off."""
    monkeypatch.setattr(GLM47TITOTokenizer, "allow_stop_token_replace", False)
    tokenizer, extra_kwargs = _setup_tokenizer_with_registered_template(model_id, family)
    results = run_all_checks_via_tito(
        tokenizer,
        family,
        thinking="on" if family == TITOTokenizerType.GLM53 else "both",
        extra_template_kwargs=extra_kwargs,
    )
    failures = [r for r in results if not r.passed]
    assert results and not failures, "\n".join(f"  [{r.case_name}] {r.error}" for r in failures[:5])


@pytest.mark.parametrize("known_ids", [True, False], ids=["sorted_by_call", "unknown_id_keeps_order"])
@pytest.mark.parametrize("model_id", ["zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash"], ids=["glm53", "glm53_flash"])
def test_via_tito_glm53_places_shuffled_tool_results(model_id, known_ids):
    """The template sorts one turn's tool results into call order, or keeps message order when an id has no call.

    TITO renders the results without the real history, so its stand-in assistant must carry the stored calls.
    """
    tokenizer, extra_kwargs = _setup_tokenizer_with_registered_template(model_id, TITOTokenizerType.GLM53)
    messages = deepcopy(ParallelToolsTrajectory.MESSAGES)
    prefix, results = messages[:3], messages[:2:-1]
    if not known_ids:
        results[0]["tool_call_id"] = "call_unknown"

    result = verify_append_only_via_tito(
        tokenizer,
        TITOTokenizerType.GLM53,
        prefix + results,
        len(prefix),
        tools=ParallelToolsTrajectory.TOOLS,
        **extra_kwargs,
    )
    assert result.passed, result.error

    rendered = tokenizer.apply_chat_template(prefix + results, tokenize=False, **extra_kwargs)
    call_order = messages[3:]
    positions = [rendered.index(message["content"]) for message in (call_order if known_ids else results)]
    assert positions == sorted(positions)


# ---------------------------------------------------------------------------
# (1b) PASS on DeepSeek V4 / V4.1 (deepseek-recipe families, tokenizer only)
# ---------------------------------------------------------------------------


_DEEPSEEK_RECIPE_CHECKPOINTS = {
    TITOTokenizerType.DEEPSEEKV4: ("deepseek-ai/DeepSeek-V4-Flash", "60d8d70770c6776ff598c94bb586a859a38244f1"),
    TITOTokenizerType.DEEPSEEKV41: ("deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6"),
}


@pytest.mark.parametrize("family", list(_DEEPSEEK_RECIPE_CHECKPOINTS), ids=lambda family: family.value)
def test_via_tito_pass_on_deepseek_recipe_families(family):
    """V4 folds contiguous tool/user turns into one ``<｜User｜>`` block and
    always opens the next assistant turn; the subclass's real-history diff and
    opener strip must round-trip on both registered surfaces (the
    ``{tool, user}`` cuts land mid-user-block, on a plain-text junction).
    """
    repo, revision = _DEEPSEEK_RECIPE_CHECKPOINTS[family]
    path = snapshot_download(
        repo, revision=revision, allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json"]
    )
    tokenizer = AutoTokenizer.from_pretrained(path)
    _fixed_path, extra_kwargs = resolve_fixed_chat_template(family)
    results = run_all_checks_via_tito(
        tokenizer,
        family,
        thinking="both",
        extra_template_kwargs=dict(extra_kwargs),
    )
    failures = [r for r in results if not r.passed]
    assert not failures, (
        f"Expected all PASS for {family.value} via TITO primitive; "
        f"got {len(failures)} FAIL(s) out of {len(results)}:\n"
        + "\n".join(f"  [{r.case_name}] {r.error}" for r in failures[:5])
    )


# ---------------------------------------------------------------------------
# (2) FAIL on the original unfixed Qwen3 chat template
# ---------------------------------------------------------------------------


def test_via_tito_fail_on_original_qwen3_template():
    """The original Qwen3 chat template uses ``loop.last`` and breaks append-only.

    Bypass ``resolve_fixed_chat_template`` entirely — keep the HF default
    ``tokenizer.chat_template`` and assert the primitive surfaces a FAIL.
    """
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    # Do NOT overwrite tokenizer.chat_template — keep the broken HF default.

    # Cast wide: thinking=both + multi-user-turn surface so trajectories that
    # actually advance ``last_query_index`` between prefix and full are exercised.
    # Those are the ones where ``loop.index0 > ns.last_query_index`` truncation
    # in the original Qwen3 template renders the same assistant turn differently
    # depending on the boundary position.
    results = run_all_checks_via_tito(
        tokenizer,
        TITOTokenizerType.QWEN3,
        thinking="both",
    )
    failures = [r for r in results if not r.passed]
    assert failures, "Expected ≥1 FAIL on the original (unfixed) Qwen3 chat template; got all PASS."


# ---------------------------------------------------------------------------
# (3) FAIL on a test-local buggy subclass
# ---------------------------------------------------------------------------


class _BuggyQwen3TITOTokenizer(Qwen3TITOTokenizer):
    """Test-only Qwen3 variant with the ``\\n`` boundary insertion deleted.

    Real ``Qwen3TITOTokenizer.merge_tokens`` appends ``self._newline_id`` after
    a trailing ``<|im_end|>`` because the model stops without emitting the
    newline the chat template would otherwise produce.  This variant skips
    that fixup; the decode-roundtrip primitive is expected to surface it as a
    single-character diff at the prefix-suffix junction.
    """

    def merge_tokens(self, old_messages, new_messages, pretokenized_token_ids, *, template_args=None):
        incremental = self.tokenize_additional_messages(old_messages, new_messages, template_args=template_args)
        # Intentionally omit the `+\n` insertion — that's the bug we're catching.
        return list(pretokenized_token_ids) + incremental


def test_via_tito_fail_on_buggy_qwen3_subclass():
    """A buggy ``merge_tokens`` produces a junction-level diff that the verifier surfaces."""
    tokenizer, _ = _setup_tokenizer_with_registered_template("Qwen/Qwen3-0.6B", TITOTokenizerType.QWEN3)
    buggy = _BuggyQwen3TITOTokenizer(tokenizer)

    result = verify_append_only_via_tito_instance(
        buggy,
        tokenizer,
        deepcopy(SingleToolTrajectory.MESSAGES),
        pretokenized_num_message=3,
        tools=SingleToolTrajectory.TOOLS,
        case_name="buggy_qwen3-single_tool-N3",
    )
    assert not result.passed, "Expected FAIL on _BuggyQwen3TITOTokenizer (omits the `+\\n` boundary patch); got PASS."
    assert "Decode-roundtrip mismatch" in (
        result.error or ""
    ), f"Expected decode-roundtrip diff in error message; got: {result.error}"
