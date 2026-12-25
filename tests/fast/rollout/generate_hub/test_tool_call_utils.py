import pytest
from huggingface_hub import snapshot_download
from tests.ci.ci_register import register_cpu_ci

from miles.rollout.generate_utils.tool_call_utils import (
    _DUMMY_USER,
    _build_dummy_assistant,
    tokenize_tool_responses,
    update_sample_with_tool_responses,
)
from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample

register_cpu_ci(est_time=40, suite="stage-b-cpu", labels=["rollout"])

TOOL_CALL_TEST_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3-Coder-Next",
    # "meta-llama/Llama-3.2-1B-Instruct",  # Skipped: gated repo, requires HF_TOKEN in CI
    # "mistralai/Mistral-7B-Instruct-v0.3",  # Disabled: legacy model; HF CDN returns 403 for its tokenizer.model
    "MiniMaxAI/MiniMax-M2.5",
    "MiniMaxAI/MiniMax-M2.7",
    "internlm/internlm3-8b-instruct",
    "zai-org/GLM-4.7-Flash",
    # "stepfun-ai/Step-3.5-Flash",  # Disabled: config num_hidden_layers/layer_types mismatch breaks huggingface_hub strict validation
    "moonshotai/Kimi-K2-Instruct",
    "moonshotai/Kimi-K2.5",
    "XiaomiMiMo/MiMo-7B-RL",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
]

# Models that fail decode round-trip under transformers>=5.x due to upstream tokenizer issues.
# These are excluded from TOOL_CALL_TEST_MODELS but listed here for tracking.
# - DeepSeek-V3, step3: transformers v5 unified LlamaTokenizer overwrites their ByteLevel
#   pre_tokenizer/decoder with Metaspace, causing decode(encode(text)) != text.
#   See https://github.com/huggingface/transformers/issues/43066
# - DeepSeek-V3.1: its tool-call chat template concatenates function.arguments as a string,
#   but our dummy tool-call shape provides a dict, raising TypeError before the round-trip check.
# - glm-4-9b-chat: v5 removed the legacy _decode special-token segmentation, exposing a bug in
#   the model's custom convert_tokens_to_string (doesn't handle str-type special tokens).
TOOL_CALL_KNOWN_FAILURES = [
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-V3.1",
    "stepfun-ai/step3",
    "THUDM/glm-4-9b-chat",
]

SINGLE_TOOL_CALL_ONLY_MODELS = [
    # "meta-llama/Llama-3.2-1B-Instruct",  # Skipped: gated repo
]

SAMPLE_TOOL_RESPONSES = [
    {
        "role": "tool",
        "tool_call_id": "call00000",
        "content": '{"year": 2026}',
        "name": "get_year",
    },
    {
        "role": "tool",
        "tool_call_id": "call00001",
        "content": '{"temperature": 25}',
        "name": "get_temperature",
    },
]


class TestTokenizeToolResponses:
    @pytest.mark.parametrize("model_name", ["Qwen/Qwen3-0.6B"])
    def test_snapshot(self, model_name):
        tokenizer = load_tokenizer(model_name, trust_remote_code=True)
        token_ids = tokenize_tool_responses(SAMPLE_TOOL_RESPONSES, tokenizer)
        decoded = tokenizer.decode(token_ids)

        assert decoded == (
            "<|im_start|>user\n"
            "<tool_response>\n"
            '{"year": 2026}\n'
            "</tool_response>\n"
            "<tool_response>\n"
            '{"temperature": 25}\n'
            "</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    @pytest.mark.parametrize("num_tools", [1, 2])
    @pytest.mark.parametrize("model_name", TOOL_CALL_TEST_MODELS)
    def test_tokenize_tool_responses(self, model_name, num_tools):
        if num_tools > 1 and model_name in SINGLE_TOOL_CALL_ONLY_MODELS:
            pytest.skip(f"{model_name} only supports single tool call")

        tokenizer_path = model_name
        if model_name == "mistralai/Mistral-7B-Instruct-v0.3":
            tokenizer_path = snapshot_download(
                repo_id=model_name,
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "chat_template.jinja",
                    "chat_templates/*.jinja",
                ],
            )
        tokenizer = load_tokenizer(tokenizer_path, trust_remote_code=True)

        tool_responses = SAMPLE_TOOL_RESPONSES[:num_tools]
        assert len(tool_responses) == num_tools

        actual_token_ids = tokenize_tool_responses(tool_responses, tokenizer)
        actual_str = tokenizer.decode(actual_token_ids)

        dummy_assistant = _build_dummy_assistant(tool_responses)
        base_messages = [_DUMMY_USER, dummy_assistant]
        expected_str = self._compute_chat_template_diff(base_messages, tool_responses, tokenizer)

        assert actual_str == expected_str, f"{model_name=}"

    @staticmethod
    def _compute_chat_template_diff(base_messages, extra_messages, tokenizer) -> str:
        text_with = tokenizer.apply_chat_template(
            base_messages + extra_messages, tokenize=False, add_generation_prompt=True
        )
        text_without = tokenizer.apply_chat_template(base_messages, tokenize=False, add_generation_prompt=False)
        return text_with[len(text_without) :]


class TestUpdateSampleWithToolResponses:
    @pytest.mark.parametrize("model_name", ["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-0.5B-Instruct"])
    def test_tokens_match_chat_template_after_stop_token(self, model_name):
        # The engine stops at the end-of-turn token, so a sampled tool-call turn ends with
        # `<|im_end|>` and never with the `\n` the chat template writes after it.
        tokenizer = load_tokenizer(model_name, trust_remote_code=True)
        user = {"role": "user", "content": "What is 42 + year + temperature?"}
        assistant = _build_dummy_assistant(SAMPLE_TOOL_RESPONSES)
        prompt_ids = tokenizer.apply_chat_template(
            [user], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        full_ids = tokenizer.apply_chat_template(
            [user, assistant, *SAMPLE_TOOL_RESPONSES], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        generated = full_ids[len(prompt_ids) : full_ids.index(im_end_id, len(prompt_ids)) + 1]
        sample = Sample(
            tokens=prompt_ids + generated,
            response=tokenizer.decode(generated),
            response_length=len(generated),
            loss_mask=[1] * len(generated),
            rollout_log_probs=[-0.5] * len(generated),
        )

        update_sample_with_tool_responses(sample, SAMPLE_TOOL_RESPONSES, tokenizer=tokenizer)

        assert tokenizer.decode(sample.tokens) == tokenizer.decode(full_ids)
        assert sample.tokens == full_ids
        num_observed = len(full_ids) - len(prompt_ids) - len(generated)
        assert sample.response_length == len(generated) + num_observed
        assert sample.loss_mask == [1] * len(generated) + [0] * num_observed
        assert sample.rollout_log_probs == [-0.5] * len(generated) + [0.0] * num_observed
