from tests.ci.ci_register import register_cuda_ci, register_rocm_ci
from tests.ci.metric_history import register_ci_gate
from tests.e2e.sglang.test_session_server_multi_role._common import ModelConfig, run_both_versions

# `long` keeps this out of nightly, where this model caused no failure from 2026-12-09 to 2026-12-30.
register_cuda_ci(
    est_time=1500, suite="stage-c-2-gpu-h200", labels=["long"], hardware=["hopper", "blackwell"], num_gpus=2
)
register_rocm_ci(est_time=700, suite="stage-c-2-gpu-mi350", labels=["sglang"])
# Each rate covers 32 sessions, so it moves in 1/32 steps and healthy runs land up to 0.125 above the mean.
register_ci_gate(
    metric_key="rollout/tito_session_mismatch_rate/v1/assistant_text",
    constraint={"rel_up": 1.0, "abs_floor_up": 0.15, "rel_down": 1.0},
)
register_ci_gate(
    metric_key="rollout/tito_session_mismatch_rate/v2/assistant_text",
    constraint={"rel_up": 1.0, "abs_floor_up": 0.15, "rel_down": 1.0},
)


CONFIG = ModelConfig(
    model_name="Qwen/Qwen3.8-27B-FP8",
    reasoning_parser="qwen3",
    tool_call_parser="qwen3_coder",
    tito_model="qwen38small",
    num_gpus=2,
    kv_cache_dtype="fp8_e4m3",
    mamba_full_memory_ratio=4.59,
    cycles=2,
    # OpenAI assistant_text drift is sampling noise here: 0-7/32 per rollout over
    # 46 nightly passes (median 2/32); 7/32 tripped the 0.2 default once.
    assistant_text_threshold=0.3,
    # Anthropic tool-call conversion changes raw assistant serialization;
    # keep this endpoint-only formatting mismatch soft while hard gates stay at 0.
    anthropic_assistant_text_threshold=1.0,
    anthropic_intermediate_system_expectation="forbidden",
)


def test_qwen38small():
    run_both_versions(CONFIG)


if __name__ == "__main__":
    test_qwen38small()
