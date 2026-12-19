from __future__ import annotations

from typing import Any

from miles.rollout.session.config import SessionServerConfig


def make_session_server_config(**overrides: Any) -> SessionServerConfig:
    defaults: dict[str, Any] = dict(
        host="127.0.0.1",
        port=0,
        instance_id=None,
        backend_url="http://127.0.0.1:0",
        routing_key_header="X-SMG-Routing-Key",
        timeout=30,
        hf_checkpoint=None,
        chat_template_path=None,
        tito_model="default",
        allow_stop_token_replace=False,
        allow_truncated_continuation=False,
        apply_chat_template_kwargs=None,
        use_rollout_routing_replay=False,
        use_rollout_routing_replay_forcing=False,
        use_rollout_indexer_replay=False,
        rollout_indexer_topk_num_streams=None,
        replay_layer_splits=[],
        use_sampling_support_replay=False,
        sglang_speculative_algorithm=None,
        num_layers=None,
        moe_router_topk=None,
        save_debug_trajectory_data=None,
        lora_rank=0,
        lora_adapter_path=None,
        lora_train_only=False,
        use_session_server=None,
        session_server_auth=False,
        session_server_auth_token_file=None,
        session_message_matcher="strict",
        pause_generation_mode=None,
        session_sample_picker_path=None,
        session_sample_postprocessor_path=None,
        rollout_top_logprobs_num=0,
        rollout_sampling_logprobs_mode="selected",
        rollout_temperature=1.0,
        output_store_backend_config=None,
        multimodal_token_space_processing=False,
        shared_media_dir=None,
        inline_media=False,
    )
    defaults.update(overrides)
    return SessionServerConfig(**defaults)
