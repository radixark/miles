from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import msgspec
import pytest
from tests.fast.backends.sglang_utils.conftest import tiny_model_path
from tests.fast.fixtures.sglang_config_fixtures import with_parser_defaults_and_sglang_config

from miles.backends.sglang_utils import sglang_engine
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_engine import _compute_server_args


def make_args(**overrides: object) -> SimpleNamespace:
    defaults = dict(
        hf_checkpoint="/fake/model",
        seed=0,
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=1,
        offload_rollout=False,
        sglang_dp_size=1,
        sglang_attn_dp_size=1,
        sglang_pp_size=1,
        sglang_ep_size=1,
        sglang_mem_fraction_static=0.7,
        use_rollout_routing_replay=False,
        use_rollout_routing_replay_forcing=False,
        use_rollout_indexer_replay=False,
        fp16=False,
        lora_adapter_path=None,
        debug_rollout_only=False,
        debug_skip_weight_update=False,
        multi_lora=False,
        multi_lora_n_adapters=1,
        lora_adapter_targets=[f"model.layers.*.self_attn.{projection}_proj" for projection in ("q", "k", "v")],
        use_output_store=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**with_parser_defaults_and_sglang_config(defaults))


def compute(args: SimpleNamespace, **overrides: object) -> dict:
    kwargs = dict(
        node_rank=0,
        dist_init_addr="127.0.0.1:1234",
        nccl_port=5000,
        host="127.0.0.1",
        reachable_host="127.0.0.1",
        port=30000,
        worker_type=WorkerType.REGULAR,
        disaggregation_bootstrap_port=None,
        base_gpu_id=0,
        engine_info_bootstrap_port=None,
        sglang_overrides=None,
        num_gpus_per_engine=None,
        tp_size=1,
        pp_size=1,
        gated_launch_port=30001,
        random_seed=0,
    )
    kwargs.update(overrides)
    return _compute_server_args(args, **kwargs)


@pytest.mark.parametrize(
    "record_factory", [dataclasses.make_dataclass, msgspec.defstruct], ids=["dataclass", "msgspec"]
)
def test_server_args_representation_preserves_launch_values(monkeypatch, record_factory):
    """Both record shapes must yield the same launch values, plus the device this renderer always pins."""
    server_args_type = record_factory(
        "ServerArgs",
        [("gated_launch_port", int), ("mem_fraction_static", float), ("random_seed", int)],
    )
    monkeypatch.setattr(sglang_engine, "ServerArgs", server_args_type)

    result = compute(make_args(), random_seed=7, sglang_overrides={"random_seed": 99, "unknown_field": True})

    assert result == {"gated_launch_port": 30001, "mem_fraction_static": 0.7, "random_seed": 99, "device": "cuda"}


class TestRandomSeed:
    def test_the_caller_chosen_seed_reaches_the_engine(self):
        """A seed sglang picks for itself makes a restarted engine replay a different RNG stream."""
        server_args = compute(make_args(seed=1234), random_seed=7)

        assert server_args["random_seed"] == 7

    def test_a_group_override_still_wins_over_the_seed_the_caller_computed(self):
        """A group pinning random_seed in its sglang_overrides must keep beating the derived number."""
        server_args = compute(make_args(seed=1234), random_seed=7, sglang_overrides={"random_seed": 99})

        assert server_args["random_seed"] == 99


class TestBaseGpuId:
    def test_the_given_base_gpu_id_is_used_verbatim_under_a_visibility_mask(self, monkeypatch):
        """The id already names the engine's own device space, so remapping it here moves the engine."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")

        server_args = compute(make_args(), base_gpu_id=6)

        assert server_args["base_gpu_id"] == 6

    def test_a_base_gpu_id_outside_this_processs_visibility_mask_is_not_rejected(self, monkeypatch):
        """The engine's mask differs from this process's, so judging the id here fails a valid launch."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

        server_args = compute(make_args(), base_gpu_id=7)

        assert server_args["base_gpu_id"] == 7


class TestDeviceResolution:
    def test_generic_device_arg_takes_precedence_over_the_cuda_default(self):
        """An explicit generic device remains authoritative over the controller-safe default."""
        server_args = compute(make_args(sglang_device="cpu"))

        assert server_args["device"] == "cpu"

    def test_group_device_override_takes_precedence_over_the_cuda_default(self):
        """A per-group device override remains authoritative over the controller-safe default."""
        server_args = compute(make_args(), sglang_overrides={"device": "xpu"})

        assert server_args["device"] == "xpu"


class TestSglangOverridePrecedence:
    """An override must win over every args-derived default, including the conditional ones."""

    def test_override_wins_over_conditional_args_defaults(self):
        args = make_args(fp16=True, use_rollout_routing_replay=True, use_rollout_indexer_replay=True)

        server_args = compute(args, sglang_overrides={"dtype": "bfloat16"})

        assert server_args["dtype"] == "bfloat16"

    def test_override_wins_over_lora_defaults(self):
        args = make_args(lora_rank=8)

        server_args = compute(args, sglang_overrides={"enable_lora": False})

        assert server_args["enable_lora"] is False

    @pytest.mark.parametrize("value", [0.5, 0.95])
    def test_override_wins_over_base_sglang_args(self, value):
        args = make_args(sglang_mem_fraction_static=0.7)

        server_args = compute(args, sglang_overrides={"mem_fraction_static": value})

        assert server_args["mem_fraction_static"] == value

    def test_no_overrides_keeps_args_derived_values(self):
        args = make_args(fp16=True, lora_rank=8)

        server_args = compute(args)

        assert server_args["dtype"] == "float16"
        assert server_args["enable_lora"] is True
        assert server_args["mem_fraction_static"] == 0.7


class TestDecoderSwaBoundedReplay:
    """SGLang resolves an unset value to on for DeepSeek-V4.1, which breaks rollout/trainer logprob parity."""

    def test_an_unset_value_keeps_full_prefill(self):
        args = make_args()
        args.sglang.base_args["enable_decoder_swa_bounded_replay"] = None

        assert compute(args)["enable_decoder_swa_bounded_replay"] is False

    def test_an_explicit_user_choice_is_kept(self):
        args = make_args()
        args.sglang.base_args["enable_decoder_swa_bounded_replay"] = True

        assert compute(args)["enable_decoder_swa_bounded_replay"] is True

    def test_a_group_override_still_wins(self):
        args = make_args()
        args.sglang.base_args["enable_decoder_swa_bounded_replay"] = None

        server_args = compute(args, sglang_overrides={"enable_decoder_swa_bounded_replay": True})

        assert server_args["enable_decoder_swa_bounded_replay"] is True


class TestOutputStore:
    def test_every_engine_names_the_store_the_address_its_peers_reach_not_the_one_it_binds(self, monkeypatch):
        """A Kubernetes engine binds a wildcard, and a store peer given 0.0.0.0 would connect to itself."""
        hosts = []

        def server_args(args, *, local_hostname):
            hosts.append(local_hostname)
            return {"output_store_backend": "mooncake"}

        monkeypatch.setattr(sglang_engine, "sglang_output_store_server_args", server_args)
        monkeypatch.setattr(sglang_engine, "_record_field_names", lambda record: ("output_store_backend", "host"))

        kwargs = compute(make_args(use_output_store=True), host="0.0.0.0", reachable_host="10.0.0.7")

        assert hosts == ["10.0.0.7"]
        assert kwargs["host"] == "0.0.0.0"
        assert kwargs["output_store_backend"] == "mooncake"

    def test_without_the_switch_no_store_is_set(self):
        assert "output_store_backend" not in compute(make_args())


def test_routing_replay_forcing_turns_forcing_on_in_the_engine(monkeypatch):
    fields = [("gated_launch_port", int), ("enable_routed_experts_forcing", bool)]
    monkeypatch.setattr(sglang_engine, "ServerArgs", dataclasses.make_dataclass("ServerArgs", fields))

    assert compute(make_args(use_rollout_routing_replay_forcing=True))["enable_routed_experts_forcing"] is True


class TestAdapterOwnership:
    def test_a_trainer_run_leaves_the_adapter_to_the_first_weight_sync(self):
        """An engine that also loaded the adapter from disk would serve stale weights if the sync were skipped."""
        server_args = compute(make_args(lora_rank=8, lora_adapter_path="/fake/adapter"))

        assert server_args["enable_lora"] is True
        assert not server_args.get("lora_paths")

    @pytest.mark.parametrize(
        "flag", ["debug_rollout_only", "debug_skip_weight_update"], ids=["rollout-only", "skip-sync"]
    )
    def test_without_a_trainer_push_the_engine_loads_the_adapter_itself(self, flag):
        server_args = compute(make_args(lora_rank=8, lora_adapter_path="/fake/adapter", **{flag: True}))

        assert server_args["lora_paths"] == ["miles_lora=/fake/adapter"]


_ATTENTION_DP_SPELLINGS = [
    pytest.param(dict(sglang_attn_dp_size=8), True, id="attn-dp-size"),
    pytest.param({}, False, id="no-attention-dp"),
]


class TestAttentionDpLoRA:
    @pytest.mark.parametrize(("parallel", "attention_dp"), _ATTENTION_DP_SPELLINGS)
    def test_attention_dp_pins_the_adapter_beside_a_base_model_slot(self, parallel, attention_dp):
        """SGLang's attention-DP LoRA admits only pinned adapters, and never pins the slot it keeps for the base model."""
        args = make_args(lora_rank=8, lora_adapter_path="/fake/adapter", debug_rollout_only=True, **parallel)
        for name in ("sglang_attn_dp_size", "sglang_dp_size"):
            delattr(args, name)
        server_args = compute(args)

        pinned = {"lora_name": "miles_lora", "lora_path": "/fake/adapter", "pinned": True}
        assert server_args["lora_paths"] == [pinned if attention_dp else "miles_lora=/fake/adapter"]
        assert server_args["max_loras_per_batch"] == (2 if attention_dp else 1)


class TestPipelinedEngine:
    def test_an_engine_spread_over_pipeline_stages_gets_its_per_stage_tp_size(self):
        """SGLang sizes an engine as tp_size * pp_size, so 64 GPUs in 8 stages are TP 8 per stage."""
        args = make_args(rollout_num_gpus=64, rollout_num_gpus_per_engine=64, sglang_pp_size=8)

        (group,) = args.sglang.models[0].server_groups

        assert (group.tp_size, group.pp_size) == (8, 8)

    def test_a_group_pp_override_sizes_that_groups_tp(self):
        """An eval group that drops pipeline parallelism uses all of its own GPUs for TP."""
        args = make_args(
            rollout_num_gpus=64,
            rollout_num_gpus_per_engine=64,
            sglang_pp_size=8,
            eval_num_gpus=8,
            eval_num_gpus_per_engine=8,
        )

        (group,) = args.sglang.models[1].server_groups

        assert (group.tp_size, group.pp_size) == (8, 1)

    def test_the_launched_engine_gets_the_sizes_it_is_given(self):
        server_args = compute(make_args(), num_gpus_per_engine=64, tp_size=8, pp_size=8)

        assert (server_args["tp_size"], server_args["pp_size"]) == (8, 8)

    def test_an_engine_whose_gpus_do_not_split_evenly_into_stages_is_refused(self):
        """A remainder would leave SGLang an engine whose world size differs from its GPU count."""
        with pytest.raises(AssertionError, match="12 GPUs per engine.*pp_size 8"):
            make_args(rollout_num_gpus=12, rollout_num_gpus_per_engine=12, sglang_pp_size=8)


class TestPipelineLayerPartition:
    """SGLang hands one partition to every pipelined engine and checks it only when loading the model."""

    @staticmethod
    def _make_args(partition: str, *, pp_size: int) -> SimpleNamespace:
        return make_args(
            rollout_num_gpus=16,
            rollout_num_gpus_per_engine=16,
            sglang_pp_size=pp_size,
            sglang_pp_layer_partition=partition,
            hf_checkpoint=str(tiny_model_path()),  # 2 layers
        )

    def test_a_partition_with_a_stage_per_entry_covering_every_layer_is_accepted(self):
        assert self._make_args("1,1", pp_size=2).sglang_pp_layer_partition == "1,1"

    @pytest.mark.parametrize("partition, pp_size", [("1,1", 4), ("2,1", 2), ("0,2", 2), ("1,,1", 2), ("1,1,", 2)])
    def test_a_partition_that_does_not_fit_the_engine_is_refused(self, partition, pp_size):
        with pytest.raises(ValueError, match="--sglang-pp-layer-partition .* must give each of the"):
            self._make_args(partition, pp_size=pp_size)

    def test_a_partition_no_engine_would_read_is_refused(self):
        with pytest.raises(ValueError, match="no server group"):
            self._make_args("1,1", pp_size=1)

    def test_a_run_that_launches_no_engine_accepts_the_partition(self):
        args = make_args(sglang_pp_size=2, sglang_pp_layer_partition="1,1", rollout_num_gpus=0)

        assert args.sglang.models == []


def test_heterogeneous_pd_lora_reserves_pinned_slot_on_decode_when_prefill_uses_attention_dp():
    """When any actor group enables attention DP, WeightUpdater registers pinned=True across all
    engines, so every launched actor LoRA engine must reserve max_loras_per_batch=2."""
    from miles.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig

    args = make_args(lora_rank=8, target_modules=["linear_qkv"], sglang_attn_dp_size=1)
    args.sglang = SglangConfig(
        models=[
            ModelConfig(
                name="default",
                model_path="/fake/model",
                server_groups=[
                    ServerGroupConfig(
                        worker_type=WorkerType.PREFILL,
                        num_gpus_per_engine=8,
                        pp_size=1,
                        needs_offload=False,
                        overrides={"model_path": "/fake/model", "attn_dp_size": 8},
                    ),
                    ServerGroupConfig(
                        worker_type=WorkerType.DECODE,
                        num_gpus_per_engine=8,
                        pp_size=1,
                        needs_offload=False,
                        overrides={"model_path": "/fake/model", "attn_dp_size": 1},
                    ),
                ],
                update_weights=True,
            )
        ],
        base_args=args.sglang.base_args,
    )

    decode_server_args = compute(args, worker_type=WorkerType.DECODE, sglang_overrides={"attn_dp_size": 1})

    assert decode_server_args["max_loras_per_batch"] == 2
    assert args.sglang.actor_has_attention_dp() is True

    with pytest.raises(ValueError, match="max_loras_per_batch") as exc_info:
        compute(
            args,
            worker_type=WorkerType.DECODE,
            sglang_overrides={"attn_dp_size": 1, "max_loras_per_batch": 1, "api_key": "super-secret-token"},
        )
    assert "super-secret-token" not in str(exc_info.value)

    # SGLang auto-enables LoRA when enable_lora=None with non-empty lora_paths, so max_loras_per_batch=1 still fails.
    with pytest.raises(ValueError, match="max_loras_per_batch"):
        compute(
            args,
            worker_type=WorkerType.DECODE,
            sglang_overrides={
                "attn_dp_size": 1,
                "enable_lora": None,
                "lora_paths": ["/fake/adapter"],
                "max_loras_per_batch": 1,
            },
        )

    # Frozen non-actor models (update_weights=False) with LoRA enabled are not forced into actor attention DP.
    frozen_lora_args = compute(
        args,
        worker_type=WorkerType.REGULAR,
        sglang_overrides={"enable_lora": True, "max_loras_per_batch": 1},
        update_weights=False,
    )
    assert frozen_lora_args["enable_lora"] is True
    assert frozen_lora_args["max_loras_per_batch"] == 1

    # Updatable groups that explicitly disable LoRA are allowed to keep max_loras_per_batch=1.
    disabled_lora_args = compute(
        args,
        worker_type=WorkerType.DECODE,
        sglang_overrides={"attn_dp_size": 1, "enable_lora": False, "max_loras_per_batch": 1},
        update_weights=True,
    )
    assert disabled_lora_args["enable_lora"] is False
    assert disabled_lora_args["max_loras_per_batch"] == 1


class TestDecodeHiCacheForwarding:
    """Decode workers forward HiCache when decode radix cache or an explicit override enables it."""

    def test_cli_hicache_is_suppressed_on_decode_without_decode_radix_cache(self):
        args = make_args(sglang_enable_hierarchical_cache=True)

        prefill_args = compute(args, worker_type=WorkerType.PREFILL, disaggregation_bootstrap_port=30010)
        decode_args = compute(args, worker_type=WorkerType.DECODE)

        assert prefill_args["enable_hierarchical_cache"] is True
        assert "enable_hierarchical_cache" not in decode_args

    def test_cli_hicache_forwards_to_decode_when_decode_radix_cache_is_enabled(self):
        args = make_args(sglang_enable_hierarchical_cache=True)

        decode_args = compute(
            args,
            worker_type=WorkerType.DECODE,
            sglang_overrides={"disaggregation_decode_enable_radix_cache": True},
        )

        assert decode_args["disaggregation_decode_enable_radix_cache"] is True
        assert decode_args["enable_hierarchical_cache"] is True

    def test_explicit_decode_override_for_hicache_is_preserved_not_stripped(self):
        args = make_args(sglang_enable_hierarchical_cache=False)

        decode_args = compute(
            args,
            worker_type=WorkerType.DECODE,
            sglang_overrides={
                "disaggregation_decode_enable_radix_cache": True,
                "enable_hierarchical_cache": True,
            },
        )

        assert decode_args["enable_hierarchical_cache"] is True

    def test_explicit_decode_false_override_beats_cli_hicache(self):
        args = make_args(sglang_enable_hierarchical_cache=True)

        decode_args = compute(
            args,
            worker_type=WorkerType.DECODE,
            sglang_overrides={
                "disaggregation_decode_enable_radix_cache": True,
                "enable_hierarchical_cache": False,
            },
        )

        assert decode_args["enable_hierarchical_cache"] is False
