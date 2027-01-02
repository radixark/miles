import sys
from argparse import Namespace
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch
from tests.fast.fixtures.args_fixtures import make_trainer_args

from miles.backends.fsdp_utils import actor as actor_module
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.torch_native import actor as base_module
from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.utils import distributed_utils
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.ft_utils.heartbeat_utils import SimpleHeartbeat
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.init_once import InitOnce


class TestFSDPInit:
    def test_fsdp_init_rejects_an_independent_dp_quorum_store(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """FSDP initialization rejects a non-null independent-DP quorum store address."""

        def fail_if_initialization_continues() -> None:
            raise RuntimeError("FSDP initialization continued past quorum validation")

        def ignore_device(_device: object) -> None:
            return None

        def ignore_process_group(**_kwargs: object) -> None:
            return None

        def zero() -> int:
            return 0

        def one() -> int:
            return 1

        def false() -> bool:
            return False

        class FakeDumper:
            apply_source_patches = staticmethod(fail_if_initialization_continues)

        dumper_module = ModuleType("sglang.srt.debug_utils.dumper")
        dumper_module.dumper = FakeDumper()
        monkeypatch.setitem(sys.modules, "sglang.srt.debug_utils.dumper", dumper_module)
        monkeypatch.setattr(actor_module.torch.cuda, "set_device", ignore_device)
        monkeypatch.setattr(actor_module.dist, "init_process_group", ignore_process_group)
        monkeypatch.setattr(actor_module.dist, "get_rank", zero)
        monkeypatch.setattr(actor_module.dist, "get_world_size", one)
        monkeypatch.setattr(actor_module.dist, "is_initialized", false)
        monkeypatch.setattr(actor_module.dist, "new_group", lambda **_kwargs: object())
        monkeypatch.setattr(distributed_utils, "GLOO_GROUP", None)

        actor = object.__new__(actor_module.FSDPTrainRayActor)
        actor._rank = 0
        actor._heartbeat = SimpleHeartbeat()
        actor._init_once = InitOnce(type(actor).__name__)
        args = make_trainer_args(
            train_backend="fsdp",
            debug_deterministic_collective=False,
            distributed_backend="nccl",
            distributed_timeout_minutes=1,
            dumper_enable=True,
            env_report=None,
            num_gpus_per_node=1,
        )

        with pytest.raises(AssertionError):
            actor.init(
                args,
                "actor",
                indep_dp_info=IndepDPInfo.create_trivial(),
                indep_dp_store_addr="10.0.0.9:1234",
            )


class TestFSDPTrainExternalData:
    def test_fsdp_train_rejects_external_critic_data_before_starting_work(self) -> None:
        """FSDP rejects critic output before accessing state needed for training work."""
        actor = object.__new__(actor_module.FSDPTrainRayActor)
        external_data = TrainStepOutput(outcome=TrainStepOutcome.NORMAL)

        with pytest.raises(AssertionError, match="fsdp backend trains no critic"):
            actor.train(rollout_id=1, rollout_data_ref=object(), external_data=external_data)


class TestFSDPModelInputs:
    def test_packing_kwargs_follow_the_batch_boundaries_so_padding_stays_one_segment(self) -> None:
        """Pad tokens carry position 0; boundaries derived from `position_ids` would make each one a document."""
        actor = object.__new__(actor_module.FSDPTrainRayActor)
        actor.args = SimpleNamespace(trie_packing=False)
        actor.arch_adapter = resolve_arch_adapter(SimpleNamespace(model_type="qwen3_5_text"))
        cu_seqlens_host = (0, 3, 5, 8)  # two documents, then the 3-token pad segment get_batch appends
        batch = {
            "tokens": torch.zeros(1, 8, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 2, 0, 1, 0, 0, 0]]),
            "cu_seqlens": torch.tensor(cu_seqlens_host, dtype=torch.int32),
            "cu_seqlens_host": cu_seqlens_host,
            "max_seqlen": 3,
            "unconcat_tokens": [torch.zeros(3, dtype=torch.long), torch.zeros(2, dtype=torch.long)],
        }

        model_args = actor._get_model_inputs_args(batch)

        assert model_args["cu_seq_lens_q"] is batch["cu_seqlens"]
        assert model_args["max_length_q"] == 3
        assert model_args["seq_idx"].tolist() == [[0, 0, 0, 1, 1, 2, 2, 2]]

    def test_stock_hf_attention_gets_every_pad_token_as_its_own_segment(self) -> None:
        """A 4-token pad tail kept as one segment would exceed max_length 3, leaving its rows unwritten."""
        actor = object.__new__(actor_module.FSDPTrainRayActor)
        actor.args = SimpleNamespace(trie_packing=False)
        actor.arch_adapter = resolve_arch_adapter(SimpleNamespace(model_type="qwen3"))
        cu_seqlens_host = (0, 3, 5, 9)
        batch = {
            "tokens": torch.zeros(1, 9, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 2, 0, 1, 0, 0, 0, 0]]),
            "cu_seqlens": torch.tensor(cu_seqlens_host, dtype=torch.int32),
            "cu_seqlens_host": cu_seqlens_host,
            "max_seqlen": 4,
            "unconcat_tokens": [torch.zeros(3, dtype=torch.long), torch.zeros(2, dtype=torch.long)],
        }

        model_args = actor._get_model_inputs_args(batch)

        assert model_args["cu_seq_lens_q"].tolist() == [0, 3, 5, 6, 7, 8, 9]
        assert model_args["max_length_q"] == 3


class TestFSDPTrainParallelConfigWiring:
    def test_train_forwards_the_live_dp_layout_and_schedule_support(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fsdp_three_rank_state: ParallelState,
        fsdp_debug_actor: actor_module.FSDPTrainRayActor,
    ) -> None:
        args = make_trainer_args(
            train_backend="fsdp", dumper_enable=False, seed=0, offload_train=False, debug_rollout_only=True
        )
        received: list[TrainParallelConfig] = []

        def load_rollout_data(
            *,
            args: Namespace,
            rollout_data_ref: object,
            witness_info: object,
            train_parallel_config: TrainParallelConfig,
            output_store: object,
            sample_device: torch.device | None,
            token_space_processor: object,
        ) -> tuple[dict[str, list], object]:
            received.append(train_parallel_config)
            return {"tokens": []}, nullcontext()

        monkeypatch.setattr(base_module, "get_rollout_data", load_rollout_data)

        fsdp_debug_actor.init(args, "actor", indep_dp_info=IndepDPInfo.create_trivial(), indep_dp_store_addr=None)
        fsdp_debug_actor.train(rollout_id=3, rollout_data_ref=object())

        assert received == [fsdp_debug_actor.train_parallel_config]
        assert received[0].dp_size == fsdp_three_rank_state.effective_dp.size == 3
        assert received[0].cp_size == 1
        assert not received[0].independent_dp
        assert received[0].supports_precomputed_schedule

    def test_pipeline_stages_keep_their_fixed_microbatch_count(
        self, fsdp_three_rank_state, fsdp_debug_actor, monkeypatch
    ):
        fsdp_three_rank_state.pp = fsdp_three_rank_state.intra_dp
        monkeypatch.setattr(base_module, "get_parallel_state", lambda: fsdp_three_rank_state)
        assert not fsdp_debug_actor.train_parallel_config.supports_precomputed_schedule

    @pytest.mark.parametrize("dynamic_shapes, sequence_cap", [(False, None), (True, 8)])
    def test_fixed_shapes_or_a_sequence_cap_keep_training_side_packing(
        self, fsdp_three_rank_state, fsdp_debug_actor, monkeypatch, dynamic_shapes, sequence_cap
    ):
        monkeypatch.setattr(base_module, "get_parallel_state", lambda: fsdp_three_rank_state)
        monkeypatch.setattr(base_module.platforms.current_platform, "dynamic_shapes", dynamic_shapes)
        fsdp_debug_actor.max_samples_per_microbatch = sequence_cap
        assert not fsdp_debug_actor.train_parallel_config.supports_precomputed_schedule

    @pytest.mark.parametrize(
        ("use_dynamic", "balance_by_flops", "trie_packing", "log_correct", "sequence_cap", "pp_size", "expected"),
        [
            (True, False, False, False, None, 1, True),
            (False, False, False, False, None, 1, False),
            (True, True, False, False, None, 1, False),
            (True, False, True, False, None, 1, False),
            (True, False, False, True, None, 1, False),
            (True, False, False, False, 8, 1, False),
            (True, False, False, False, None, 2, False),
        ],
    )
    def test_fixed_shape_precomputed_schedule_gating(
        self,
        fsdp_three_rank_state,
        fsdp_debug_actor,
        monkeypatch,
        use_dynamic,
        balance_by_flops,
        trie_packing,
        log_correct,
        sequence_cap,
        pp_size,
        expected,
    ):
        if pp_size > 1:
            fsdp_three_rank_state.pp = fsdp_three_rank_state.intra_dp
        monkeypatch.setattr(base_module, "get_parallel_state", lambda: fsdp_three_rank_state)
        monkeypatch.setattr(base_module.platforms.current_platform, "dynamic_shapes", False)
        fsdp_debug_actor.args = SimpleNamespace(
            use_dynamic_batch_size=use_dynamic,
            balance_by_flops=balance_by_flops,
            trie_packing=trie_packing,
            log_correct_samples=log_correct,
        )
        fsdp_debug_actor.max_samples_per_microbatch = sequence_cap
        assert fsdp_debug_actor.train_parallel_config.supports_precomputed_schedule is expected
