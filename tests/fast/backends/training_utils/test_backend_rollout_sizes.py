from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.backends.training_utils.backend_owner_fixtures import cpu_rollout_store, native_backend_owner_state

from miles.backends.training_utils.data import rollout as rollout_module
from miles.backends.training_utils.data.rollout import get_data_iterator, get_num_rollouts, get_rollout_data
from miles.backends.training_utils.parallel import GroupInfo, get_parallel_state

__all__ = ["cpu_rollout_store", "native_backend_owner_state"]


class TestBackendRolloutSizes:
    @pytest.mark.parametrize("cp_size,ratios,expected", [(1, [4], 12), (2, [4], 16), (2, [], 11)])
    def test_rollout_padding_uses_backend_compression_ratios_and_context_topology(
        self,
        native_backend_owner_state: None,
        cpu_rollout_store: None,
        cp_size: int,
        ratios: list[int],
        expected: int,
    ) -> None:
        """Compression-aware padding grows for context-parallel mirrored regions without flat backend fields."""
        state = get_parallel_state()
        state.cp = GroupInfo(rank=0, size=cp_size, group=None)
        state.intra_dp_cp = GroupInfo(rank=0, size=cp_size, group=None)
        args = Namespace(
            backend=Namespace(compress_ratios=ratios),
            qkv_format="bshd",
            data_pad_size_multiplier=1,
            delay_split_train_data_by_dp=False,
            enable_witness=False,
            multimodal_token_space_processing=False,
        )

        batch, _ = get_rollout_data(
            args=args,
            rollout_data_ref=[object()],
            train_parallel_config=state.train_parallel_config(supports_precomputed_schedule=True),
        )

        assert batch["max_seq_lens"] == [expected]
        assert batch["total_lengths"] == [11]
        assert batch["tokens"][0].tolist() == list(range(11))

    @pytest.mark.parametrize("dynamic,steps,rollouts", [(None, [2, 2], [4, 4]), (8, [4], [8])])
    def test_iterator_and_rollout_counts_share_backend_static_and_dynamic_batch_sizes(
        self, native_backend_owner_state: None, dynamic: int | None, steps: list[int], rollouts: list[int]
    ) -> None:
        """The iterator schedule and rollout normalization agree on backend and dynamic batch sizes."""
        args = Namespace(
            backend=Namespace(global_batch_size=4, micro_batch_size=2),
            qkv_format="thd",
            use_dynamic_global_batch_size=dynamic is not None,
            use_dynamic_batch_size=False,
            trie_packing=False,
            multimodal_token_space_processing=False,
        )
        data = {"total_lengths": list(range(8))}
        if dynamic is not None:
            data["dynamic_global_batch_size"] = dynamic

        [iterator], counts = get_data_iterator(args=args, model=None, rollout_data=data)

        assert counts == steps
        assert get_num_rollouts(args=args, rollout_data=data, num_steps=len(counts)) == rollouts
        assert [iterator.get_next(["total_lengths"])["total_lengths"] for _ in range(sum(counts))] == [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
        ]

    def test_multi_lora_rejects_backend_micro_batches_that_cannot_partition_the_local_batch(
        self, native_backend_owner_state: None
    ) -> None:
        """Multi-LoRA cannot silently drop rows from an indivisible fixed micro-batch schedule."""
        args = Namespace(
            backend=Namespace(global_batch_size=4, micro_batch_size=3),
            qkv_format="thd",
            multimodal_token_space_processing=False,
            use_dynamic_global_batch_size=False,
            use_dynamic_batch_size=False,
            trie_packing=False,
        )

        with pytest.raises(ValueError, match="local_batch_size=4, micro_batch_size=3"):
            get_data_iterator(args=args, model=None, rollout_data={"total_lengths": [4] * 4, "adapter_slots": [0] * 4})

    def test_a_shard_with_rows_left_out_is_one_step_of_the_rows_it_holds(
        self, native_backend_owner_state: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rollout side left out the rows that cannot change the gradient, so the shard holds fewer rows than
        the global batch size gives a rank; they are still one optimizer step, normalized by the full count."""
        args = Namespace(
            backend=Namespace(global_batch_size=8, micro_batch_size=1),
            qkv_format="thd",
            use_dynamic_global_batch_size=False,
            use_dynamic_batch_size=True,
            trie_packing=False,
            max_tokens_per_gpu=10,
            multimodal_token_space_processing=False,
        )
        data = {"total_lengths": [6, 6, 4], "num_local_rows_per_step": 3}
        monkeypatch.setattr(type(rollout_module.current_platform), "current_device", lambda self: torch.device("cpu"))
        monkeypatch.setattr(
            rollout_module.GeneralPGUtil,
            "create",
            staticmethod(lambda group: SimpleNamespace(all_reduce=lambda *args, **kwargs: None)),
        )

        [iterator], counts = get_data_iterator(args=args, model=None, rollout_data=data)

        assert counts == [2]
        assert get_num_rollouts(args=args, rollout_data=data, num_steps=1) == [8]
        rows = [iterator.get_next(["total_lengths"])["total_lengths"] for _ in range(2)]
        assert sorted(length for row in rows for length in row) == [4, 6, 6]

    @pytest.mark.parametrize("lengths", [[4], [6, 6, 4]], ids=["single_row", "multi_row"])
    def test_fixed_shape_shard_with_rows_left_out_packs_within_caps(
        self, native_backend_owner_state: None, monkeypatch: pytest.MonkeyPatch, lengths: list[int]
    ) -> None:
        """On dynamic_shapes=False, a reduced single-step shard (down to 1 row) still packs into valid micro-batches."""
        args = Namespace(
            backend=Namespace(global_batch_size=8, micro_batch_size=1),
            qkv_format="thd",
            use_dynamic_global_batch_size=False,
            use_dynamic_batch_size=True,
            trie_packing=False,
            max_tokens_per_gpu=10,
            multimodal_token_space_processing=False,
        )
        data = {"total_lengths": lengths, "num_local_rows_per_step": len(lengths)}
        monkeypatch.setattr(rollout_module.current_platform, "dynamic_shapes", False)
        monkeypatch.setattr(type(rollout_module.current_platform), "current_device", lambda self: torch.device("cpu"))
        monkeypatch.setattr(
            rollout_module.GeneralPGUtil,
            "create",
            staticmethod(lambda group: SimpleNamespace(all_reduce=lambda *args, **kwargs: None)),
        )

        [iterator], counts = get_data_iterator(args=args, model=None, rollout_data=data, max_samples_per_microbatch=2)

        assert counts == [1 if len(lengths) == 1 else 2]
        assert get_num_rollouts(args=args, rollout_data=data, num_steps=1) == [8]
        rows = [iterator.get_next(["total_lengths"])["total_lengths"] for _ in range(counts[0])]
        assert all(sum(row) <= 10 and len(row) <= 2 for row in rows)
        assert sorted(length for row in rows for length in row) == sorted(lengths)

    def test_vpp_rounds_the_micro_batch_count_up_to_a_full_group(
        self, native_backend_owner_state: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Megatron's interleaved schedule rejects fewer micro-batches than microbatch_group_size_per_vp_stage, so
        4 short rows that fit one micro-batch still give a group of 4."""
        state = get_parallel_state()
        state.vpp_size = 2
        state.microbatch_group_size_per_vp_stage = 4
        args = Namespace(
            backend=Namespace(global_batch_size=4, micro_batch_size=1),
            qkv_format="thd",
            use_dynamic_global_batch_size=False,
            use_dynamic_batch_size=True,
            trie_packing=False,
            max_tokens_per_gpu=100,
            multimodal_token_space_processing=False,
        )
        monkeypatch.setattr(type(rollout_module.current_platform), "current_device", lambda self: torch.device("cpu"))
        monkeypatch.setattr(
            rollout_module.GeneralPGUtil,
            "create",
            staticmethod(lambda group: SimpleNamespace(all_reduce=lambda *args, **kwargs: None)),
        )

        _, counts = get_data_iterator(args=args, model=None, rollout_data={"total_lengths": [3, 3, 3, 3]})

        assert counts == [4]
