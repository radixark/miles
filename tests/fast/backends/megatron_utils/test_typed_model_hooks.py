from __future__ import annotations

import inspect
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
import torch
from tests.fast.backends.megatron_utils.test_model import train_one_step_env
from tests.fast.backends.megatron_utils.test_shared_ppo_lifecycle import (
    _actor_reuse_worker,
    _patch_actor_reuse_dependencies,
    actor_module,
)
from tests.fast.fixtures.args_fixtures import make_trainer_config
from tests.fast.fixtures.hook_consumer_fixtures import _hook

from miles.backends.megatron_utils import initialize
from miles.backends.megatron_utils import model as model_module
from miles.backends.training_utils.data.rollout import get_data_iterator
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.args.runtime import TrainerConfig
from miles.utils.function_registry import function_registry

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.fast.backends.megatron_utils.test_model import TrainOneStepEnv

__all__ = ["actor_module", "train_one_step_env"]


class _HookReached(Exception):
    pass


def _train_with_postprocess_hook(
    actor_module: ModuleType, monkeypatch: pytest.MonkeyPatch, hook: Callable[..., None]
) -> list[list[int]]:
    """Run the real `_train_actor` and data iterator; return the loss masks the training step reads."""
    from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state

    make_parallel_state()
    worker = _actor_reuse_worker(actor_module, rollout_data_postprocess_path=_hook())
    worker._compute_log_prob.return_value = {
        "log_probs": [torch.tensor([-0.1, -5.0]), torch.tensor([-6.0, -0.2, -0.3])]
    }
    worker.rollout_data_postprocess = hook
    _patch_actor_reuse_dependencies(actor_module, monkeypatch, num_microbatches=[1])
    monkeypatch.setattr(actor_module, "get_data_iterator", get_data_iterator)
    trained = []

    def train(*args: Any, **kwargs: Any) -> Any:
        trained.extend(mask.tolist() for mask in args[5][0].get_next(["loss_masks"])["loss_masks"])
        return actor_module.TrainStepOutcome.DISCARDED_SHOULD_RETRY

    monkeypatch.setattr(actor_module, "train", train)
    rollout_data = {
        "loss_masks": [torch.ones(2, dtype=torch.int), torch.ones(3, dtype=torch.int)],
        "micro_batch_indices": [[0, 1]],
        "num_microbatches": [1],
        "num_rollouts": [2],
    }
    worker._train_actor(7, rollout_data, witness_info=None, attempt=0)
    return trained


class TestTypedModelHooks:
    def test_before_train_step_hook_receives_backend_and_plugin_fields_at_the_real_callsite(
        self, train_one_step_env: TrainOneStepEnv
    ) -> None:
        """The train-step hook receives merged backend fields and original step operands before SDK execution."""
        env = train_one_step_env
        hook = _hook()
        args = TrainerConfig.model_construct(**vars(env.args)).model_copy(
            update={"custom_megatron_before_train_step_hook_path": hook}
        )

        def callback(
            view: ImmutableNamespace, rollout_id: int, step_id: int, models: Any, optimizer: Any, scheduler: Any
        ) -> None:
            assert view.hook_marker == 41
            assert view.micro_batch_size == args.backend.micro_batch_size
            assert (rollout_id, step_id) == (7, 3)
            assert models is env.model
            assert optimizer is scheduler is None
            raise _HookReached

        with function_registry.temporary(hook.path, callback), pytest.raises(_HookReached):
            model_module.train_one_step(
                args, 7, 3, env.data_iterator, env.model, None, None, 1, 1, witness_info=None, attempt=0
            )

    def test_before_log_prob_hook_receives_backend_fields_and_store_identity(self) -> None:
        """Log-prob hooks receive flattened trainer configuration and the selected score prefix."""
        hook = _hook()
        args = make_trainer_config(custom_megatron_before_log_prob_hook_path=hook, dumper_enable=False)
        chunk = torch.nn.Linear(1, 1)
        chunk.config = SimpleNamespace(hidden_dropout=0.1, attention_dropout=0.1)
        models = [chunk]

        def callback(view: ImmutableNamespace, received: list[torch.nn.Module], prefix: str) -> None:
            assert view.hook_marker == 41
            assert view.lr == args.backend.lr
            assert received is models
            assert not chunk.training
            assert prefix == "reference_"
            raise _HookReached

        with function_registry.temporary(hook.path, callback), pytest.raises(_HookReached):
            model_module.forward_only(
                lambda *args, **kwargs: {}, args, models, [], [], rollout_id=7, store_prefix="reference_"
            )

    @pytest.mark.parametrize(
        ("hidden_dropout", "attention_dropout", "lora_dropout", "training"),
        [(0.0, 0.0, 0.0, True), (0.1, 0.0, 0.0, False), (0.0, 0.1, 0.0, False), (0.0, 0.0, 0.1, False)],
    )
    def test_log_prob_forward_leaves_train_mode_only_for_dropout(
        self, hidden_dropout: float, attention_dropout: float, lora_dropout: float, training: bool
    ) -> None:
        """eval() also swaps kernels (TE attention), so the log-prob forward uses it only when the model has dropout."""
        hook = _hook()
        args = make_trainer_config(
            custom_megatron_before_log_prob_hook_path=hook, dumper_enable=False, lora_dropout=lora_dropout
        )
        chunk = torch.nn.Linear(1, 1)
        chunk.config = SimpleNamespace(hidden_dropout=hidden_dropout, attention_dropout=attention_dropout)

        def callback(view: ImmutableNamespace, received: list[torch.nn.Module], prefix: str) -> None:
            assert chunk.training is training
            raise _HookReached

        with function_registry.temporary(hook.path, callback), pytest.raises(_HookReached):
            model_module.forward_only(lambda *args, **kwargs: {}, args, [chunk], [], [], rollout_id=7)

    def test_initialization_hook_receives_flat_custom_fields_after_tokenizer_setup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The initialization hook merges plugin and backend fields after the SDK tokenizer mutation completes."""
        hook = _hook()
        args = make_trainer_config(
            custom_megatron_init_path=hook,
            enable_experimental=False,
            enable_msc=False,
            rank=0,
            rampup_batch_size=None,
            global_batch_size=1,
            micro_batch_size=1,
            data_parallel_size=1,
            decrease_batch_size_if_needed=False,
            deterministic_mode=False,
            tp_comm_overlap=False,
            indep_dp=False,
            debug_deterministic_collective=False,
        )
        for name in (
            "set_args",
            "_initialize_distributed",
            "create_indep_dp_group",
            "create_megatron_parallel_state",
            "set_parallel_state",
            "set_random_seed_from_args",
            "register_hf_config_aliases",
            "init_num_microbatches_calculator",
        ):
            monkeypatch.setattr(initialize, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(initialize, "_build_tokenizer", lambda backend: setattr(backend, "padded_vocab_size", 128))
        monkeypatch.setattr(initialize.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(initialize.dist, "get_world_size", lambda: 1)
        seen = []

        def callback(view: ImmutableNamespace) -> None:
            assert view.hook_marker == 41
            assert view.padded_vocab_size == 128
            assert view.lr == args.backend.lr
            seen.append(view)

        initialize_args = args
        with initialize_args.backend.mutable():
            initialize_args.backend.rank = 0
        with function_registry.temporary(hook.path, callback):
            initialize.init(initialize_args)
        assert len(seen) == 1
        assert "hook_marker" not in dict(args)

    @pytest.mark.parametrize("rank,expected_calls", [(0, 1), (1, 0)])
    def test_post_save_hook_is_main_rank_only_and_receives_actual_checkpoint_destination(
        self, actor_module: ModuleType, monkeypatch: pytest.MonkeyPatch, rank: int, expected_calls: int
    ) -> None:
        """The save callback retains plugin settings and checkpoint location while non-main ranks skip it."""
        hook = _hook()
        worker = object.__new__(actor_module.MegatronTrainRayActor)
        worker.args = make_trainer_config(
            custom_megatron_post_save_hook_path=hook,
            save="/checkpoints",
            async_save=False,
            save_hf=None,
            ci_test=False,
            use_distributed_optimizer=False,
        )
        worker.role = "actor"
        worker._heartbeat = SimpleNamespace(bump=lambda: None)
        worker.model = [torch.nn.Linear(1, 1)]
        worker.model[0].lora_attached = False
        worker.optimizer = worker.opt_param_scheduler = worker.snapshot_publisher = worker.adapter_slots = None
        worker._schedule_first_rollout = 0
        saved = []
        monkeypatch.setattr(model_module, "save_checkpoint", lambda *args, **kwargs: saved.append(args[0]))
        monkeypatch.setattr(actor_module.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(actor_module, "fsync_save_metadata", lambda root, rollout_id: None)
        seen = []

        def callback(
            view: ImmutableNamespace, rollout_id: int, checkpoint_dir: str, hf_checkpoint_dir: str | None
        ) -> None:
            assert view.hook_marker == 41
            assert view.save == "/checkpoints"
            assert rollout_id == 7
            assert checkpoint_dir == "/checkpoints/iter_0000007"
            assert hf_checkpoint_dir is None
            seen.append(view)

        with function_registry.temporary(hook.path, callback):
            worker.save_model(7)
        assert saved == [7]
        assert len(seen) == expected_calls

    def test_rollout_postprocess_receives_plugin_fields_before_the_training_step(
        self, actor_module: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The actor's rollout postprocessor gets custom values and the batch before training consumes it."""
        from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state

        make_parallel_state()
        hook = _hook()
        worker = object.__new__(actor_module.MegatronTrainRayActor)
        worker.args = make_trainer_config(
            rollout_data_postprocess_path=hook,
            compute_advantages_and_returns=False,
            skip_actor_forward_only=False,
            use_dynamic_global_batch_size=False,
        )
        worker.model = [torch.nn.Linear(1, 1)]
        worker.model[0].lora_attached = False
        rollout_data = {"micro_batch_indices": [[0]], "num_microbatches": [1]}

        def callback(view: ImmutableNamespace, rollout_id: int, received: dict[str, Any]) -> None:
            assert view.hook_marker == 41
            assert view.lr == worker.args.backend.lr
            assert "hook_marker" not in dict(worker.args)
            assert rollout_id == 7
            assert received is rollout_data
            raise _HookReached

        worker.rollout_data_postprocess = callback
        from miles.utils.timer import Timer

        clock = Timer()
        clock.start("train_wait")
        with pytest.raises(_HookReached):
            worker._train_actor(7, rollout_data, witness_info=None, attempt=0)
        clock.end("train_wait")

    @pytest.mark.parametrize("in_place", [True, False])
    def test_rollout_postprocess_mask_changes_reach_training(
        self, actor_module: ModuleType, monkeypatch: pytest.MonkeyPatch, in_place: bool
    ) -> None:
        """Training reads masks the hook derived from log-probs, whether it edits the tensors or replaces the list."""

        def hook(args: ImmutableNamespace, rollout_id: int, rollout_data: dict[str, Any]) -> None:
            kept = [(log_prob > -1).int() for log_prob in rollout_data["log_probs"]]
            if in_place:
                for mask, keep in zip(rollout_data["loss_masks"], kept, strict=True):
                    mask.mul_(keep)
            else:
                rollout_data["loss_masks"] = kept

        assert _train_with_postprocess_hook(actor_module, monkeypatch, hook) == [[1, 0], [0, 1, 1]]

    def test_rollout_postprocess_still_calls_a_hook_that_takes_only_args(
        self, actor_module: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hook with the former one-argument signature runs once and leaves the batch alone."""
        seen = []

        def hook(args: ImmutableNamespace) -> None:
            seen.append(args.hook_marker)

        assert _train_with_postprocess_hook(actor_module, monkeypatch, hook) == [[1, 1], [1, 1, 1]]
        assert seen == [41]

    def test_rollout_postprocess_type_error_propagates_without_a_second_call(
        self, actor_module: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A TypeError raised by the hook's own code is not mistaken for the one-argument signature."""
        hook = Mock(side_effect=TypeError("bad mask"))
        hook.__signature__ = inspect.signature(lambda args, rollout_id, rollout_data: None)

        with pytest.raises(TypeError, match="bad mask"):
            _train_with_postprocess_hook(actor_module, monkeypatch, hook)
        assert [len(call.args) for call in hook.call_args_list] == [3]
