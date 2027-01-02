"""Unit tests for Megatron chunked optimizer-state offload lifecycle wiring."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tests.fast.backends.megatron_utils.test_model import TrainOneStepEnv, train_one_step_env
from tests.fast.fixtures.args_fixtures import make_trainer_args, with_backend_values

from miles.backends.megatron_utils.optimizer_utils import is_chunked_optimizer_state_offload_enabled

__all__ = ["train_one_step_env"]


class _RecordingChunkedOptimizer:
    def __init__(
        self,
        *,
        pre_forward_param_sync: bool = False,
        events: list[str] | None = None,
    ) -> None:
        self._pre_forward_param_sync = pre_forward_param_sync
        self.events = events if events is not None else []
        self.param_groups: list[dict[str, Any]] = []
        self.is_stub_optimizer = False

    def optimizer_state_offload_requires_pre_forward_param_sync(self) -> bool:
        return self._pre_forward_param_sync

    def offload_optimizer_state_for_forward(self, offload_master: bool = True) -> None:
        self.events.append(f"offload_for_forward(offload_master={offload_master})")

    def ensure_master_weights_for_pre_forward_param_sync(self) -> None:
        self.events.append("ensure_master_for_pre_forward_param_sync")

    def start_param_sync_for_bucket_group_subset(self, force_sync: bool = False) -> None:
        self.events.append(f"start_param_sync(force_sync={force_sync})")

    def prefetch_optimizer_state_for_gradient_finalization(self) -> None:
        self.events.append("prefetch_for_gradient_finalization")

    def synchronize_optimizer_state_for_checkpoint(self) -> None:
        self.events.append("synchronize_for_checkpoint")

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def zero_grad(self) -> None:
        self.events.append("optimizer.zero_grad")

    def prepare_grads(self) -> bool:
        self.events.append("optimizer.prepare_grads")
        return False

    def get_grad_norm(self) -> float:
        return 1.0

    def step(self) -> tuple[bool, float, int]:
        self.events.append("optimizer.step")
        return True, 1.0, 0

    def _copy_main_params_to_model_params(self) -> None:
        self.events.append("copy_main_to_model_params")


class TestChunkedOffloadConfigDetection:
    @pytest.mark.parametrize(
        ("chunked", "legacy", "fraction", "expected"),
        [
            (False, False, 1.0, False),
            (True, False, 0.0, False),
            (False, True, 0.0, False),
            (True, False, 0.5, True),
            (True, False, 1.0, True),
            (False, True, 1.0, True),
        ],
    )
    def test_is_chunked_optimizer_state_offload_enabled(
        self, chunked: bool, legacy: bool, fraction: float, expected: bool
    ) -> None:
        args = with_backend_values(
            make_trainer_args(),
            chunked_optimizer_state_offload=chunked,
            offload_optimizer_states=legacy,
            optimizer_state_offload_fraction=fraction,
        )
        assert is_chunked_optimizer_state_offload_enabled(args) is expected


class TestTrainStepChunkedOffloadWiring:
    def test_train_one_step_offloads_before_zero_grads_and_forward_backward(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from miles.backends.megatron_utils import model as model_module

        events: list[str] = []
        optimizer = _RecordingChunkedOptimizer(pre_forward_param_sync=False, events=events)
        args = with_backend_values(
            train_one_step_env.args,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
        )
        args.enable_sample_ownership_checker = False

        orig_zero = train_one_step_env.model[0].zero_grad_buffer

        def record_zero_grad_buffer() -> None:
            events.append("model.zero_grad_buffer")
            orig_zero()

        train_one_step_env.model[0].zero_grad_buffer = record_zero_grad_buffer
        monkeypatch.setattr(
            model_module,
            "get_forward_backward_func",
            lambda: (lambda **_kwargs: events.append("forward_backward") or []),
        )

        model_module.train_one_step(
            args=args,
            rollout_id=0,
            step_id=0,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=SimpleNamespace(step=lambda increment: None),
            num_microbatches=1,
            num_rollouts=1,
            witness_info=None,
            attempt=0,
        )

        assert events[:4] == [
            "offload_for_forward(offload_master=True)",
            "model.zero_grad_buffer",
            "optimizer.zero_grad",
            "forward_backward",
        ]
        assert "optimizer.step" in events

    def test_train_one_step_pre_forward_param_sync_runs_after_zero_grads(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from miles.backends.megatron_utils import model as model_module

        events: list[str] = []
        optimizer = _RecordingChunkedOptimizer(pre_forward_param_sync=True, events=events)
        args = with_backend_values(
            train_one_step_env.args,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
        )
        args.enable_sample_ownership_checker = False

        train_one_step_env.model[0].zero_grad_buffer = lambda: events.append("model.zero_grad_buffer")
        monkeypatch.setattr(
            model_module,
            "get_forward_backward_func",
            lambda: (lambda **_kwargs: events.append("forward_backward") or []),
        )

        model_module.train_one_step(
            args=args,
            rollout_id=0,
            step_id=0,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=SimpleNamespace(step=lambda increment: None),
            num_microbatches=1,
            num_rollouts=1,
            witness_info=None,
            attempt=0,
        )

        assert events[:6] == [
            "model.zero_grad_buffer",
            "optimizer.zero_grad",
            "ensure_master_for_pre_forward_param_sync",
            "start_param_sync(force_sync=True)",
            "offload_for_forward(offload_master=True)",
            "forward_backward",
        ]

    def test_train_one_step_synchronizes_before_local_weight_checksum(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from miles.backends.megatron_utils import model as model_module

        events: list[str] = []
        optimizer = _RecordingChunkedOptimizer(events=events)
        args = with_backend_values(
            train_one_step_env.args,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
        )
        args.enable_sample_ownership_checker = False
        args.save_local_weight_checksum = True

        monkeypatch.setattr(
            model_module,
            "dump_local_weight_checksums",
            lambda **_kw: events.append("dump_local_weight_checksums"),
        )

        model_module.train_one_step(
            args=args,
            rollout_id=0,
            step_id=0,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=SimpleNamespace(step=lambda increment: None),
            num_microbatches=1,
            num_rollouts=1,
            witness_info=None,
            attempt=0,
        )

        sync_idx = events.index("synchronize_for_checkpoint")
        dump_idx = events.index("dump_local_weight_checksums")
        assert sync_idx < dump_idx

    def test_finalize_model_grads_prefetches_before_finalize(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from miles.backends.megatron_utils import model as model_module
        from miles.backends.megatron_utils.lora import utils as lora_utils

        events: list[str] = []
        optimizer = _RecordingChunkedOptimizer(events=events)

        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (100, 100))
        monkeypatch.setattr(lora_utils, "reduce_marked_lora_grads", lambda _model: events.append("reduce_lora"))

        def fake_finalize(_model: Any) -> str:
            events.append("finalize_model_grads")
            return "ok"

        result = model_module.finalize_model_grads_with_empty_cache(
            ["model_chunk"], finalize=fake_finalize, chunked_offload_optimizer=optimizer
        )

        assert result == "ok"
        assert events == [
            "prefetch_for_gradient_finalization",
            "reduce_lora",
            "finalize_model_grads",
        ]

    def test_train_offloads_at_end_and_syncs_before_reset(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from miles.backends.megatron_utils import model as model_module

        events: list[str] = []
        optimizer = _RecordingChunkedOptimizer(events=events)
        model_config = SimpleNamespace(num_moe_experts=None)
        args = with_backend_values(
            train_one_step_env.args,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
            use_distributed_optimizer=False,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            align_param_gather=False,
            manual_gc=False,
            calculate_per_token_loss=False,
        )
        args.reset_optimizer_states = True
        args.enable_sample_ownership_checker = False

        monkeypatch.setattr(model_module, "get_model_config", lambda _chunk: model_config)
        monkeypatch.setattr(model_module, "is_first_replica_megatron_main_rank", lambda: False)
        monkeypatch.setattr(
            model_module, "reset_optimizer_states", lambda _opt: events.append("reset_optimizer_states")
        )
        monkeypatch.setattr(
            model_module,
            "train_one_step",
            lambda *_a, **_kw: (events.append("train_one_step") or {}, 1.0, model_module.TrainStepOutcome.NORMAL),
        )

        model_module.train(
            args=args,
            rollout_id=0,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=SimpleNamespace(step=lambda increment: None, get_lr=lambda _pg: 1e-6),
            data_iterator=train_one_step_env.data_iterator,
            num_microbatches=[1],
            num_rollouts=[1],
            witness_info=None,
            attempt=0,
        )

        assert events == [
            "synchronize_for_checkpoint",
            "reset_optimizer_states",
            "train_one_step",
            "offload_for_forward(offload_master=True)",
        ]
        assert model_config.finalize_model_grads_func.keywords["chunked_offload_optimizer"] is optimizer

    def test_save_synchronizes_before_save_checkpoint(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from miles.backends.megatron_utils import model as model_module

        events: list[str] = []
        optimizer = _RecordingChunkedOptimizer(events=events)
        args = with_backend_values(
            train_one_step_env.args,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
        )

        monkeypatch.setattr(model_module, "should_disable_forward_pre_hook", lambda _args: False)
        monkeypatch.setattr(model_module, "is_lora_model", lambda _model: False)
        monkeypatch.setattr(model_module, "save_checkpoint", lambda *_a, **_kw: events.append("save_checkpoint"))

        model_module.save(
            args,
            iteration=1,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=None,
        )

        assert events == ["synchronize_for_checkpoint", "save_checkpoint"]

    def test_rematerialize_cast_mcore_offloads_masters_after_copy(self) -> None:
        from miles.backends.megatron_utils.rematerialize_utils import _build_cast_main_to_params_fn

        events: list[str] = []
        dist_opt = _RecordingChunkedOptimizer(events=events)

        cast_fn = _build_cast_main_to_params_fn(dist_opt, precision_aware=False, chunked_offload=True)
        cast_fn()

        assert events == [
            "copy_main_to_model_params",
            "offload_for_forward(offload_master=True)",
        ]
