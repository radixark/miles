import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from tests.fast.backends.megatron_utils.sdk_config_fixtures import _ModelSdk, _SdkModel, model_sdk
from tests.fast.fixtures.args_fixtures import make_trainer_args
from tests.fast.fixtures.hook_consumer_fixtures import _hook

from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.types import TrainStepOutcome
from miles.utils.audit_utils.event_logger import logger as event_logger_module
from miles.utils.audit_utils.event_logger.logger import EventLogger
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.function_registry import function_registry

__all__ = ["model_sdk"]


class TestBackendIterationHooks:
    @pytest.mark.parametrize(
        "chunks,overlap,align,param_overlap,param_align",
        [
            (1, True, True, False, False),
            (2, False, False, True, True),
            (2, True, True, True, True),
            (2, True, False, True, False),
            (1, False, False, False, False),
        ],
    )
    def test_backend_overlap_flags_select_single_or_virtual_pipeline_sync_hooks(
        self, model_sdk: _ModelSdk, chunks: int, overlap: bool, align: bool, param_overlap: bool, param_align: bool
    ) -> None:
        """Backend overlap and alignment flags install the external DDP hooks with the required scalar or list shape."""
        args = make_trainer_args(
            overlap_grad_reduce=overlap,
            align_grad_reduce=align,
            overlap_param_gather=param_overlap,
            align_param_gather=param_align,
        )
        models = [_SdkModel() for _ in range(chunks)]
        optimizer = Mock()

        config = model_sdk.module.setup_train_iteration_config(args, models, optimizer, disable_optimizer=False)

        assert config.grad_scale_func == optimizer.scale_loss
        assert config.timers is None
        expected_no_sync = [model.no_sync for model in models]
        expected_grad_sync = [model.start_grad_sync for model in models]
        expected_param_sync = [model.start_param_sync for model in models]
        if chunks == 1:
            expected_no_sync, expected_grad_sync, expected_param_sync = (
                expected_no_sync[0],
                expected_grad_sync[0],
                expected_param_sync[0],
            )
        assert config.no_sync_func == (expected_no_sync if overlap else None)
        assert config.grad_sync_func == (expected_grad_sync if overlap and align else None)
        assert config.param_sync_func == (expected_param_sync if param_overlap and param_align else None)
        assert config.finalize_model_grads_func.func is model_sdk.module.finalize_model_grads_with_empty_cache
        # non-LoRA runs need no Bridge: they finalize with Megatron core
        assert config.finalize_model_grads_func.keywords == {"finalize": model_sdk.module.finalize_model_grads}


class TestBackendTrainLoopOptions:
    @pytest.mark.parametrize(
        "per_token,manual_gc,expected",
        [(False, False, 2.0), (True, False, 8.0), (False, True, 2.0)],
    )
    def test_real_train_loop_uses_backend_gc_and_mtp_loss_scaling(
        self,
        model_sdk: _ModelSdk,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        per_token: bool,
        manual_gc: bool,
        expected: float,
    ) -> None:
        """Actual training logs the backend-selected MTP normalization and applies manual collection only when enabled."""
        from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

        args = make_trainer_args(
            manual_gc=manual_gc,
            manual_gc_interval=3,
            calculate_per_token_loss=per_token,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            align_param_gather=False,
            use_distributed_optimizer=False,
            debug_disable_optimizer=True,
            enable_mtp_training=True,
            reset_optimizer_states=False,
            seq_length=8,
            decoder_seq_length=8,
            micro_batch_size=1,
            enable_sample_ownership_checker=False,
            enable_witness=False,
            save_local_weight_checksum=False,
            dumper_enable=False,
            use_sampling_support_replay=False,
            ci_test=False,
            trainer_model_id=None,
        )
        disable, collect, reduced, cleaned = Mock(), Mock(), Mock(), Mock()
        monkeypatch.setattr(model_sdk.module.gc, "disable", disable)
        monkeypatch.setattr(model_sdk.module.gc, "collect", collect)
        monkeypatch.setattr(MTPLossLoggingHelper, "tracker", {"values": torch.tensor(8.0)})
        monkeypatch.setattr(MTPLossLoggingHelper, "reduce_loss_in_tracker", reduced)
        monkeypatch.setattr(MTPLossLoggingHelper, "clean_loss_in_tracker", cleaned)
        monkeypatch.setattr(
            model_sdk.module,
            "_reduce_moe_aux_losses",
            lambda config, num_microbatches: {"load_balancing_loss": torch.tensor(float(num_microbatches))},
        )
        event_logger = EventLogger(log_dir=tmp_path, source=SimpleProcessIdentity(component="main"))
        monkeypatch.setattr(event_logger_module, "_event_logger", event_logger)

        outcome = model_sdk.module.train(
            args=args,
            rollout_id=0,
            model=[model_sdk.model],
            optimizer=None,
            opt_param_scheduler=None,
            data_iterator=[DataIterator({}, micro_batch_size=1)],
            num_microbatches=[4],
            num_rollouts=[8],
            witness_info=None,
            attempt=0,
        )

        records = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        [metric] = [record for record in records if record["type"] == "metric"]
        assert metric["metrics"]["train/mtp_loss"] == expected
        assert metric["metrics"]["train/load_balancing_loss"] == 4.0
        assert outcome == TrainStepOutcome.NORMAL
        assert disable.call_count == collect.call_count == int(manual_gc)
        reduced.assert_called_once_with()
        cleaned.assert_called_once_with()

    @staticmethod
    def _train_with_train_step_log_function(model_sdk: _ModelSdk, metrics: dict[str, float]) -> list[tuple]:
        hook = _hook()
        args = make_trainer_args(
            manual_gc=False,
            calculate_per_token_loss=False,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            align_param_gather=False,
            use_distributed_optimizer=False,
            debug_disable_optimizer=True,
            enable_mtp_training=False,
            reset_optimizer_states=False,
            seq_length=8,
            decoder_seq_length=8,
            micro_batch_size=1,
            enable_sample_ownership_checker=False,
            enable_witness=False,
            save_local_weight_checksum=False,
            dumper_enable=False,
            use_sampling_support_replay=False,
            ci_test=False,
            trainer_model_id=None,
            custom_megatron_train_step_log_function_path=hook,
        )
        calls = []

        def log_train_step(
            rollout_id, step_id, view, model, optimizer, opt_param_scheduler, num_microbatches, extra_metrics
        ):
            calls.append(
                (view.hook_marker, rollout_id, step_id, model, optimizer, opt_param_scheduler, num_microbatches)
            )
            extra_metrics.update(metrics)

        with function_registry.temporary(hook.path, log_train_step):
            model_sdk.module.train(
                args=args,
                rollout_id=2,
                model=[model_sdk.model],
                optimizer=None,
                opt_param_scheduler=None,
                data_iterator=[DataIterator({}, micro_batch_size=1)],
                num_microbatches=[4],
                num_rollouts=[8],
                witness_info=None,
                attempt=0,
            )
        return calls

    @staticmethod
    def _logged_metrics(tmp_path: Path) -> list[dict]:
        records = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        return [record["metrics"] for record in records if record["type"] == "metric"]

    def test_the_train_step_log_function_gets_the_step_and_what_it_adds_is_logged(
        self, model_sdk: _ModelSdk, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        event_logger = EventLogger(log_dir=tmp_path, source=SimpleProcessIdentity(component="main"))
        monkeypatch.setattr(event_logger_module, "_event_logger", event_logger)

        calls = self._train_with_train_step_log_function(model_sdk, {"router_load_entropy": 0.75})

        assert calls == [(41, 2, 0, [model_sdk.model], None, None, 4)]
        [metrics] = self._logged_metrics(tmp_path)
        assert metrics["train/router_load_entropy"] == 0.75

    @pytest.mark.parametrize("name", ["grad_norm", "step"])
    def test_a_train_step_log_function_adding_a_name_miles_logs_is_refused(
        self, model_sdk: _ModelSdk, name: str
    ) -> None:
        with pytest.raises(ValueError, match=name):
            self._train_with_train_step_log_function(model_sdk, {name: 1.0})

    def test_negative_backend_manual_gc_interval_is_rejected_before_pipeline_execution(
        self, model_sdk: _ModelSdk
    ) -> None:
        """An invalid manual collection interval fails before any training microbatch is submitted."""
        args = make_trainer_args(
            manual_gc=True,
            manual_gc_interval=-1,
            debug_disable_optimizer=True,
            reset_optimizer_states=False,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            align_param_gather=False,
        )

        with pytest.raises(AssertionError, match="Manual garbage collection interval"):
            model_sdk.module.train(
                args=args,
                rollout_id=0,
                model=[model_sdk.model],
                optimizer=None,
                opt_param_scheduler=None,
                data_iterator=[DataIterator({}, micro_batch_size=1)],
                num_microbatches=[1],
                num_rollouts=[1],
                witness_info=None,
                attempt=0,
            )

        assert model_sdk.pipeline_calls == []
