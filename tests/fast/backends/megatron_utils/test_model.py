import logging
from argparse import Namespace
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from tests.fast.fixtures.args_fixtures import make_trainer_args, with_backend_values
from tests.fast.utils.test_utils.fault_injector.fakes import _arm_marker_hook

from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.model_companion import ModelCompanion
from miles.utils.test_utils.fault_injector.models import FaultHookName


class FakeModelChunk(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.zero_grad_buffer_count = 0
        self.add_module("model_companion", ModelCompanion(pipeline_rank=0, chunk_index=0, replica_id=(0, 0, 0)))

    def zero_grad_buffer(self) -> None:
        self.zero_grad_buffer_count += 1


class FakeMpu:
    def __init__(self, *, is_last_pipeline_stage: bool = False) -> None:
        self.is_last_pipeline_stage = is_last_pipeline_stage

    def is_pipeline_last_stage(self, ignore_virtual: bool = False) -> bool:
        return self.is_last_pipeline_stage


class FakeForwardBackwardEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs)
        return []


class FakeNonfiniteOptimizer:
    def zero_grad(self) -> None:
        pass

    def prepare_grads(self) -> bool:
        return True


class FakeFiniteOptimizer(FakeNonfiniteOptimizer):
    def __init__(self) -> None:
        self.step_count = 0

    def prepare_grads(self) -> bool:
        return False

    def get_grad_norm(self) -> float:
        return 1.0

    def step(self) -> tuple[bool, float, int]:
        self.step_count += 1
        return True, 1.0, 0


class FakeScheduler:
    def step(self, *, increment: int) -> None:
        pass


@dataclass
class FakeParallelGroup:
    size: int = 1
    rank: int = 0


@dataclass
class FakeParallelState:
    indep_dp: FakeParallelGroup = field(default_factory=FakeParallelGroup)
    effective_dp: FakeParallelGroup = field(default_factory=FakeParallelGroup)


@dataclass
class TrainOneStepEnv:
    args: Namespace
    model: list[FakeModelChunk]
    data_iterator: list[DataIterator]
    parallel_state: FakeParallelState
    forward_backward_engine: FakeForwardBackwardEngine


def make_train_one_step_args(**overrides: Any) -> Namespace:
    defaults: dict[str, Any] = dict(
        debug_disable_optimizer=False,
        multi_lora=False,
        enable_sample_ownership_checker=True,
        custom_megatron_before_train_step_hook_path=None,
        dumper_enable=False,
        dumper_fwd_bwd=[],
        seq_length=8,
        decoder_seq_length=8,
        micro_batch_size=1,
        check_for_nan_in_loss_and_grad=True,
        calculate_per_token_loss=False,
        ci_test=False,
        enable_mtp_training=False,
        rollout_max_response_len=512,
        use_sampling_support_replay=False,
        enable_witness=False,
        save_local_weight_checksum=False,
    )
    return make_trainer_args(**{**defaults, **overrides})


@pytest.fixture
def train_one_step_env(monkeypatch) -> TrainOneStepEnv:
    from miles.backends.megatron_utils import model as model_module

    env = TrainOneStepEnv(
        args=make_train_one_step_args(),
        model=[FakeModelChunk()],
        data_iterator=[
            DataIterator(
                {
                    "lineage_source_sample_indices": [],
                    "lineage_output_indices": [],
                    "lineage_output_counts": [],
                },
                micro_batch_size=1,
            )
        ],
        parallel_state=FakeParallelState(),
        forward_backward_engine=FakeForwardBackwardEngine(),
    )

    monkeypatch.setattr(model_module, "get_parallel_state", lambda: env.parallel_state)
    monkeypatch.setattr("miles.backends.training_utils.parallel.get_parallel_state", lambda: env.parallel_state)
    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: env.forward_backward_engine)
    monkeypatch.setattr(model_module, "mpu", FakeMpu())

    return env


class TestTrainOneStepStructuredLog:
    def test_train_one_step_emits_the_train_tag_in_its_structured_event(
        self, train_one_step_env: TrainOneStepEnv, caplog
    ):
        """Log consumers key train-step events off the train tag, so the caller must emit that tag with its fields."""
        from miles.backends.megatron_utils.model import train_one_step

        with caplog.at_level(logging.INFO, logger="miles.backends.megatron_utils.model"):
            train_one_step(
                args=train_one_step_env.args,
                rollout_id=7,
                step_id=3,
                data_iterator=train_one_step_env.data_iterator,
                model=train_one_step_env.model,
                optimizer=None,
                opt_param_scheduler=None,
                num_microbatches=1,
                num_rollouts=1,
                total_num_microbatches=1,
                witness_info=None,
                attempt=2,
            )

        assert "train op=train_step rollout=7 step=3 attempt=2 outcome=NORMAL valid_step=true" in caplog.messages


class TestMtpGradientGate:
    @pytest.mark.parametrize(
        ("detach", "response_length", "checked"), [(True, 128, True), (False, 128, False), (True, 129, False)]
    )
    def test_non_mtp_gradients_are_checked_only_for_detached_truncated_training(
        self, train_one_step_env: TrainOneStepEnv, detach: bool, response_length: int, checked: bool
    ) -> None:
        """The backend detach flag preserves the real gradient check and its truncation boundary."""
        from miles.backends.megatron_utils.model import train_one_step

        env = train_one_step_env
        env.args = make_train_one_step_args(
            ci_test=True, enable_mtp_training=True, mtp_detach_heads=detach, rollout_max_response_len=response_length
        )
        assert "mtp_detach_heads" not in vars(env.args)
        parameter = torch.nn.Parameter(torch.ones(1))
        parameter.grad = torch.ones(1)
        env.model[0].register_parameter("non_mtp_weight", parameter)

        with pytest.raises(AssertionError, match="Expected all non-MTP parameters") if checked else nullcontext():
            train_one_step(
                args=env.args,
                rollout_id=7,
                step_id=3,
                data_iterator=env.data_iterator,
                model=env.model,
                optimizer=None,
                opt_param_scheduler=None,
                num_microbatches=1,
                num_rollouts=1,
                total_num_microbatches=1,
                witness_info=None,
                attempt=0,
            )


class TestRaggedStepLossScale:
    @pytest.mark.parametrize(
        "calculate_per_token_loss,total_num_microbatches,expected_scale",
        [(False, 5, 2 / (5 / 3)), (False, 6, None), (True, 5, None)],
    )
    def test_megatron_averages_over_the_steps_mean_count_only_on_a_ragged_step(
        self,
        train_one_step_env: TrainOneStepEnv,
        monkeypatch: pytest.MonkeyPatch,
        calculate_per_token_loss: bool,
        total_num_microbatches: int,
        expected_scale: float | None,
    ) -> None:
        """This rank runs 2 micro-batches on dp 3. When the step totals 5, Megatron's 1/2 becomes 1/(5/3) for the
        forward/backward only; an equal step (6) and a per-token loss leave Megatron's scale untouched."""
        from miles.backends.megatron_utils import model as model_module

        env = train_one_step_env
        env.parallel_state.effective_dp.size = 3
        config = SimpleNamespace(grad_scale_func=None, moe_grad_scale_func=None, mtp_grad_scale_func=None)
        monkeypatch.setattr(model_module, "get_model_config", lambda model: config)
        scale_during_forward_backward: list[Any] = []

        def forward_backward(**kwargs: Any) -> list[dict[str, Any]]:
            scale_during_forward_backward.append(config.grad_scale_func)
            return []

        monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward)

        model_module.train_one_step(
            args=make_train_one_step_args(
                calculate_per_token_loss=calculate_per_token_loss, enable_sample_ownership_checker=False
            ),
            rollout_id=7,
            step_id=0,
            data_iterator=env.data_iterator,
            model=env.model,
            optimizer=None,
            opt_param_scheduler=None,
            num_microbatches=2,
            num_rollouts=1,
            total_num_microbatches=total_num_microbatches,
            witness_info=None,
            attempt=0,
        )

        (scale,) = scale_during_forward_backward
        if expected_scale is None:
            assert scale is None
        else:
            assert scale(1.0) == pytest.approx(expected_scale)
        assert config.grad_scale_func is None


class TestTrainOneStepFaultHook:
    @pytest.fixture
    def allreduce_log(self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch) -> list[object]:
        from miles.backends.megatron_utils import model as model_module

        log: list[object] = []
        train_one_step_env.args.enable_sample_ownership_checker = False
        train_one_step_env.parallel_state.indep_dp = FakeParallelGroup(size=2)

        def allreduce(*args: Any, **kwargs: Any) -> tuple[bool, dict[str, float]]:
            log.append("allreduce")
            return True, {}

        monkeypatch.setattr(model_module, "allreduce_grads_and_losses_across_replicas", allreduce)
        return log

    def _train(self, env: TrainOneStepEnv) -> None:
        from miles.backends.megatron_utils.model import train_one_step

        train_one_step(
            args=env.args,
            rollout_id=7,
            step_id=0,
            data_iterator=env.data_iterator,
            model=env.model,
            optimizer=None,
            opt_param_scheduler=None,
            num_microbatches=1,
            num_rollouts=1,
            total_num_microbatches=1,
            witness_info=None,
            attempt=2,
        )

    def test_the_hook_of_this_step_fires_before_the_cross_replica_allreduce(
        self, train_one_step_env: TrainOneStepEnv, allreduce_log: list[object], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fault armed for this rollout and attempt must strike before replicas exchange gradients."""
        _arm_marker_hook(
            monkeypatch,
            log=allreduce_log,
            hook_name=FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE,
            rollout_id=7,
            attempt=2,
        )
        self._train(train_one_step_env)
        assert allreduce_log == [("hook", FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE.value), "allreduce"]

    @pytest.mark.parametrize("filters", [{"rollout_id": 6}, {"attempt": 1}])
    def test_a_hook_armed_for_another_step_or_attempt_does_not_fire(
        self,
        train_one_step_env: TrainOneStepEnv,
        allreduce_log: list[object],
        monkeypatch: pytest.MonkeyPatch,
        filters: dict[str, int],
    ) -> None:
        """The hook must be reached with this step's rollout and attempt so other steps are spared."""
        _arm_marker_hook(
            monkeypatch, log=allreduce_log, hook_name=FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE, **filters
        )
        self._train(train_one_step_env)
        assert allreduce_log == ["allreduce"]

    def test_a_failing_hook_stops_the_step_before_the_allreduce(
        self, train_one_step_env: TrainOneStepEnv, allreduce_log: list[object], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hook failure must surface instead of letting the gradients be exchanged."""
        _arm_marker_hook(
            monkeypatch, log=allreduce_log, hook_name=FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE, fail=True
        )
        with pytest.raises(RuntimeError, match="failed"):
            self._train(train_one_step_env)
        assert allreduce_log == [("hook", FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE.value)]

    def test_a_single_replica_step_never_reaches_the_hook(
        self, train_one_step_env: TrainOneStepEnv, allreduce_log: list[object], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without independent replicas there is no allreduce, so the hook must not fire."""
        train_one_step_env.parallel_state.indep_dp = FakeParallelGroup(size=1)
        _arm_marker_hook(monkeypatch, log=allreduce_log, hook_name=FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE)
        self._train(train_one_step_env)
        assert allreduce_log == []


def test_forward_only_omits_sampling_mask_for_callbacks_that_do_not_replay_sampling_support(monkeypatch):
    from miles.backends.megatron_utils import model as model_module

    def forward_backward(**kwargs):
        output, callback = kwargs["forward_step_func"](kwargs["data_iterator"][0], kwargs["model"][0])
        return [callback(output)]

    callback_kwargs = {}

    def critic_callback(_output, **kwargs):
        callback_kwargs.update(kwargs)
        return {}

    args = make_trainer_args(
        data_pad_size_multiplier=1,
        qkv_format="thd",
        allgather_cp=False,
        enable_witness=False,
        use_rollout_entropy=False,
        custom_megatron_before_log_prob_hook_path=None,
        seq_length=8,
        micro_batch_size=1,
    )
    batch = {
        "tokens": None,
        "input_loss_masks": None,
        "multimodal_train_inputs": None,
        "unconcat_tokens": [],
        "total_lengths": [],
        "response_lengths": [],
        "max_seq_lens": None,
    }
    dumper = Mock()
    dumper.wrap_forward_step.side_effect = lambda fn: fn

    monkeypatch.setattr(model_module, "DumperMegatronUtil", lambda *_args, **_kwargs: dumper)
    monkeypatch.setattr(model_module, "get_model_config", lambda _model: Mock(timers=None))
    monkeypatch.setattr(model_module, "get_batch", lambda *_args, **_kwargs: batch)
    monkeypatch.setattr(model_module, "get_packed_seq_params", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward)
    monkeypatch.setattr(model_module, "mpu", FakeMpu())

    model_module.forward_only(
        critic_callback,
        args,
        [Mock()],
        [Mock()],
        [1],
        rollout_id=0,
    )

    assert "rollout_sampling_mask" not in callback_kwargs


@pytest.mark.parametrize(
    ("loss_type", "fetched"),
    [("policy_loss", True), ("score_centering", True), ("custom_loss", True), ("sft_loss", False)],
)
def test_sampling_support_replay_fetches_sampling_masks_for_losses_that_score_the_support(
    monkeypatch, loss_type: str, fetched: bool
):
    """A custom loss reads the replayed sampling support like the built-in policy losses."""
    from miles.backends.megatron_utils import model as model_module

    class BatchFetched(Exception):
        pass

    def get_batch(_data_iterator, keys, *_args, **_kwargs):
        raise BatchFetched(keys)

    def forward_backward(**kwargs):
        kwargs["forward_step_func"](kwargs["data_iterator"][0], kwargs["model"][0])

    args = make_trainer_args(
        loss_type=loss_type,
        use_sampling_support_replay=True,
        data_pad_size_multiplier=1,
        qkv_format="thd",
        allgather_cp=False,
        seq_length=8,
        decoder_seq_length=8,
        micro_batch_size=1,
    )
    dumper = Mock()
    dumper.wrap_forward_step.side_effect = lambda fn: fn
    monkeypatch.setattr(model_module, "get_batch", get_batch)
    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward)

    with pytest.raises(BatchFetched) as fetched_keys:
        model_module.run_forward_backward_pass(args, dumper, [Mock()], [Mock()], 1, 1)

    keys = fetched_keys.value.args[0]
    assert ("rollout_sampling_mask_ids" in keys) is fetched
    assert ("rollout_sampling_mask_offsets" in keys) is fetched


class TestTrainOneStepModelCompanion:
    def test_disabled_check_skips_witness_identity_collection(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ordinary training needs neither a companion nor sample identity fields."""
        from miles.backends.megatron_utils import model as model_module

        train_one_step_env.args.enable_sample_ownership_checker = False
        del train_one_step_env.model[0].model_companion
        train_one_step_env.data_iterator[0].rollout_data.clear()
        optimizer = FakeFiniteOptimizer()

        def reject_witness_work(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("Witness collection must be disabled")

        monkeypatch.setattr(
            model_module.SampleIdentityExtractor, "get_consumed_sample_identities", reject_witness_work
        )
        monkeypatch.setattr(model_module.SampleIdentityExtractor, "gather_sample_identities", reject_witness_work)

        _, _, outcome = model_module.train_one_step(
            args=train_one_step_env.args,
            rollout_id=7,
            step_id=3,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=FakeScheduler(),
            num_microbatches=1,
            num_rollouts=1,
            total_num_microbatches=1,
            witness_info=None,
            attempt=2,
        )

        assert outcome is model_module.TrainStepOutcome.NORMAL
        assert optimizer.step_count == 1

    def test_successful_step_records_consumed_rows_as_trained(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A successful optimizer update records each consumed row as trained."""
        from miles.backends.megatron_utils import model as model_module

        identity_fields = train_one_step_env.data_iterator[0].rollout_data
        identity_fields["lineage_source_sample_indices"] = [7]
        identity_fields["lineage_output_indices"] = [0]
        identity_fields["lineage_output_counts"] = [1]
        train_one_step_env.args = with_backend_values(train_one_step_env.args, check_for_nan_in_loss_and_grad=False)

        def forward_backward_engine(**kwargs: Any) -> list[dict[str, Any]]:
            kwargs["data_iterator"][0].offset = 1
            return []

        monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward_engine)

        _, _, outcome = model_module.train_one_step(
            args=train_one_step_env.args,
            rollout_id=7,
            step_id=3,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=FakeFiniteOptimizer(),
            opt_param_scheduler=FakeScheduler(),
            num_microbatches=1,
            num_rollouts=1,
            total_num_microbatches=1,
            witness_info=None,
            attempt=2,
        )

        assert outcome is model_module.TrainStepOutcome.NORMAL
        assert train_one_step_env.model[0].model_companion.snapshot_sample_consumptions(is_skipped=False) == {
            model_module.SampleLineage(source_sample_index=7, output_index=0, output_count=1): 1
        }
        assert train_one_step_env.model[0].model_companion.snapshot_sample_consumptions(is_skipped=True) == {}
        assert train_one_step_env.model[0].model_companion.weight_version.item() == 1

    def test_nonfinite_step_records_consumed_rows_as_skipped(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A nonfinite optimizer skip records each consumed row without marking it trained."""
        from miles.backends.megatron_utils import model as model_module

        identity_fields = train_one_step_env.data_iterator[0].rollout_data
        identity_fields["lineage_source_sample_indices"] = [7]
        identity_fields["lineage_output_indices"] = [1]
        identity_fields["lineage_output_counts"] = [2]
        train_one_step_env.args = with_backend_values(train_one_step_env.args, check_for_nan_in_loss_and_grad=False)
        train_one_step_env.forward_backward_engine = FakeForwardBackwardEngine()

        def forward_backward_engine(**kwargs: Any) -> list[dict[str, Any]]:
            kwargs["data_iterator"][0].offset = 1
            return []

        monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward_engine)

        _, _, outcome = model_module.train_one_step(
            args=train_one_step_env.args,
            rollout_id=7,
            step_id=3,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=FakeNonfiniteOptimizer(),
            opt_param_scheduler=None,
            num_microbatches=1,
            num_rollouts=1,
            total_num_microbatches=1,
            witness_info=None,
            attempt=2,
        )

        assert train_one_step_env.model[0].model_companion.weight_version.item() == 0
        assert outcome is model_module.TrainStepOutcome.NORMAL
        assert train_one_step_env.model[0].model_companion.snapshot_sample_consumptions(is_skipped=False) == {}
        assert train_one_step_env.model[0].model_companion.snapshot_sample_consumptions(is_skipped=True) == {
            model_module.SampleLineage(source_sample_index=7, output_index=1, output_count=2): 1
        }

    def test_ft_discard_does_not_record_consumed_rows_as_skipped(
        self, train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A discarded FT attempt leaves both successful outcome counters unchanged."""
        from miles.backends.megatron_utils import model as model_module

        identity_fields = train_one_step_env.data_iterator[0].rollout_data
        identity_fields["lineage_source_sample_indices"] = [7]
        identity_fields["lineage_output_indices"] = [0]
        identity_fields["lineage_output_counts"] = [1]
        train_one_step_env.parallel_state.indep_dp.size = 2
        train_one_step_env.args = with_backend_values(train_one_step_env.args, check_for_nan_in_loss_and_grad=False)

        def forward_backward_engine(**kwargs: Any) -> list[dict[str, Any]]:
            kwargs["data_iterator"][0].offset = 1
            return []

        def discard_attempt(*_args: Any, collect_training_metadata, **_kwargs: Any) -> tuple[bool, dict]:
            collect_training_metadata()
            return False, {}

        optimizer = FakeFiniteOptimizer()
        monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: forward_backward_engine)
        monkeypatch.setattr(model_module, "allreduce_grads_and_losses_across_replicas", discard_attempt)

        _, _, outcome = model_module.train_one_step(
            args=train_one_step_env.args,
            rollout_id=7,
            step_id=0,
            data_iterator=train_one_step_env.data_iterator,
            model=train_one_step_env.model,
            optimizer=optimizer,
            opt_param_scheduler=None,
            num_microbatches=1,
            num_rollouts=1,
            total_num_microbatches=1,
            witness_info=None,
            attempt=2,
        )

        assert outcome is model_module.TrainStepOutcome.DISCARDED_SHOULD_RETRY
        assert optimizer.step_count == 0
        assert train_one_step_env.model[0].model_companion.snapshot_sample_consumptions(is_skipped=False) == {}
        assert train_one_step_env.model[0].model_companion.snapshot_sample_consumptions(is_skipped=True) == {}


@pytest.mark.parametrize("tensor_norm", [False, True])
def test_ft_discard_stays_invalid_with_finite_gradient_norm(
    train_one_step_env: TrainOneStepEnv, monkeypatch: pytest.MonkeyPatch, tensor_norm: bool
) -> None:
    """A finite gradient norm cannot revive a failed collective and update weights."""
    from miles.backends.megatron_utils import model as model_module

    env = train_one_step_env
    env.args.enable_sample_ownership_checker = False
    env.args = with_backend_values(env.args, check_for_nan_in_loss_and_grad=False)
    env.args = with_backend_values(env.args, calculate_per_token_loss=False)
    env.parallel_state.indep_dp.size = 2

    def reject_optimizer_step() -> None:
        raise AssertionError("A discarded step must not update weights")

    optimizer = SimpleNamespace(
        zero_grad=lambda: None,
        prepare_grads=lambda: False,
        get_grad_norm=lambda: torch.tensor(1.0) if tensor_norm else 1.0,
        step=reject_optimizer_step,
    )
    monkeypatch.setattr(
        model_module, "allreduce_grads_and_losses_across_replicas", lambda *args, **kwargs: (False, {})
    )

    _, _, outcome = model_module.train_one_step(
        args=env.args,
        rollout_id=7,
        step_id=0,
        data_iterator=env.data_iterator,
        model=env.model,
        optimizer=optimizer,
        opt_param_scheduler=None,
        num_microbatches=1,
        num_rollouts=1,
        total_num_microbatches=1,
        witness_info=None,
        attempt=2,
    )

    assert outcome is model_module.TrainStepOutcome.DISCARDED_SHOULD_RETRY
