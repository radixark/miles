import sys
import types
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from megatron.core.packed_seq_params import PackedSeqParams
from tests.fast.fixtures.args_fixtures import make_trainer_args, make_trainer_config

if TYPE_CHECKING:
    from miles.backends.megatron_utils.model import LoadCheckpointOutput


def _stub_module(name: str, attrs: dict[str, object] | None = None, is_package: bool = False) -> types.ModuleType:
    module = types.ModuleType(name)
    if is_package:
        module.__path__ = []
    if attrs is not None:
        for attr_name, value in attrs.items():
            setattr(module, attr_name, value)
    sys.modules[name] = module
    return module


class _DummyDDP:
    pass


class _DummyModel:
    pass


class _DummyOptimizer:
    pass


class _DummyChainedOptimizer:
    pass


class _DummyDistributedOptimizer:
    pass


class _DummyScheduler:
    pass


class _DummyOptimizerConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeModelChunk:
    role: str | None = None


@pytest.fixture(scope="module", autouse=True)
def _mock_megatron_environment():
    original_modules = dict(sys.modules)
    try:
        _stub_module("megatron", is_package=True)
        core_module = _stub_module("megatron.core", is_package=True)
        core_module.mpu = types.SimpleNamespace()
        core_module.tensor_parallel = _stub_module(
            "megatron.core.tensor_parallel",
            {"model_parallel_cuda_manual_seed": MagicMock()},
            is_package=True,
        )
        _stub_module(
            "megatron.core.tensor_parallel.random",
            {"_get_all_rng_states": MagicMock(), "_set_all_rng_states": MagicMock()},
        )
        _stub_module(
            "megatron.core.distributed",
            {
                "DistributedDataParallel": _DummyDDP,
                "finalize_model_grads": MagicMock(),
            },
        )
        _stub_module(
            "megatron.core.enums",
            {"ModelType": types.SimpleNamespace(encoder_or_decoder="encoder_or_decoder")},
        )
        _stub_module("megatron.core.models", is_package=True)
        _stub_module("megatron.core.models.gpt", {"GPTModel": _DummyModel})
        _stub_module(
            "megatron.core.optimizer",
            {
                "DistributedOptimizer": _DummyDistributedOptimizer,
                "OptimizerConfig": _DummyOptimizerConfig,
                "get_megatron_optimizer": MagicMock(),
                "Adam": _DummyOptimizer,
                "CPUAdam": _DummyOptimizer,
            },
            is_package=True,
        )
        _stub_module("megatron.core.optimizer.emerging_optimizers", {"TensorParallelMuon": _DummyOptimizer})
        _stub_module("megatron.core.optimizer.muon", {"get_megatron_muon_optimizer": MagicMock()})
        _stub_module("megatron.core.optimizer.distrib_optimizer", {"DistributedOptimizer": _DummyDistributedOptimizer})
        _stub_module(
            "megatron.core.optimizer.optimizer",
            {
                "ChainedOptimizer": _DummyChainedOptimizer,
                "MegatronOptimizer": _DummyOptimizer,
            },
        )
        _stub_module("megatron.core.optimizer_param_scheduler", {"OptimizerParamScheduler": _DummyScheduler})
        _stub_module("megatron.core.packed_seq_params", {"PackedSeqParams": PackedSeqParams})
        _stub_module("megatron.core.pipeline_parallel", {"get_forward_backward_func": MagicMock()})
        _stub_module("megatron.core.transformer", is_package=True)
        _stub_module("megatron.core.transformer.utils", {"sharded_state_dict_default": MagicMock()})
        _stub_module("megatron.core.utils", {"get_model_config": MagicMock(), "unwrap_model": MagicMock()})
        _stub_module("megatron.core.config", {"set_experimental_flag": MagicMock()})
        _stub_module("megatron.core.num_microbatches_calculator", {"init_num_microbatches_calculator": MagicMock()})
        _stub_module("megatron.training", is_package=True)
        _stub_module(
            "megatron.training.global_vars",
            {
                "get_args": MagicMock(),
                "_build_tokenizer": MagicMock(),
                "set_args": MagicMock(),
            },
        )
        _stub_module("megatron.training.training", {"get_model": MagicMock()})
        _stub_module(
            "megatron.training.checkpointing",
            {
                "get_checkpoint_name": MagicMock(),
                "load_checkpoint": MagicMock(),
                "save_checkpoint": MagicMock(),
            },
        )
        _stub_module("sglang.srt.debug_utils", is_package=True)
        _stub_module(
            "sglang.srt.debug_utils.dumper",
            {
                "DumperConfig": MagicMock(),
                "_get_rank": MagicMock(return_value=0),
                "dumper": MagicMock(),
            },
        )
        _stub_module(
            "miles.backends.megatron_utils.lora.bridge",
            {
                "_ensure_model_list": MagicMock(),
                "_setup_lora_model_via_bridge": MagicMock(),
            },
        )
        _stub_module(
            "miles.backends.megatron_utils.model_provider",
            {
                "get_model_provider_func": MagicMock(),
                "LinearForLastLayer": _DummyModel,
            },
        )
        yield
    finally:
        sys.modules.clear()
        sys.modules.update(original_modules)


def _patch_initialize_side_effects(stack: ExitStack) -> None:
    stack.enter_context(patch("miles.backends.megatron_utils.model.clear_memory"))
    stack.enter_context(patch("miles.backends.megatron_utils.model.check_peak_gpu_memory_after_load"))
    stack.enter_context(patch("miles.backends.megatron_utils.model.check_model_hashes"))


def _initialize_with_scheduler(*, iteration: int = 100, **overrides) -> MagicMock:
    from miles.backends.megatron_utils.model import LoadCheckpointOutput, initialize_model_and_optimizer

    args = make_trainer_config(
        global_batch_size=8,
        finetune=False,
        pretrained_checkpoint="/checkpoint",
        **overrides,
    )
    model = [_FakeModelChunk()]
    optimizer = object()
    opt_param_scheduler = MagicMock()

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "miles.backends.megatron_utils.model.setup_model_and_optimizer",
                return_value=(model, optimizer, opt_param_scheduler),
            )
        )
        stack.enter_context(
            patch("miles.backends.megatron_utils.model.load_checkpoint", return_value=(iteration, True))
        )
        _patch_initialize_side_effects(stack)
        result = initialize_model_and_optimizer(args, resume_from_ckpt=True)

    assert result == (
        model,
        optimizer,
        opt_param_scheduler,
        LoadCheckpointOutput(loaded_rollout_id=iteration, start_rollout_id=iteration + 1, schedule_first_rollout=0),
    )
    return opt_param_scheduler


@pytest.mark.parametrize("use_checkpoint_opt_param_scheduler", [True, False])
def test_initialize_does_not_step_scheduler_restored_from_checkpoint(use_checkpoint_opt_param_scheduler):
    """Megatron restores the step count with the optimizer, whichever scheduler settings win."""
    scheduler = _initialize_with_scheduler(use_checkpoint_opt_param_scheduler=use_checkpoint_opt_param_scheduler)

    scheduler.step.assert_not_called()


@pytest.mark.parametrize("use_checkpoint_opt_param_scheduler", [True, False])
def test_initialize_steps_scheduler_when_checkpoint_did_not_restore_it(use_checkpoint_opt_param_scheduler):
    """--no-load-optim skips the scheduler state, so the step count is rebuilt from the iteration."""
    scheduler = _initialize_with_scheduler(
        use_checkpoint_opt_param_scheduler=use_checkpoint_opt_param_scheduler,
        no_load_optim=True,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
    )

    # rollouts 0..100 each trained 2 global batches of 8
    scheduler.step.assert_called_once_with(increment=101 * 16)


def test_initialize_refreshes_scheduler_after_a_release_checkpoint():
    """A release checkpoint returns iteration 0 without scheduler state, so step(0) must still refresh lr/wd."""
    scheduler = _initialize_with_scheduler(iteration=0)

    scheduler.step.assert_called_once_with(increment=0)


def _load_model_state_with(
    *,
    tmp_path: Path,
    finetune: bool,
    iteration: int,
    restored_trained_iteration: bool | None = None,
    adapter_iteration: int | None = None,
    adapter_scheduler_restored: bool = True,
    adapter_first_rollout: int = 0,
    opt_param_scheduler=None,
    lora_adapter_path: str | None = None,
    write_tracker: bool = True,
    ckpt_step: int | None = None,
    exit_on_missing_checkpoint: bool = False,
    resume_from_ckpt: bool,
    megatron_to_hf_mode: str = "core",
    **trainer_values,
) -> "LoadCheckpointOutput":
    from miles.backends.megatron_utils.lora.checkpoint import AdapterRestore
    from miles.backends.megatron_utils.model import load_model_state

    load_dir = tmp_path / "ckpt"
    load_dir.mkdir()
    if restored_trained_iteration is None:
        restored_trained_iteration = not finetune or iteration > 0
    if write_tracker:
        (load_dir / "latest_checkpointed_iteration.txt").write_text(str(iteration))

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "miles.backends.megatron_utils.model.load_checkpoint",
                return_value=(iteration, restored_trained_iteration),
            )
        )
        stack.enter_context(
            patch(
                "miles.backends.megatron_utils.model.restore_single_lora",
                return_value=AdapterRestore(adapter_iteration, adapter_scheduler_restored, adapter_first_rollout),
            )
        )
        _patch_initialize_side_effects(stack)
        return load_model_state(
            make_trainer_args(
                use_checkpoint_opt_param_scheduler=True,
                global_batch_size=8,
                finetune=finetune,
                lora_rank=0 if lora_adapter_path is None else 8,
                megatron_to_hf_mode=megatron_to_hf_mode,
                lora_adapter_path=lora_adapter_path,
                load=str(load_dir),
                ckpt_step=ckpt_step,
                exit_on_missing_checkpoint=exit_on_missing_checkpoint,
                **trainer_values,
            ),
            model=[_FakeModelChunk()],
            optimizer=None,
            opt_param_scheduler=opt_param_scheduler,
            role="actor",
            checkpointing_context=None,
            resume_from_ckpt=resume_from_ckpt,
            adapter_no_load_optim=False,
        )


class TestWhereALoadSaysTheRunStarts:
    def test_a_finetune_load_starts_the_run_at_rollout_zero(self, tmp_path: Path):
        """--finetune means there is no run to continue, so rollout 0 is still ahead rather than behind."""
        assert (
            _load_model_state_with(
                tmp_path=tmp_path, finetune=True, iteration=0, resume_from_ckpt=False
            ).start_rollout_id
            == 0
        )

    def test_a_resumed_load_starts_the_run_after_the_checkpoint_it_read(self, tmp_path: Path):
        """The checkpoint's own rollout is done, so the run continues at the next one."""
        assert (
            _load_model_state_with(
                tmp_path=tmp_path, finetune=False, iteration=100, resume_from_ckpt=True
            ).start_rollout_id
            == 101
        )

    def test_a_run_that_restored_the_iteration_zero_checkpoint_it_wrote_starts_at_one(self, tmp_path: Path):
        """A real resume from the very first checkpoint must not be read as a finetune that starts over."""
        output = _load_model_state_with(tmp_path=tmp_path, finetune=False, iteration=0, resume_from_ckpt=True)

        assert output.start_rollout_id == 1

    def test_reference_checkpoint_iteration_does_not_resume_a_new_run(self, tmp_path: Path) -> None:
        """Reference initialization retains the loaded iteration but starts new rollout state at zero."""
        output = _load_model_state_with(
            tmp_path=tmp_path, finetune=False, iteration=100, resume_from_ckpt=False, megatron_to_hf_mode="bridge"
        )

        assert output.loaded_rollout_id == 100
        assert output.start_rollout_id == 0

    def test_weight_initialization_with_a_trained_iteration_is_refused(self, tmp_path: Path):
        """Weight initialization cannot claim a nonzero trained iteration."""
        with pytest.raises(AssertionError, match="Weight initialization returned a trained iteration"):
            _load_model_state_with(
                tmp_path=tmp_path,
                finetune=True,
                iteration=100,
                restored_trained_iteration=False,
                resume_from_ckpt=False,
            )

    def test_explicit_reference_weights_still_start_at_zero(self, tmp_path: Path) -> None:
        """Selecting reference weights by step does not turn finetuning into resumed training."""
        output = _load_model_state_with(
            tmp_path=tmp_path,
            finetune=True,
            iteration=0,
            ckpt_step=7,
            write_tracker=False,
            resume_from_ckpt=False,
        )

        assert (output.loaded_rollout_id, output.start_rollout_id) == (0, 0)

    @pytest.mark.parametrize(
        "selector",
        [{"ckpt_step": 7}, {"exit_on_missing_checkpoint": True}],
        ids=["checkpoint-step", "exit-on-missing"],
    )
    def test_an_explicit_selection_enters_the_checkpoint_loader_without_a_tracker(self, tmp_path, selector):
        """Explicit selectors reach the loader even when no latest-checkpoint tracker exists."""
        output = _load_model_state_with(
            tmp_path=tmp_path,
            finetune=False,
            iteration=7,
            write_tracker=False,
            resume_from_ckpt=False,
            **selector,
        )

        assert (output.loaded_rollout_id, output.start_rollout_id) == (7, 8)


@pytest.mark.parametrize(
    ("rollout_batch_size", "dynamic", "trained_per_rollout"),
    [
        (2, False, 8),  # 1 step of 8
        (4, False, 16),  # 2 steps of 8
        (5, False, 16),  # 2 steps of 8, the other 4 samples trimmed
        (5, True, 18),  # 2 steps of 9 on DP 3, the other 2 samples trimmed
    ],
    ids=["one-step", "several-steps", "trimmed", "dynamic"],
)
def test_a_full_checkpoint_without_scheduler_state_replays_the_samples_its_rollouts_trained(
    tmp_path: Path, rollout_batch_size: int, dynamic: bool, trained_per_rollout: int
) -> None:
    """Under --no-load-optim the scheduler resumes at the samples rollouts 0..100 trained, not at 100 steps."""
    scheduler = MagicMock()
    with patch(
        "miles.backends.megatron_utils.model.get_parallel_state",
        return_value=types.SimpleNamespace(effective_dp=types.SimpleNamespace(size=3)),
    ):
        _load_model_state_with(
            tmp_path=tmp_path,
            finetune=False,
            iteration=100,
            no_load_optim=True,
            opt_param_scheduler=scheduler,
            resume_from_ckpt=True,
            rollout_batch_size=rollout_batch_size,
            n_samples_per_prompt=4,
            use_dynamic_global_batch_size=dynamic,
            dynamic_global_batch_steps=2,
        )
    scheduler.step.assert_called_once_with(increment=101 * trained_per_rollout)


def test_a_run_that_starts_at_rollout_zero_from_a_trained_reference_starts_its_schedule_at_zero(
    tmp_path: Path,
) -> None:
    """A bridge --ref-load keeps the reference's iteration, but the new run has trained none of its samples."""
    scheduler = MagicMock()
    output = _load_model_state_with(
        tmp_path=tmp_path,
        finetune=False,
        iteration=20,
        no_load_optim=True,
        opt_param_scheduler=scheduler,
        resume_from_ckpt=False,
        megatron_to_hf_mode="bridge",
        rollout_batch_size=4,
        n_samples_per_prompt=4,
    )
    assert output.start_rollout_id == 0
    scheduler.step.assert_called_once_with(increment=0)


class TestALoraAdapterThatCarriesItsOwnIteration:
    """LoRA saves write no tracker, so a LoRA resume loads the base under --finetune (iteration 0, nothing
    trained) and the adapter checkpoint alone says whether, and where, training stopped."""

    def _start(self, tmp_path: Path, adapter_iteration: int | None) -> "LoadCheckpointOutput":
        return _load_model_state_with(
            tmp_path=tmp_path,
            finetune=True,
            iteration=0,
            adapter_iteration=adapter_iteration,
            lora_adapter_path=str(tmp_path / "adapter"),
            resume_from_ckpt=False,
        )

    def test_a_resume_at_iteration_zero_continues_after_it(self, tmp_path: Path) -> None:
        """An adapter's saved iteration zero is a trained iteration, not a missing training state."""
        assert self._start(tmp_path, adapter_iteration=0).start_rollout_id == 1

    def test_a_resume_continues_after_the_iteration_the_adapter_names(self, tmp_path: Path) -> None:
        output = self._start(tmp_path, adapter_iteration=100)

        assert (output.loaded_rollout_id, output.start_rollout_id) == (100, 101)

    def test_adapter_weights_without_training_state_start_at_rollout_zero(self, tmp_path: Path) -> None:
        """An HF adapter or shards saved without training state carry no iteration to continue from."""
        assert self._start(tmp_path, adapter_iteration=None).start_rollout_id == 0

    @pytest.mark.parametrize("dynamic", [False, True])
    def test_an_adapter_without_megatron_scheduler_state_steps_the_scheduler_past_its_rollout(
        self, tmp_path: Path, dynamic: bool
    ) -> None:
        """A torchtitan-written adapter dir has an iteration but no Megatron scheduler state; the scheduler counts
        trained samples, and rollouts 0..100 each trained 16 of their 20 (global batch 8, or dynamic on DP 8)."""
        scheduler = MagicMock()
        with patch(
            "miles.backends.megatron_utils.model.get_parallel_state",
            return_value=types.SimpleNamespace(effective_dp=types.SimpleNamespace(size=8)),
        ):
            _load_model_state_with(
                tmp_path=tmp_path,
                finetune=True,
                iteration=0,
                adapter_iteration=100,
                adapter_scheduler_restored=False,
                opt_param_scheduler=scheduler,
                lora_adapter_path=str(tmp_path / "adapter"),
                resume_from_ckpt=False,
                rollout_batch_size=5,
                n_samples_per_prompt=4,
                use_dynamic_global_batch_size=dynamic,
            )
        scheduler.step.assert_called_once_with(increment=101 * 16)

    @pytest.mark.parametrize(
        ("dp_size", "steps", "trained_per_rollout"),
        [
            (2, 2, 20),  # 2 steps of 10
            (3, 2, 18),  # 2 steps of 9
            (8, 2, 16),  # 2 steps of 8
            (8, 4, 16),  # fewer than 4 * 8 samples: 2 steps of one sample per DP rank
        ],
    )
    def test_an_adapter_replays_the_samples_a_dynamic_batch_kept(
        self, tmp_path: Path, dp_size: int, steps: int, trained_per_rollout: int
    ) -> None:
        """With --dynamic-global-batch-steps the scheduler counts the samples the rollout side kept of each 20."""
        scheduler = MagicMock()
        with patch(
            "miles.backends.megatron_utils.model.get_parallel_state",
            return_value=types.SimpleNamespace(effective_dp=types.SimpleNamespace(size=dp_size)),
        ):
            _load_model_state_with(
                tmp_path=tmp_path,
                finetune=True,
                iteration=0,
                adapter_iteration=100,
                adapter_scheduler_restored=False,
                opt_param_scheduler=scheduler,
                lora_adapter_path=str(tmp_path / "adapter"),
                resume_from_ckpt=False,
                rollout_batch_size=5,
                n_samples_per_prompt=4,
                use_dynamic_global_batch_size=True,
                dynamic_global_batch_steps=steps,
            )
        scheduler.step.assert_called_once_with(increment=101 * trained_per_rollout)

    def test_an_adapter_from_a_run_started_at_a_later_rollout_steps_the_scheduler_past_its_trained_rollouts(
        self, tmp_path: Path
    ) -> None:
        """A torchtitan run from --start-rollout-id 5 saved iteration 6 after training rollouts 5 and 6 alone."""
        scheduler = MagicMock()
        _load_model_state_with(
            tmp_path=tmp_path,
            finetune=True,
            iteration=0,
            adapter_iteration=6,
            adapter_scheduler_restored=False,
            adapter_first_rollout=5,
            opt_param_scheduler=scheduler,
            lora_adapter_path=str(tmp_path / "adapter"),
            resume_from_ckpt=False,
            rollout_batch_size=5,
            n_samples_per_prompt=4,
        )
        scheduler.step.assert_called_once_with(increment=2 * 16)

    @pytest.mark.parametrize(
        "adapter_iteration, adapter_first_rollout, schedule_first_rollout",
        # a fresh adapter: the schedule starts at rollout 20; a source that trained rollouts 5 and 6: 18 = 20 - 2
        [(None, 0, 20), (6, 5, 18)],
    )
    def test_start_rollout_id_moves_the_rollout_a_save_counts_its_schedule_from(
        self, tmp_path: Path, adapter_iteration, adapter_first_rollout, schedule_first_rollout
    ) -> None:
        output = _load_model_state_with(
            tmp_path=tmp_path,
            finetune=True,
            iteration=0,
            adapter_iteration=adapter_iteration,
            adapter_first_rollout=adapter_first_rollout,
            lora_adapter_path=str(tmp_path / "adapter"),
            resume_from_ckpt=False,
            start_rollout_id=20,
        )
        assert output.schedule_first_rollout == schedule_first_rollout


class TestCheckpointSourceRequirement:
    def test_local_checkpoint_manager_allows_loading_without_disk_or_pretrained_path(self) -> None:
        """An in-memory checkpoint supplies a valid source even when no disk path was requested."""
        from miles.backends.megatron_utils.model import load_model_state

        args = make_trainer_config(load=None, pretrained_checkpoint=None, lora_rank=0)
        context = {"local_checkpoint_manager": object()}
        model = [_FakeModelChunk()]
        with ExitStack() as stack:
            load = stack.enter_context(
                patch("miles.backends.megatron_utils.model.load_checkpoint", return_value=(7, True))
            )
            _patch_initialize_side_effects(stack)
            result = load_model_state(
                args,
                model=model,
                optimizer=None,
                opt_param_scheduler=None,
                role="actor",
                checkpointing_context=context,
                resume_from_ckpt=True,
                adapter_no_load_optim=False,
            )

        assert (result.loaded_rollout_id, result.start_rollout_id) == (7, 8)
        assert load.call_args.kwargs["checkpointing_context"] is context
        assert load.call_args.kwargs["args"] is args
        load.assert_called_once()

    @pytest.mark.parametrize("context", [None, {}, {"unrelated": True}])
    def test_loading_without_any_checkpoint_source_is_rejected(self, context: dict | None) -> None:
        """An empty or unrelated checkpoint context cannot manufacture a valid model-loading source."""
        from miles.backends.megatron_utils.model import load_model_state

        args = make_trainer_config(load=None, pretrained_checkpoint=None, lora_rank=0)
        with patch("miles.backends.megatron_utils.model.load_checkpoint") as load:
            with pytest.raises(AssertionError):
                load_model_state(
                    args,
                    model=[_FakeModelChunk()],
                    optimizer=None,
                    opt_param_scheduler=None,
                    role="actor",
                    checkpointing_context=context,
                    resume_from_ckpt=False,
                    adapter_no_load_optim=False,
                )

        load.assert_not_called()
