# NOTE: You MUST read tests/e2e/ft/README.md as source-of-truth and documentations
# WARNING: Do NOT relax any assert logic in this file. All assertions must remain strict.


from tests.e2e.ft.conftest_ft.app import BASELINE_SIDE, TARGET_SIDE, create_comparison_app_and_run_ci
from tests.e2e.ft.conftest_ft.execution import get_common_train_args, get_ft_args, get_train_env_vars_arg
from tests.e2e.ft.conftest_ft.modes import FTTestMode

from miles.utils.external_utils.command_utils.base_backend import ExecuteTrainConfig
from miles.utils.test_utils.comparisons.dumps import (
    INPUT_TENSORS_ALLOW_FAILED_PATTERN,
    INPUT_TENSORS_SKIP_PATTERN,
    compare_dumps,
)
from miles.utils.test_utils.comparisons.metrics import compare_metrics

NUM_STEPS: int = 2


def _build_baseline_args(
    mode: FTTestMode, dump_dir: str, enable_dumper: bool = True, config: ExecuteTrainConfig | None = None
) -> str:
    return (
        get_common_train_args(mode, dump_dir=dump_dir, num_steps=NUM_STEPS, enable_dumper=enable_dumper)
        # The target's get_ft_args enables witness, which under the delayed split keeps every row in training
        # (_sample_without_loss_has_no_gradient); without it the baseline leaves the zero-advantage rows out,
        # repacks the rest, and its grads drift from the target's past the tolerance on starved experts
        + "--enable-witness "
        + get_train_env_vars_arg(mode, deterministic=False)
        + _get_live_rollout_args(mode)
    )


def _build_target_args(
    mode: FTTestMode, dump_dir: str, enable_dumper: bool = True, config: ExecuteTrainConfig | None = None
) -> str:
    return (
        get_common_train_args(mode, dump_dir=dump_dir, num_steps=NUM_STEPS, enable_dumper=enable_dumper)
        + get_ft_args(mode)
        + get_train_env_vars_arg(mode, deterministic=False)
        + _get_live_rollout_args(mode)
    )


def _get_live_rollout_args(mode: FTTestMode) -> str:
    if not mode.has_real_rollout:
        return ""
    return "--debug-deterministic-collective --clip-grad 10.0 "


def _compare(dump_dir: str, mode: FTTestMode) -> None:
    compare_metrics(
        baseline_dir=f"{dump_dir}/{BASELINE_SIDE}",
        target_dir=f"{dump_dir}/{TARGET_SIDE}",
        rtol=1e-2,
        atol=1e-8,
        key_prefixes=["train/"],
        exclude_keys=[],
    )

    # Match by parallel identity (pp_rank, tp_rank, cp_rank, ep_rank) instead of global
    # rank, since baseline and target have different world sizes and DP layouts.
    compare_dumps(
        baseline_dir=f"{dump_dir}/{BASELINE_SIDE}",
        target_dir=f"{dump_dir}/{TARGET_SIDE}",
        diff_thresholds=[(".*", "rel <= 0.0085")],
        allow_skipped_pattern=INPUT_TENSORS_SKIP_PATTERN,
        allow_failed_pattern=INPUT_TENSORS_ALLOW_FAILED_PATTERN,
        grouping_skip_keys=["rank", "dp", "edp"],
    )
    print("No-failure comparison test PASSED")


TEST_NAME: str = "trainer_no_failure"
PHASES: list[str] = []


app, run_ci = create_comparison_app_and_run_ci(
    test_name=TEST_NAME,
    build_baseline_args=_build_baseline_args,
    build_target_args=_build_target_args,
    compare_fn=_compare,
    phases=PHASES,
)

if __name__ == "__main__":
    app()
