import pytest

from miles.utils.external_utils.command_utils.base_backend import ExecuteTrainConfig, ExecuteTrainRequest
from miles.utils.external_utils.command_utils.common import train_env_vars
from miles.utils.tracking_utils.ci_history import RECORD_DIR_ENV

REQUEST = ExecuteTrainRequest(
    train_args="",
    num_gpus_per_node=1,
    megatron_model_type=None,
    train_script="/repo/train.py",
    train_backend_fsdp=False,
    extra_env_vars={},
    megatron_path="/repo/megatron",
    before_ray_job_submit=None,
    prepare_cmd={},
    extra_manifests=[],
)


class TestCiGateRecordDirectory:
    def test_the_record_directory_reaches_the_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A Kubernetes run's pods see only this env, and without the directory they record no metrics to gate."""
        monkeypatch.setenv(RECORD_DIR_ENV, "/shared/miles-ci-gate-abc/attempt-0")

        environment = train_env_vars(REQUEST, {}, config=ExecuteTrainConfig(run_id="explicit"))

        assert environment[RECORD_DIR_ENV] == "/shared/miles-ci-gate-abc/attempt-0"

    def test_a_run_outside_ci_gets_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Its presence turns metric capture on, so a run the harness did not start must not carry it."""
        monkeypatch.delenv(RECORD_DIR_ENV, raising=False)

        environment = train_env_vars(REQUEST, {}, config=ExecuteTrainConfig(run_id="explicit"))

        assert RECORD_DIR_ENV not in environment
