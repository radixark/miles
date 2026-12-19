import os

import pytest
from tests.fast.fixtures.hook_consumer_fixtures import _hook
from tests.fast.ray.rollout.conftest import make_rollout_config

from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.utils import object_store
from miles.utils.function_registry import function_registry
from miles.utils.media_refs import SHARED_MEDIA_DIR_ENV_VAR


class _SourceBuilt(Exception):
    pass


async def test_executor_init_exports_the_media_dir_before_any_agent_runs(monkeypatch, tmp_path):
    """Agent processes the executor starts inherit its environment, so init writes the run's media directory there."""
    monkeypatch.setenv(SHARED_MEDIA_DIR_ENV_VAR, "stale")
    hook = _hook()
    args = make_rollout_config(
        debug_train_only=True,
        data_source_path=hook,
        object_store_backend="ray",
        use_wandb=False,
        use_mlflow=False,
        shared_media_dir=str(tmp_path),
    )
    monkeypatch.setattr(object_store, "_INSTANCE", None)
    executor = RolloutExecutor(
        args=args, router_providers=[], session_server_provider=None, inference_controller_provider=object()
    )
    seen = {}

    def source(view) -> None:
        seen[SHARED_MEDIA_DIR_ENV_VAR] = os.environ[SHARED_MEDIA_DIR_ENV_VAR]
        raise _SourceBuilt

    with function_registry.temporary(hook.path, source), pytest.raises(_SourceBuilt):
        await executor.init()

    assert seen[SHARED_MEDIA_DIR_ENV_VAR] == str(tmp_path)
