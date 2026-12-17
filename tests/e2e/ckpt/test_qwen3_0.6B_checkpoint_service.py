import importlib.util
import os
from pathlib import Path
from types import ModuleType

from tests.ci.ci_register import register_cuda_ci

from miles.utils.checkpoint_service.manifest import (
    committed_steps,
    compute_attempt_dir,
    find_damaged_files,
    read_manifest,
)

register_cuda_ci(
    est_time=1000, suite="stage-c-2-gpu-h200", labels=["ckpt"], hardware=["hopper", "blackwell"], num_gpus=2
)

CHECKPOINTER_ARGS = "--custom-checkpointer-path miles.utils.checkpoint_service.plugin.create_checkpointer "


def _load_base_test() -> ModuleType:
    path = Path(__file__).with_name("test_qwen3_0.6B_ckpt.py")
    spec = importlib.util.spec_from_file_location("qwen3_ckpt_base_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_committed_layout(base: ModuleType, expected_steps: list[int]) -> None:
    """Each kept step has a manifest whose files are all on disk, nothing else is left under step_*, and the legacy
    tracker and iter_* / rollout/N links name only the kept steps."""
    root = Path(base.SAVE_DIR)
    assert committed_steps(root) == expected_steps, f"committed {committed_steps(root)}, expected {expected_steps}"
    step_dirs = sorted(p.name for p in root.glob("step_*") if p.is_dir())
    assert step_dirs == [f"step_{step:09d}" for step in expected_steps], f"step directories {step_dirs}"
    for step in expected_steps:
        manifest = read_manifest(root, step)
        assert {"actor", "rollout"} <= set(manifest["parts"]), f"step {step} parts {manifest['parts']}"
        assert list(manifest["files"]) == ["save"], f"step {step} part roots {list(manifest['files'])}"
        damaged = find_damaged_files(root, step=step, attempt=manifest["attempt"], files=manifest["files"]["save"])
        assert not damaged, f"step {step} files missing or resized: {damaged}"
        attempt_dir = compute_attempt_dir(root, step=step, attempt=manifest["attempt"])
        for link in (root / f"iter_{step:07d}", root / "rollout" / str(step)):
            assert link.is_symlink() and attempt_dir in link.resolve().parents, f"{link} is not in {attempt_dir}"
    assert sorted(p.name for p in root.glob("iter_*")) == [f"iter_{step:07d}" for step in expected_steps]
    assert base._get_latest_checkpointed_iteration() == expected_steps[-1]


if __name__ == "__main__":
    base = _load_base_test()
    base.prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    base.execute("save", checkpointer_args=CHECKPOINTER_ARGS)
    _assert_committed_layout(base, [0, 1])
    base.execute("load", ckpt_step=base._get_latest_checkpointed_iteration(), checkpointer_args=CHECKPOINTER_ARGS)
    # a --save never takes a second run over its committed steps
    base.command_utils.default_config().create_backend().exec_command_cpu(f"rm -rf {base.SAVE_DIR}")
    base.execute(
        "async_save",
        checkpointer_args=f"{CHECKPOINTER_ARGS} --keep-recent-checkpoints 1 --keep-checkpoint-every 1000 ",
    )
    # --keep-recent-checkpoints 1: step 0 is deleted once step 1 commits
    _assert_committed_layout(base, [1])
    base.execute("load", ckpt_step=base._get_latest_checkpointed_iteration(), checkpointer_args=CHECKPOINTER_ARGS)
