import json
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from tests.fast.utils.checkpoint_service.upload.upload_fixtures import (
    FakeObjectStore,
    commit_local_step,
    make_uploader,
)

from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.checkpoint_service.manifest import commit_step
from miles.utils.checkpoint_service.plugin import prepare_args, resolve_load
from miles.utils.checkpoint_service.upload import download as checkpoint_download


def _request(load, *, critic_load=None, ckpt_step=None) -> LoadRequest:
    return LoadRequest(load=str(load), critic_load=critic_load, ckpt_step=ckpt_step)


def _commit(save, step, attempt):
    (save / f"step_{step:09d}" / attempt).mkdir(parents=True)
    commit_step(save, step=step, attempt=attempt, run_uuid="run", parts=["rollout", "actor"], files={})


class TestResolveLoad:
    def test_the_newest_committed_attempt_becomes_the_load_root(self, tmp_path):
        _commit(tmp_path, 3, "run-000")
        _commit(tmp_path, 7, "run-001")

        resolved = resolve_load(_request(tmp_path))

        assert resolved.load == str(tmp_path / "step_000000007" / "run-001")

    def test_ckpt_step_selects_that_committed_step(self, tmp_path):
        _commit(tmp_path, 3, "run-000")
        _commit(tmp_path, 7, "run-001")

        resolved = resolve_load(_request(tmp_path, ckpt_step=3))

        assert resolved.load == str(tmp_path / "step_000000003" / "run-000")
        assert resolved.ckpt_step == 3

    def test_a_critic_load_saved_with_attempts_follows_the_same_step(self, tmp_path):
        save, critic = tmp_path / "save", tmp_path / "save_critic"
        _commit(save, 5, "run-002")
        (critic / "step_000000005" / "run-002").mkdir(parents=True)

        resolved = resolve_load(_request(save, critic_load=str(critic)))

        assert resolved.critic_load == str(critic / "step_000000005" / "run-002")

    def test_a_critic_load_from_elsewhere_is_left_as_given(self, tmp_path):
        _commit(tmp_path / "save", 5, "run-002")

        resolved = resolve_load(_request(tmp_path / "save", critic_load=str(tmp_path / "hf_critic")))

        assert resolved.critic_load == str(tmp_path / "hf_critic")

    def test_a_critic_load_without_the_step_that_saved_a_critic_is_refused(self, tmp_path):
        """Loading the critic from elsewhere would pair the step's actor with another critic."""
        save = tmp_path / "save"
        (save / "step_000000005" / "run-002").mkdir(parents=True)
        files = {"save": [], "critic_save": [{"path": "iter_0000005/c.distcp", "size": 1}]}
        commit_step(save, step=5, attempt="run-002", run_uuid="run", parts=["rollout", "critic"], files=files)

        with pytest.raises(ValueError, match="has no step 5"):
            resolve_load(_request(save, critic_load=str(tmp_path / "hf_critic")))

    def test_a_load_without_manifests_is_left_as_given(self, tmp_path):
        (tmp_path / "iter_0000003").mkdir()

        resolved = resolve_load(_request(tmp_path))

        assert resolved.load == str(tmp_path)

    def test_an_uncommitted_ckpt_step_is_refused(self, tmp_path):
        _commit(tmp_path, 3, "run-000")

        with pytest.raises(ValueError, match="has no committed step 9"):
            resolve_load(_request(tmp_path, ckpt_step=9))

    def test_a_damaged_committed_step_is_refused(self, tmp_path):
        """A file deleted or truncated after commit must stop the resume, not load a half checkpoint."""
        attempt_dir = tmp_path / "step_000000003" / "run-000"
        (attempt_dir / "iter_0000003").mkdir(parents=True)
        (attempt_dir / "iter_0000003" / "shard.distcp").write_bytes(b"0123")
        files = {"save": [{"path": "iter_0000003/shard.distcp", "size": 4}]}
        commit_step(tmp_path, step=3, attempt="run-000", run_uuid="run", parts=["rollout", "actor"], files=files)
        (attempt_dir / "iter_0000003" / "shard.distcp").write_bytes(b"01")

        with pytest.raises(ValueError, match="1 files are missing or truncated"):
            resolve_load(_request(tmp_path))

    def test_a_critic_attempt_missing_under_its_step_is_damage(self, tmp_path):
        save, critic = tmp_path / "save", tmp_path / "save_critic"
        (save / "step_000000005" / "run-002").mkdir(parents=True)
        (critic / "step_000000005" / "run-other").mkdir(parents=True)
        files = {"save": [], "critic_save": [{"path": "iter_0000005/c.distcp", "size": 1}]}
        commit_step(save, step=5, attempt="run-002", run_uuid="run", parts=["rollout", "critic"], files=files)

        with pytest.raises(ValueError, match="under .*save_critic is damaged"):
            resolve_load(_request(save, critic_load=str(critic)))


def _validation_args(**overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "megatron_config": None,
            "train_backend": "fsdp",
            "save_retain_interval": None,
            "custom_megatron_post_save_hook_path": None,
            "lora_rank": 0,
            "lora_adapter_path": None,
            "save": "/ckpt/run",
            "critic_save": None,
            "save_upload_uri": None,
            "save_upload_max_lag_hours": None,
            "save_upload_allow_user_credentials": False,
            "save_upload_drain_timeout_s": 1800,
            "load": None,
            "critic_load": None,
            "load_download_dir": None,
            "load_download_range_concurrency": None,
            "deploy_component": "all",
            "cluster_backend": "ray",
            **overrides,
        }
    )


class TestPrepareArgs:
    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"megatron_config": "trainers.yaml"}, "does not support --megatron-config"),
            ({"train_backend": "megatron", "save_retain_interval": 10}, "--save-retain-interval"),
            ({"custom_megatron_post_save_hook_path": "hooks.upload"}, "--custom-megatron-post-save-hook-path"),
        ],
    )
    def test_runs_that_save_outside_an_attempt_are_refused(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            prepare_args(_validation_args(**overrides))


def test_the_plugin_flags_parse_and_point_the_load_at_the_newest_committed_step(tmp_path):
    """The plugin's own flags parse next to the core engine weights flags, and --load becomes the committed attempt."""
    save, hf_checkpoint = tmp_path / "save", tmp_path / "hf"
    hf_checkpoint.mkdir()
    (hf_checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "vocab_size": 128,
            }
        )
    )
    _commit(save, 3, "run-000")

    config = parse_fsdp_test_config(
        "--save",
        str(save),
        "--save-interval",
        "1",
        "--load",
        str(save),
        "--custom-checkpointer-path",
        "miles.utils.checkpoint_service.plugin.create_checkpointer",
        "--save-engine-weights-interval",
        "2",
        "--hf-checkpoint",
        str(hf_checkpoint),
        "--colocate",
    )

    assert config.save_engine_weights_interval == 2
    assert config.load == str(save / "step_000000003" / "run-000")


def test_load_download_range_concurrency_flag_parses_and_reaches_object_store(tmp_path, monkeypatch):
    """The CLI flag must wire through CheckpointServiceConfig into open_object_store during remote resume."""
    monkeypatch.delenv("MILES_CHECKPOINT_DOWNLOAD_S3_ACCELERATE", raising=False)
    source_save, download_dir = tmp_path / "src_save", tmp_path / "dl"
    store = FakeObjectStore()
    commit_local_step(source_save, 3)
    uploader, _ = make_uploader(source_save, store, keep_every=1)
    uploader.start()
    assert uploader.drain(timeout_s=10)

    opened_concurrencies = []

    def fake_open(uri, *, retrier, download_range_concurrency=None, s3_use_accelerate=False):
        opened_concurrencies.append(download_range_concurrency)
        return store

    monkeypatch.setattr(checkpoint_download, "open_object_store", fake_open)

    config = parse_fsdp_test_config(
        "--load",
        "s3://bucket/run",
        "--load-download-dir",
        str(download_dir),
        "--load-download-range-concurrency",
        "128",
        "--custom-checkpointer-path",
        "miles.utils.checkpoint_service.plugin.create_checkpointer",
        "--colocate",
    )

    assert opened_concurrencies == [128]
    assert config.custom_checkpointer_path.config.load_download_range_concurrency == 128
    assert config.load == str(download_dir / "step_000000003" / "save")


class TestUploadArgs:
    @pytest.mark.parametrize(
        "overrides, flag",
        [({"save": "s3://bucket/run"}, "--save"), ({"critic_save": "gs://bucket/run_critic"}, "--critic-save")],
    )
    def test_a_remote_save_dir_points_to_the_upload_uri(self, overrides, flag):
        with pytest.raises(ValueError, match=f"{flag} .* is remote.*--save-upload-uri"):
            prepare_args(_validation_args(**overrides))

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"save_upload_max_lag_hours": 1}, "need --save-upload-uri"),
            ({"save_upload_allow_user_credentials": True}, "need --save-upload-uri"),
            ({"save_upload_uri": "s3://bucket/run", "save": None}, "set --save"),
            ({"save_upload_uri": "s3://bucket/run", "save_upload_max_lag_hours": 0}, "must be positive"),
            ({"save_upload_uri": "s3://bucket/run", "save_upload_drain_timeout_s": -1}, "must be >= 0"),
            ({"save_upload_uri": "s3://bucket/run", "lora_rank": 8}, "does not upload LoRA checkpoints"),
        ],
    )
    def test_upload_flags_are_checked_before_the_run_starts(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            prepare_args(_validation_args(**overrides))

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"cluster_backend": "kubernetes"}, "Kubernetes launcher"),
            ({"deploy_component": "trainer"}, "splits the run into deployments"),
        ],
    )
    def test_a_remote_load_that_each_process_would_download_again_is_refused(self, overrides, message):
        """The launcher, or every split deployment, would download the step where no trainer reads it."""
        with pytest.raises(ValueError, match=message):
            prepare_args(_validation_args(load="s3://bucket/run", load_download_dir="/tmp/dl", **overrides))
