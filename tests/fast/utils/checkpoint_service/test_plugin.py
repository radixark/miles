import json
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.checkpoint_service.manifest import commit_step
from miles.utils.checkpoint_service.plugin import prepare_args, resolve_load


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
            "save_engine_weights_interval": None,
            "save_interval": 2,
            "update_weights_interval": 1,
            "hf_checkpoint": None,
            "lora_rank": 0,
            "lora_adapter_path": None,
            "debug_train_only": False,
            "save": "/ckpt/run",
            "critic_save": None,
            "save_upload_uri": None,
            "save_upload_max_lag_hours": None,
            "save_upload_allow_user_credentials": False,
            "save_upload_drain_timeout_s": 1800,
            "load": None,
            "critic_load": None,
            "load_download_dir": None,
            "deploy_component": "all",
            "cluster_backend": "ray",
            "load_debug_rollout_data": None,
            "debug_rollout_only": False,
            "debug_skip_weight_update": False,
            "colocate": True,
            "update_weight_transfer_mode": "broadcast",
            "megatron_to_hf_mode": "raw",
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

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"save_engine_weights_interval": 0}, "must be positive"),
            ({"save_engine_weights_interval": 3}, "multiple of --save-interval"),
            (
                {"save_engine_weights_interval": 2, "update_weights_interval": 4},
                "multiple of --update-weights-interval",
            ),
        ],
    )
    def test_an_engine_weights_interval_off_the_save_and_update_cadence_is_refused(self, tmp_path, overrides, message):
        """An export step that is not a saved step, or has no weight update, would never be written."""
        with pytest.raises(ValueError, match=message):
            prepare_args(_validation_args(hf_checkpoint=str(tmp_path), **overrides))

    @pytest.mark.parametrize("hf_checkpoint", [None, "Qwen/Qwen3-4B"])
    def test_an_engine_weights_export_needs_a_local_hf_checkpoint(self, hf_checkpoint):
        """The export copies its config and tokenizer next to the weights so an engine can start from it."""
        with pytest.raises(ValueError, match="must be a local directory"):
            prepare_args(_validation_args(save_engine_weights_interval=2, hf_checkpoint=hf_checkpoint))

    @pytest.mark.parametrize(
        "overrides, flag",
        [
            ({"debug_train_only": True}, "--debug-train-only"),
            ({"load_debug_rollout_data": "rollout_{}.pt"}, "--load-debug-rollout-data"),
            ({"debug_rollout_only": True}, "--debug-rollout-only"),
            ({"debug_skip_weight_update": True}, "--debug-skip-weight-update"),
        ],
    )
    def test_an_engine_weights_export_is_refused_without_weight_updates(self, tmp_path, overrides, flag):
        """Without a weight update the export of a step would never be written, and its commit would wait forever."""
        with pytest.raises(ValueError, match=flag):
            prepare_args(_validation_args(save_engine_weights_interval=2, hf_checkpoint=str(tmp_path), **overrides))

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"colocate": False}, "non-colocated 'broadcast'"),
            ({"colocate": False, "update_weight_transfer_mode": "p2p"}, "non-colocated 'p2p'"),
            ({"colocate": False, "train_backend": "megatron"}, "non-colocated 'broadcast'"),
            ({"train_backend": "torchtitan", "update_weight_transfer_mode": "ici"}, "drops experts"),
        ],
    )
    def test_an_engine_weights_export_the_weight_update_cannot_produce_is_refused(self, tmp_path, overrides, message):
        """Each export would fail at runtime: a long run would commit every step without engine weights."""
        with pytest.raises(ValueError, match=message):
            prepare_args(_validation_args(save_engine_weights_interval=2, hf_checkpoint=str(tmp_path), **overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"colocate": False, "train_backend": "megatron", "megatron_to_hf_mode": "bridge"},
            {"colocate": False, "train_backend": "fsdp", "update_weight_transfer_mode": "ici"},
        ],
    )
    def test_a_full_gather_without_colocation_passes(self, tmp_path, overrides):
        prepare_args(_validation_args(save_engine_weights_interval=2, hf_checkpoint=str(tmp_path), **overrides))

    def test_a_supported_run_passes(self, tmp_path):
        prepare_args(_validation_args(save_engine_weights_interval=2, hf_checkpoint=str(tmp_path)))


def test_the_plugin_flags_parse_and_point_the_load_at_the_newest_committed_step(tmp_path):
    """The engine weights interval must reach the plugin's config, and --load the committed attempt."""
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

    assert config.custom_checkpointer_path.config.save_engine_weights_interval == 2
    assert config.load == str(save / "step_000000003" / "run-000")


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
