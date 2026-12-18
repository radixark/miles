import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tests.fast.backends.training_utils.checkpoint.adapter.test_adapter_dir import RUN, TARGETS, FakeMembers
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config, parse_megatron_test_config
from tests.fast.utils.checkpoint_service.upload.upload_fixtures import (
    FakeObjectStore,
    commit_local_step,
    make_uploader,
)

from miles.backends.training_utils.checkpoint.adapter.adapter_dir import (
    load_adapter_source,
    read_training_state,
    save_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.commit import commit_adapter_dir
from miles.ray.placement_group import _resumed_checkpoint_root
from miles.utils.args.checkpointer_args import prepare_checkpointer_args
from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.args.trainer_utils import compute_trainer_ckpt_load_config
from miles.utils.checkpoint_service.manifest import commit_step, compute_attempt_dir, list_attempt_files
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
            "megatron_to_hf_mode": "raw",
            "advantage_estimator": "grpo",
            "save_retain_interval": None,
            "custom_megatron_post_save_hook_path": None,
            "lora_rank": 0,
            "hf_checkpoint": None,
            "ref_load": None,
            "lora_adapter_path": None,
            "resolved_adapter_step": None,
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
    source_save, download_dir = tmp_path / "src_save", tmp_path / "dl"
    store = FakeObjectStore()
    commit_local_step(source_save, 3)
    uploader, _ = make_uploader(source_save, store, keep_every=1)
    uploader.start()
    assert uploader.drain(timeout_s=10)

    opened_concurrencies = []

    def fake_open(uri, *, retrier, download_range_concurrency=None):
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


def _commit_adapter(save, step, *, critic_save=None, snapshot=b"rollout", backend="megatron"):
    attempt = compute_attempt_dir(save, step=step, attempt="run-0")
    iteration = attempt / f"iter_{step:07d}"
    state = {"iteration": step, "first_rollout": 0}
    if backend == "torchtitan":
        state.update(step=step + 1, steps_per_rollout=1, lr_scheduler={"last_epoch": step + 1})
    else:
        state.update(weight_version=step + 1, opt_param_scheduler={"num_steps": 9})
    written = save_adapter_dir(iteration, "adapter", FakeMembers(), 0, RUN, tenant_digest=None, training_state=state)
    commit_adapter_dir(iteration, "adapter", written, overwrite=True)
    rollout = attempt / "rollout" / str(step) / "executor"
    rollout.mkdir(parents=True)
    (rollout / "state.pt").write_bytes(snapshot)
    _commit_training_step(save, step, critic_save)
    return iteration / "adapter", state


def _commit_training_step(save, step, critic_save):
    parts = ["actor", "rollout"]
    files = {"save": list_attempt_files(save, step=step, attempt="run-0")}
    if critic_save is not None:
        critic = compute_attempt_dir(critic_save, step=step, attempt="run-0") / f"iter_{step:07d}"
        critic.mkdir(parents=True)
        (critic / "critic.distcp").write_bytes(f"critic {step}".encode())
        parts.append("critic")
        files["critic_save"] = list_attempt_files(critic_save, step=step, attempt="run-0")
    commit_step(save, step=step, attempt="run-0", run_uuid="run", parts=parts, files=files)


@pytest.mark.parametrize("source", ["local", "s3_adapter", "s3_base"])
def test_ppo_critic_follows_the_adapter_instead_of_the_frozen_base(tmp_path, monkeypatch, source):
    base, save, critic = tmp_path / "base", tmp_path / "save", tmp_path / "critic"
    base_attempt = compute_attempt_dir(base, step=9, attempt="run-0")
    (base_attempt / "iter_0000009").mkdir(parents=True)
    (base_attempt / "iter_0000009/model.distcp").write_bytes(b"base")
    base_critic = tmp_path / "base_critic"
    _commit_training_step(base, 9, base_critic)
    adapter, _ = _commit_adapter(save, 3, critic_save=critic)
    expected_critic = compute_attempt_dir(critic, step=3, attempt="run-0")
    cache = tmp_path / "cache"
    if source != "local":
        root, paired = (save, critic) if source == "s3_adapter" else (base, base_critic)
        store = FakeObjectStore()
        uploader, _ = make_uploader(root, store, part_roots={"save": str(root), "critic_save": str(paired)})
        uploader.start()
        assert uploader.drain(timeout_s=10)
        monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: store)
    if source == "s3_base":
        base_attempt = cache / "step_000000009/save"

    args = _validation_args(
        train_backend="megatron",
        advantage_estimator="ppo",
        custom_checkpointer_path="miles.utils.checkpoint_service.plugin.create_checkpointer",
        lora_rank=2,
        load="s3://bucket/base" if source == "s3_base" else str(base),
        lora_adapter_path="s3://bucket/run" if source == "s3_adapter" else str(save),
        critic_load=None if source == "s3_adapter" else str(critic),
        load_download_dir=None if source == "local" else str(cache),
        save_upload_uri="s3://bucket/run",
        ckpt_step=3,
    )
    prepare_checkpointer_args(args)

    if source == "s3_adapter":
        [step_dir] = (cache / "adapters").glob("*/step_000000003")
        adapter = step_dir / "save/iter_0000003/adapter"
        expected_critic = step_dir / "critic_save"
    assert args.load == str(base_attempt)
    assert args.lora_adapter_path == str(adapter)
    assert args.resolved_adapter_step == 3 and args.ckpt_step is None
    assert args.critic_load == str(expected_critic)
    assert (expected_critic / "iter_0000003/critic.distcp").read_bytes() == b"critic 3"


@pytest.mark.parametrize(
    ("actor_output", "critic_output", "allowed"),
    [
        ("new", "old_critic", False),
        ("old_critic", "new_critic", False),
        ("new", "old", False),
        ("old", "old_critic", True),
        ("new", "new_critic", True),
    ],
)
def test_ppo_adapter_fork_does_not_clean_up_the_original_run(tmp_path, actor_output, critic_output, allowed):
    run, critic = tmp_path / "old", tmp_path / "old_critic"
    _commit_adapter(run, 3, critic_save=critic)
    alias = tmp_path / "outputs"
    alias.symlink_to(tmp_path)
    args = _validation_args(
        train_backend="megatron",
        advantage_estimator="ppo",
        lora_adapter_path=str(run),
        critic_load=str(critic),
        save=str(alias / actor_output),
        critic_save=str(alias / critic_output),
    )
    if allowed:
        prepare_args(args)
        assert args.critic_load == str(compute_attempt_dir(critic, step=3, attempt="run-0"))
    else:
        with pytest.raises(ValueError, match="original.*attempt"):
            prepare_args(args)


@pytest.mark.parametrize("remote", [False, True])
def test_ppo_cannot_resume_an_adapter_without_a_paired_critic(tmp_path, monkeypatch, remote):
    save = tmp_path / "run"
    _commit_adapter(save, 3)
    args = _validation_args(train_backend="megatron", advantage_estimator="ppo", lora_adapter_path=str(save))
    if remote:
        store = FakeObjectStore()
        uploader, _ = make_uploader(save, store)
        uploader.start()
        assert uploader.drain(timeout_s=10)
        monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: store)
        args.lora_adapter_path = "s3://bucket/run"
        args.load_download_dir = str(tmp_path / "download")
    else:
        # The same step number in an unrelated run does not imply the same attempt.
        critic = tmp_path / "critic"
        commit_local_step(critic, 3, attempt="different")
        args.critic_load = str(critic)

    with pytest.raises(ValueError, match="no paired critic"):
        prepare_args(args)


def test_an_adapter_without_a_critic_leaves_an_unrelated_load_alone(tmp_path):
    save, critic = tmp_path / "run", tmp_path / "critic"
    _commit_adapter(save, 3)
    commit_local_step(critic, 3, attempt="different")
    args = _validation_args(lora_adapter_path=str(save), critic_load=str(critic))
    prepare_args(args)
    assert args.critic_load == str(critic)


def test_local_ppo_adapter_requires_the_critic_root_that_was_saved_separately(tmp_path):
    save = tmp_path / "save"
    _commit_adapter(save, 3, critic_save=tmp_path / "critic")
    with pytest.raises(ValueError, match="--critic-load"):
        prepare_args(
            _validation_args(train_backend="megatron", advantage_estimator="ppo", lora_adapter_path=str(save))
        )


def test_local_adapter_still_verifies_its_own_critic(tmp_path):
    save, critic = tmp_path / "save", tmp_path / "critic"
    _commit_adapter(save, 3, critic_save=critic)
    (critic / "step_000000003/run-0/iter_0000003/critic.distcp").unlink()
    with pytest.raises(ValueError, match="under .*critic is damaged"):
        prepare_args(_validation_args(lora_adapter_path=str(save), critic_load=str(critic)))


@pytest.mark.parametrize("backend", ["megatron", "torchtitan"])
@pytest.mark.parametrize("uri", ["s3://bucket/run", "gs://bucket/run"])
def test_lora_upload_restores_adapter_optimizer_and_rollout_without_replacing_the_base(
    tmp_path, monkeypatch, uri, backend
):
    save = tmp_path / "save"
    prepare_args(_validation_args(train_backend=backend, lora_rank=2, save=str(save), save_upload_uri=uri))
    adapter, state = _commit_adapter(save, 0, backend=backend)
    store = FakeObjectStore()
    uploader, _ = make_uploader(save, store)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    assert adapter.is_symlink()
    assert not any("/.adapter." in key for key in store.objects)
    monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: store)
    args = _validation_args(
        train_backend=backend,
        lora_rank=2,
        load="/base",
        lora_adapter_path=uri,
        save_upload_uri=uri + "/",
        load_download_dir=str(tmp_path / "dl"),
        **({"ckpt_step": 0} if backend == "megatron" else {}),
        debug_disable_optimizer=False,
    )
    prepare_args(args)

    assert args.load == "/base" and args.ckpt_step is None
    restored = Path(args.lora_adapter_path)
    [step_dir] = (tmp_path / "dl/adapters").glob("*/step_000000000")
    assert restored == step_dir / "save/iter_0000000/adapter"
    assert not restored.is_symlink() and read_training_state(restored) == state
    rollout_root = Path(_resumed_checkpoint_root(args, 0))
    assert (rollout_root / "rollout/0/executor/state.pt").read_bytes() == b"rollout"
    members = FakeMembers()
    load_adapter_source(restored, members, 0, RUN, TARGETS, load_optimizer=True)
    expected = members.export_adapter_state(0)
    assert members.imported.step == expected.step
    for suffix, tensors in expected.tensors_by_suffix().items():
        actual = members.imported.tensors_by_suffix()[suffix]
        assert all(torch.equal(a, b) for a, b in zip(actual, tensors, strict=True))


def test_local_adapter_selection_verifies_the_committed_attempt_without_legacy_links(tmp_path):
    adapter, _ = _commit_adapter(tmp_path, 3)
    latest, _ = _commit_adapter(tmp_path, 7)
    args = _validation_args(lora_adapter_path=str(tmp_path), load="/base", ckpt_step=3)
    prepare_args(args)
    assert args.lora_adapter_path == str(adapter) and args.ckpt_step is None
    args = _validation_args(lora_adapter_path=str(tmp_path))
    prepare_args(args)
    assert args.lora_adapter_path == str(latest)
    with pytest.raises(ValueError, match="--lora-adapter-path"):
        resolve_load(_request(tmp_path))
    (latest / "training_state.json").unlink()
    with pytest.raises(ValueError, match="missing or truncated"):
        prepare_args(_validation_args(lora_adapter_path=str(tmp_path)))


def test_a_lost_adapter_link_cannot_turn_an_adapter_into_a_base(tmp_path):
    adapter, _ = _commit_adapter(tmp_path, 1)
    adapter.unlink()
    with pytest.raises(ValueError, match="--lora-adapter-path"):
        resolve_load(_request(tmp_path))


def test_a_retargeted_adapter_cannot_upload_or_resume_uncommitted_files(tmp_path):
    adapter, _ = _commit_adapter(tmp_path, 1)
    adapter.unlink()
    adapter.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="did not write"):
        prepare_args(_validation_args(lora_adapter_path=str(tmp_path)))
    store = FakeObjectStore()
    uploader, _ = make_uploader(tmp_path, store)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    assert not store.objects


def test_a_direct_adapter_path_leaves_the_base_step_alone(tmp_path):
    args = _validation_args(lora_adapter_path=str(tmp_path), load="/base", ckpt_step=4)
    prepare_args(args)
    assert args.lora_adapter_path == str(tmp_path) and args.ckpt_step == 4


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"load": "s3://bucket/base"}, "local base model"),
        ({"cluster_backend": "kubernetes"}, "Kubernetes launcher"),
        ({"deploy_component": "trainer"}, "splits the run"),
        ({}, "--load-download-dir"),
    ],
)
def test_unsupported_remote_adapter_loads_fail_before_download(overrides, message):
    with pytest.raises(ValueError, match=message):
        prepare_args(_validation_args(lora_adapter_path="s3://bucket/run", **overrides))


def _megatron_lora_flags(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 1,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": 128,
                "rms_norm_eps": 1e-5,
            }
        )
    )
    return [
        "--custom-checkpointer-path",
        "miles.utils.checkpoint_service.plugin.create_checkpointer",
        "--kl-coef",
        "0",
        "--hf-checkpoint",
        str(tmp_path),
        "--ffn-hidden-size",
        "256",
        "--untie-embeddings-and-output-weights",
        "--lora-rank",
        "2",
        "--target-modules",
        "q_proj",
        "--lora-type",
        "canonical_lora",
        "--use-distributed-optimizer",
        "--megatron-to-hf-mode",
        "raw",
        "--colocate",
        "--save",
        str(tmp_path / "run") + "/",
        "--save-interval",
        "1",
    ]


@pytest.mark.parametrize("direct", [False, True])
def test_megatron_launcher_resumes_an_adapter_with_the_output_as_load(tmp_path, direct):
    run, base = tmp_path / "run", tmp_path / "base"
    adapter, _ = _commit_adapter(run, 3)
    (base / "iter_0000009").mkdir(parents=True)
    (base / "latest_checkpointed_iteration.txt").write_text("9")
    flags = [*_megatron_lora_flags(tmp_path), "--load", str(run), "--ref-load", str(base)]
    cfg = parse_megatron_test_config(*flags, "--lora-adapter-path", str(adapter if direct else run))
    actor = compute_trainer_ckpt_load_config(cfg, cfg.raw_megatron.trainers[0])
    assert actor.load == str(base) and actor.finetune and not actor.adapter_no_load_optim
    assert cfg.lora_adapter_path == str(adapter)
    assert _resumed_checkpoint_root(cfg, 3) == str(adapter.parent.parent)


@pytest.mark.parametrize("source", ["bridge", "torchtitan", "fork"])
@pytest.mark.parametrize("direct", [False, True])
def test_adapter_only_load_keeps_the_backend_base_fallback(tmp_path, source, direct):
    run = tmp_path / "run"
    adapter, _ = _commit_adapter(run, 3)
    args = _validation_args(
        train_backend="torchtitan" if source == "torchtitan" else "megatron",
        megatron_to_hf_mode="bridge" if source == "bridge" else "raw",
        custom_checkpointer_path="miles.utils.checkpoint_service.plugin.create_checkpointer",
        load=str(run),
        save=str(tmp_path / "new" if source == "fork" else run),
        hf_checkpoint=str(tmp_path / "hf"),
        ref_load=str(tmp_path / "reference") if source == "fork" else None,
        lora_adapter_path=str(adapter if direct else run),
    )
    prepare_checkpointer_args(args)
    assert args.load is None and args.lora_adapter_path == str(adapter)
    assert args.resolved_adapter_step == (None if direct else 3)


@pytest.mark.parametrize("adapter_selected", [False, True])
def test_megatron_output_load_requires_an_explicit_adapter_and_an_adapter_only_run(tmp_path, adapter_selected):
    run = tmp_path / "run"
    if adapter_selected:
        commit_local_step(run, 1, {"iter_0000001/model.distcp": b"base", "latest_checkpointed_iteration.txt": b"1"})
    else:
        _commit_adapter(run, 3)
    args = _validation_args(
        train_backend="megatron",
        save=str(run),
        load=str(run),
        ref_load=str(tmp_path / "reference"),
        lora_rank=2,
        lora_adapter_path="/other/adapter" if adapter_selected else None,
    )
    with pytest.raises(ValueError, match="--save.*frozen base"):
        prepare_args(args)


def test_ppo_checks_the_default_critic_save_before_loading_the_base(tmp_path):
    base = tmp_path / "run_critic"
    commit_local_step(base, 1, {"iter_0000001/model.distcp": b"base", "latest_checkpointed_iteration.txt": b"1"})
    flags = [*_megatron_lora_flags(tmp_path), "--advantage-estimator", "ppo", "--load", str(base)]
    with pytest.raises(ValueError, match="--critic-save.*frozen base"):
        parse_megatron_test_config(*flags)
    other = str(tmp_path / "other")
    assert parse_megatron_test_config(*flags, "--critic-save", other).critic_save == other


@pytest.mark.parametrize("flag", ["save", "critic_save"])
@pytest.mark.parametrize("source", ["load", "ref_load", "hf_checkpoint"])
@pytest.mark.parametrize("attempt", [False, True])
def test_adapter_retention_cannot_prune_a_local_base_service_root(tmp_path, flag, source, attempt):
    base, run = tmp_path / "base", tmp_path / "run"
    commit_local_step(base, 1)
    _commit_adapter(run, 3)
    alias = tmp_path / "alias"
    alias.symlink_to(base)
    frozen = compute_attempt_dir(base, step=1, attempt="run-0") if attempt else base
    args = _validation_args(lora_adapter_path=str(run), **{source: str(frozen), flag: str(alias)})
    with pytest.raises(ValueError, match="frozen base"):
        prepare_args(args)


@pytest.mark.parametrize("scheme", ["s3", "gs"])
@pytest.mark.parametrize("adapter", [None, "/local/adapter"])
def test_lora_upload_cannot_prune_the_remote_frozen_base(tmp_path, monkeypatch, scheme, adapter):
    monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: pytest.fail("opened store"))
    args = _validation_args(
        load=f"{scheme}://bucket/base",
        load_download_dir=str(tmp_path / "download"),
        lora_rank=2,
        lora_adapter_path=adapter,
        save_upload_uri=f"{scheme}://bucket//base/",
    )
    with pytest.raises(ValueError, match="--save-upload-uri.*frozen base"):
        prepare_args(args)


def test_two_remote_adapters_at_the_same_step_keep_their_own_downloads(tmp_path, monkeypatch):
    def download(run):
        save = tmp_path / run
        _commit_adapter(save, 3, snapshot=run.encode())
        store = FakeObjectStore()
        uploader, _ = make_uploader(save, store)
        uploader.start()
        assert uploader.drain(timeout_s=10)
        monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: store)
        args = _validation_args(lora_adapter_path=f"s3://bucket/{run}", load_download_dir=str(tmp_path / "dl"))
        prepare_args(args)
        return Path(args.lora_adapter_path)

    first = download("first")
    second = download("second")
    assert (first.parent.parent / "rollout/3/executor/state.pt").read_bytes() == b"first"
    assert (second.parent.parent / "rollout/3/executor/state.pt").read_bytes() == b"second"


def test_downloading_an_adapter_preserves_a_cached_base_at_the_same_step(tmp_path, monkeypatch):
    cache = tmp_path / "dl"
    base = cache / "step_000000000/save"
    base.mkdir(parents=True)
    weights = base / "model.distcp"
    weights.write_bytes(b"frozen")
    (base.parent / "remote_manifest.json").write_text("{}")
    save = tmp_path / "run"
    _commit_adapter(save, 0)
    store = FakeObjectStore()
    uploader, _ = make_uploader(save, store)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: store)
    args = _validation_args(load=str(base), lora_adapter_path="s3://bucket/run", load_download_dir=str(cache))
    prepare_args(args)
    assert weights.read_bytes() == b"frozen"
    assert read_training_state(Path(args.lora_adapter_path))["iteration"] == 0


@pytest.mark.parametrize("flag", ["load", "ref_load", "hf_checkpoint"])
def test_adapter_download_refuses_a_cache_aliasing_the_base(tmp_path, monkeypatch, flag):
    base = tmp_path / "base"
    commit_local_step(base, 0)
    cache = tmp_path / "dl"
    cache.mkdir()
    (cache / "adapters").symlink_to(base)
    monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: pytest.fail("opened store"))
    args = _validation_args(**{flag: str(base)}, lora_adapter_path="gs://bucket/run", load_download_dir=str(cache))
    with pytest.raises(ValueError, match="overlaps"):
        prepare_args(args)
    assert (base / "step_000000000/run-0/iter_0000000/model.distcp").read_bytes() == b"weights of 0"


@pytest.mark.parametrize("deployment", [{"cluster_backend": "kubernetes"}, {"deploy_component": "trainer"}])
def test_deployments_that_cannot_share_adapter_selection_require_a_direct_path(tmp_path, deployment):
    adapter, _ = _commit_adapter(tmp_path, 3)
    with pytest.raises(ValueError, match="specific iter_N/adapter"):
        prepare_args(_validation_args(lora_adapter_path=str(tmp_path), **deployment))

    args = _validation_args(lora_adapter_path=str(adapter), **deployment)
    prepare_args(args)
    assert args.lora_adapter_path == str(adapter)


def test_an_old_manifest_omitting_a_required_shard_cannot_resume_or_upload(tmp_path):
    adapter, _ = _commit_adapter(tmp_path, 1)
    shard = next((adapter / "adapter_state").glob("*.distcp"))
    # A previous writer could inventory the attempt after a shard disappeared.
    shard.unlink()
    manifest = tmp_path / "_manifests/step_000000001.json"
    data = json.loads(manifest.read_text())
    data["files"]["save"] = list_attempt_files(tmp_path, step=1, attempt="run-0")
    manifest.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="missing or truncated adapter shard"):
        prepare_args(_validation_args(lora_adapter_path=str(tmp_path)))
    store = FakeObjectStore()
    uploader, _ = make_uploader(tmp_path, store)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    assert not store.objects


@pytest.mark.parametrize("remote", [False, True])
def test_service_adapter_never_resumes_the_frozen_bases_rollout(tmp_path, monkeypatch, remote):
    save = tmp_path / "run"
    _commit_adapter(save, 0)
    base = tmp_path / "base"
    cursor = base / "rollout/0/executor/state.pt"
    cursor.parent.mkdir(parents=True)
    cursor.write_bytes(b"other run")
    source = str(save)
    if remote:
        store = FakeObjectStore()
        uploader, _ = make_uploader(save, store)
        uploader.start()
        assert uploader.drain(timeout_s=10)
        monkeypatch.setattr(checkpoint_download, "open_object_store", lambda *a, **kw: store)
        source = "s3://bucket/run"
    args = _validation_args(
        load=str(base),
        lora_adapter_path=source,
        load_download_dir=str(tmp_path / "dl") if remote else None,
        debug_disable_optimizer=False,
    )
    prepare_args(args)
    attempt = Path(args.lora_adapter_path).parent.parent
    assert _resumed_checkpoint_root(args, 0) == str(attempt)
    # Retention can remove the rollout after validation, before the executor opens its files.
    (attempt / "rollout").rename(attempt / "removed")
    assert _resumed_checkpoint_root(args, 0) == str(attempt)
    with pytest.raises(ValueError, match="cannot resume rollout"):
        _resumed_checkpoint_root(args, 1)


def test_an_old_manifest_without_rollout_state_cannot_resume_or_upload(tmp_path):
    adapter, _ = _commit_adapter(tmp_path, 0)
    (adapter.parent.parent / "rollout/0/executor/state.pt").unlink()
    manifest = tmp_path / "_manifests/step_000000000.json"
    data = json.loads(manifest.read_text())
    data["files"]["save"] = list_attempt_files(tmp_path, step=0, attempt="run-0")
    manifest.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="rollout executor snapshot"):
        prepare_args(_validation_args(lora_adapter_path=str(tmp_path)))
    store = FakeObjectStore()
    uploader, _ = make_uploader(tmp_path, store)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    assert not store.objects


@pytest.mark.parametrize(
    "damage", ["invalid_pickle", "missing_module", "parametrization", "first_rollout", "schedule"]
)
def test_corrupt_adapter_metadata_does_not_block_a_later_milestone(tmp_path, damage):
    adapter, _ = _commit_adapter(tmp_path, 0, backend="torchtitan" if damage == "schedule" else "megatron")
    index = adapter / "adapter_state/.metadata"
    # Preserve sizes to exercise the readers after the inventory check.
    message = "Malformed adapter checkpoint index"
    if damage == "parametrization":
        config = adapter / "adapter_parametrization.json"
        config.write_bytes(config.read_bytes().replace(b"format_version", b"format_versiox"))
        message = "parametrization"
    elif damage in ("first_rollout", "schedule"):
        state = adapter / "training_state.json"
        field = b"first_rollout" if damage == "first_rollout" else b"steps_per_rollout"
        state.write_bytes(state.read_bytes().replace(field, field[:-1] + b"x"))
        message = "training state"
    elif damage == "missing_module":
        index.write_bytes(index.read_bytes().replace(b"torch.distributed", b"vorch.distributed", 1))
    else:
        index.write_bytes(b"!" * index.stat().st_size)
    _commit_adapter(tmp_path, 1)
    with pytest.raises(ValueError, match=message) as error:
        prepare_args(_validation_args(lora_adapter_path=str(tmp_path), ckpt_step=0))
    if damage == "missing_module":
        assert isinstance(error.value.__cause__, ModuleNotFoundError)

    store = FakeObjectStore()
    uploader, _ = make_uploader(tmp_path, store, keep_every=1)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    uploader.raise_if_run_must_stop()
    assert uploader.metrics()["checkpoint_upload/skipped_steps"] == 1
    assert "_manifests/step_000000000.json" not in store.objects
    assert "_manifests/step_000000001.json" in store.objects
