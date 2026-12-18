import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import safetensors.torch
import torch
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator
from miles.backends.torchtitan_utils import hf_weight_iterator as titan
from miles.backends.training_utils.torch_native import actor as native
from miles.backends.training_utils.weight_update.protocols.ici import UpdateWeightFromIci
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.train.cell import TrainerCell
from miles.ray.train.group import TrainerController
from miles.utils.arguments import parse_args_and_get_parser
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER, is_complete_hf_export
from miles.utils.workers.worker_handle import BaseWorkerHandle


@pytest.fixture
def actor(tmp_path, monkeypatch):
    actor = object.__new__(native.TorchNativeTrainRayActor)
    actor.role = "actor"
    actor.hf_config = GPT2Config(
        vocab_size=8, n_positions=8, n_embd=4, n_layer=1, n_head=1, bos_token_id=0, eos_token_id=1
    )
    source = tmp_path / "source"
    actor.hf_config.save_pretrained(source)
    (source / HF_EXPORT_COMPLETE_MARKER).write_text("old")
    actor.args = SimpleNamespace(
        backend=SimpleNamespace(save=str(tmp_path / "native"), load=None),
        debug_rollout_only=False,
        save_hf=str(tmp_path / "hf-{rollout_id:03d}"),
        hf_checkpoint=str(source),
        hf_checkpoint_revision=None,
        ref_load=None,
        sglang=SimpleNamespace(engine_model_paths=()),
        eval_hf_dir=None,
        model_name=None,
        lora_rank=0,
        lora_adapter_path=None,
        update_weight_buffer_size=4096,
    )
    actor._hf_export_source = source
    actor._published_weight_version = 1
    actor._save_checkpoint = Mock(return_value=None)
    monkeypatch.setattr(native.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(native, "get_parallel_state", Mock())
    monkeypatch.setattr(native, "WeightUpdater", Mock())
    return actor


def test_fsdp_periodic_export_reloads_live_tied_weights_alongside_native_save(actor, tmp_path, monkeypatch):
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    model = GPT2LMHeadModel(actor.hf_config)
    actor.weight_updater = actor._build_weight_updater(model, FSDPHfWeightIterator.build)
    with torch.no_grad():
        model.transformer.wte.weight.add_(1)

    assert actor.save_model(7, save_subdir="attempt")

    actor._save_checkpoint.assert_called_once_with(7, save_root=str(tmp_path / "native/attempt"))
    destination = tmp_path / "hf-007"
    assert (destination / HF_EXPORT_COMPLETE_MARKER).read_text() == ""
    restored = GPT2LMHeadModel.from_pretrained(destination)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_hub_id_exports_cached_metadata_and_reloads_offline(actor, tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    repo = cache / "models--example--tiny"
    revision = "a" * 40
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text(revision)
    snapshot = repo / "snapshots" / revision
    actor.hf_config.save_pretrained(snapshot)
    (snapshot / "tokenizer_config.json").write_text("{}")
    actor.args.hf_checkpoint = "example/tiny"
    actor.args.hf_checkpoint_revision = revision
    model = GPT2LMHeadModel(actor.hf_config)
    actor.weight_updater = actor._build_weight_updater(model, FSDPHfWeightIterator.build)

    destination = tmp_path / "export"
    actor.export_hf(1, str(destination))

    assert (destination / "tokenizer_config.json").read_text() == "{}"
    restored = GPT2LMHeadModel.from_pretrained(destination, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    (snapshot / "config.json").unlink()
    assert "config.json" in actor.export_hf(2, str(tmp_path / "missing"))
    assert not (tmp_path / "missing").exists()


def _parse_export_args(monkeypatch, backend, checkpoint, save_hf, *extra_args):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--train-backend",
            backend,
            "--rollout-batch-size",
            "2",
            "--rollout-max-response-len",
            "1024",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            "4096",
            "--num-rollout",
            "1",
            "--hf-checkpoint",
            checkpoint,
            "--save-hf",
            save_hf,
            *extra_args,
        ],
    )
    args, _ = parse_args_and_get_parser()
    return args


def test_hub_export_keeps_the_loaded_revision_when_the_cache_advances(actor, tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    repo = cache / "models--example--moving"
    ref = repo / "refs/main"
    ref.parent.mkdir(parents=True)
    original, newer = "a" * 40, "b" * 40
    ref.write_text(original)
    model = GPT2LMHeadModel(actor.hf_config)
    model.save_pretrained(repo / "snapshots" / original)
    GPT2Config(vocab_size=24).save_pretrained(repo / "snapshots" / newer)
    args = _parse_export_args(monkeypatch, "fsdp", "example/moving", actor.args.save_hf)
    actor.args.hf_checkpoint = args.hf_checkpoint
    actor.args.hf_checkpoint_revision = args.hf_checkpoint_revision

    ref.write_text(newer)
    actor.weight_updater = actor._build_weight_updater(model, FSDPHfWeightIterator.build)
    destination = tmp_path / "export"
    actor.export_hf(1, str(destination))

    assert args.hf_checkpoint_revision == original
    restored = GPT2LMHeadModel.from_pretrained(destination, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
def test_local_checkpoint_symlink_is_pinned_before_loading(actor, tmp_path, monkeypatch, backend):
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    original = tmp_path / "original"
    GPT2LMHeadModel(actor.hf_config).save_pretrained(original)
    newer = tmp_path / "newer"
    GPT2Config(vocab_size=24).save_pretrained(newer)
    latest = tmp_path / "latest"
    latest.symlink_to(original)
    with monkeypatch.context() as cli:
        # CPU CI runs an older torch. Only exercise TorchTitan argument validation here.
        if backend == "torchtitan":
            cli.setattr(torch, "__version__", "2.14.0")
        args = _parse_export_args(cli, backend, str(latest), actor.args.save_hf)
    actor.args.hf_checkpoint = args.hf_checkpoint
    model = GPT2LMHeadModel.from_pretrained(args.hf_checkpoint)
    latest.unlink()
    latest.symlink_to(newer)

    actor.weight_updater = actor._build_weight_updater(model, FSDPHfWeightIterator.build)
    destination = tmp_path / "export"
    actor.export_hf(1, str(destination))

    assert args.hf_checkpoint == str(original)
    assert args.hf_checkpoint_revision is None
    restored = GPT2LMHeadModel.from_pretrained(destination, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
def test_pinning_a_local_checkpoint_preserves_sglang_update_targets(actor, tmp_path, monkeypatch, backend):
    latest = tmp_path / "latest"
    latest.symlink_to(actor.args.hf_checkpoint)
    config = tmp_path / "engines.yaml"
    config.write_text(
        f"""sglang:
  - name: actor
    model_path: {latest}
    server_groups:
      - {{worker_type: regular, num_gpus: 1}}
  - name: mixed
    server_groups:
      - {{worker_type: regular, num_gpus: 1}}
      - {{worker_type: regular, num_gpus: 1, overrides: {{model_path: {latest}}}}}
  - name: reference
    model_path: {actor.args.hf_checkpoint}
    server_groups:
      - {{worker_type: regular, num_gpus: 1}}
  - name: frozen
    model_path: {latest}
    update_weights: false
    server_groups:
      - {{worker_type: regular, num_gpus: 1}}
"""
    )
    if backend == "torchtitan":
        monkeypatch.setattr(torch, "__version__", "2.14.0")
    args = _parse_export_args(
        monkeypatch,
        backend,
        str(latest),
        actor.args.save_hf,
        "--sglang-config",
        str(config),
        "--rollout-num-gpus",
        "5",
    )

    assert [model.update_weights for model in args.sglang.models] == [True, True, False, False]
    assert args.sglang.models[0].model_path == actor.args.hf_checkpoint
    for model in args.sglang.models:
        for group in model.server_groups:
            assert group.model_path == actor.args.hf_checkpoint


def test_exporter_keeps_the_local_source_when_a_link_moves_after_init(actor, tmp_path, monkeypatch):
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    latest = tmp_path / "latest"
    latest.symlink_to(actor.args.hf_checkpoint)
    actor.args.hf_checkpoint = str(latest)
    model = GPT2LMHeadModel(actor.hf_config)
    actor.weight_updater = actor._build_weight_updater(model, FSDPHfWeightIterator.build)

    latest.unlink()
    latest.symlink_to(tmp_path / "newer")
    GPT2Config(vocab_size=24).save_pretrained(tmp_path / "newer")
    actor.save_model(2)

    restored = GPT2LMHeadModel.from_pretrained(tmp_path / "hf-002", local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_periodic_export_cannot_replace_an_earlier_eval_snapshot(actor, tmp_path, caplog):
    actor.args.save_hf = str(tmp_path / "by_step/{rollout_id}/step_1")
    actor.args.eval_hf_dir = str(tmp_path / "by_step/2")
    actor._snapshot_publisher = Mock()
    snapshot = tmp_path / "by_step/2/step_1"
    actor.export_hf(1, str(snapshot))
    weights = snapshot / "weights"
    weights.write_bytes(b"eval 1")

    actor.save_model(2, force_sync=True)

    assert weights.read_bytes() == b"eval 1"
    assert "overlaps protected checkpoint" in caplog.text
    actor._snapshot_publisher.write_model.assert_called_once()
    actor._save_checkpoint.assert_called_once()


def test_titan_eval_gathers_all_experts_even_with_ici_transfer(actor, tmp_path, monkeypatch):
    actor.args.save_hf = actor.args.backend.save = None
    actor.args.eval_uses_snapshots = True
    actor.args.eval_hf_dir = str(tmp_path / "eval")
    actor.args.update_weight_transfer_mode = "ici"
    weights = {"model.layers.0.mlp.experts.gate_up_proj": torch.arange(8).view(2, 2, 2)}
    convert = Mock(return_value=weights.items())
    monkeypatch.setattr(titan, "hf_weights", convert)
    actor.weight_updater = actor._build_weight_updater(object(), titan.TitanHfWeightIterator.build)
    assert not UpdateWeightFromIci.required_placement.gather_ep

    destination = tmp_path / "eval/step_9"
    actor.export_hf(9, str(destination))

    assert convert.call_args.kwargs["complete_across_pp"]
    assert convert.call_args.kwargs["gather_fsdp"]
    assert not convert.call_args.kwargs["local_experts"]
    assert is_complete_hf_export(destination)
    index = json.loads((destination / "model.safetensors.index.json").read_text())
    for name, expected in weights.items():
        shard = safetensors.torch.load_file(destination / index["weight_map"][name])
        assert torch.equal(shard[name], expected)
    actor._save_checkpoint.assert_not_called()


async def test_incomplete_eval_directory_skips_one_point_and_keeps_training_alive(actor, tmp_path):
    actor.args.eval_hf_dir = str(tmp_path / "stage")
    actor.args.eval_uses_snapshots = True
    actor.args.eval_max_in_flight = 2
    actor.args.eval_keep_snapshots = 1
    actor.args.offload_train = True
    actor._snapshot_publisher = Mock()
    partial = tmp_path / "stage/step_11/partial.safetensors"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"keep")

    worker = Mock(
        spec=BaseWorkerHandle,
        export_hf=AsyncMock(side_effect=actor.export_hf),
        kill_self=AsyncMock(),
        wake_up=AsyncMock(),
        sleep=AsyncMock(),
        clear_memory=AsyncMock(),
    )
    provider = Mock()
    provider.get_worker_infos.return_value = [[MagicMock()]]
    provider.get_handles_of_worker_infos.return_value = {"worker": worker}
    cell = TrainerCell(
        args=actor.args,
        role="actor",
        with_ref=False,
        cell_id="c0",
        cell_index=0,
        workers_hash="test",
        health_checker=Mock(),
        provider=provider,
    )
    cell._mark_as_alive(IndepDPInfo.create_trivial())
    controller = object.__new__(TrainerController)
    controller._cells_by_id = {cell.cell_id: cell}
    controller._health_checker_activeness = Mock()
    manager = AsyncMock()
    dispatcher = EvalDispatcher(actor.args, controller, manager)

    await dispatcher.dispatch(11)

    manager.report_eval_skip.assert_awaited_once_with(11, "export_failed")
    manager.eval.assert_not_called()
    assert partial.read_bytes() == b"keep"
    worker.kill_self.assert_not_awaited()
    worker.sleep.assert_awaited_once()
    assert cell.is_alive
    await controller.clear_memory()
    worker.clear_memory.assert_awaited_once()
    await dispatcher.dispatch(12)
    await dispatcher.drain()
    manager.eval.assert_awaited_once()
    assert is_complete_hf_export(tmp_path / "stage/step_12")


def test_real_safetensors_write_failure_is_recoverable(actor, tmp_path, monkeypatch):
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    actor.weight_updater = actor._build_weight_updater(GPT2LMHeadModel(actor.hf_config), FSDPHfWeightIterator.build)
    save_file = safetensors.torch.save_file

    def write_to_missing_directory(tensors, path):
        save_file(tensors, path.parent / "missing" / path.name)

    target = tmp_path / "snapshot"
    with monkeypatch.context() as patch:
        patch.setattr(safetensors.torch, "save_file", write_to_missing_directory)
        assert actor.export_hf(4, str(target)) is not None
    assert not target.exists()
    assert actor.export_hf(5, str(target)) is None
    assert is_complete_hf_export(target)


def test_collective_failure_still_fails_the_worker_rpc(actor, tmp_path):
    actor._snapshot_publisher = Mock()
    actor._snapshot_publisher.write_model.side_effect = RuntimeError("collective failed")

    with pytest.raises(RuntimeError, match="collective failed"):
        actor.export_hf(4, str(tmp_path / "failed"))


def test_failed_export_cleans_up_and_only_eval_propagates_the_error(actor, tmp_path, caplog):
    actor._snapshot_publisher = Mock()

    def fail(path, **kwargs):
        assert not is_complete_hf_export(path)
        raise OSError("disk full")

    actor._snapshot_publisher.write_model.side_effect = fail
    destination = tmp_path / "hf-004"
    destination.mkdir()
    (destination / HF_EXPORT_COMPLETE_MARKER).touch()
    actor.save_model(4)
    assert "disk full" in caplog.text
    assert not destination.exists()
    assert "disk full" in actor.export_hf(4, str(destination))
    assert not destination.exists()


def test_bad_template_does_not_skip_forced_native_completion(actor, caplog):
    actor.args.save_hf = "hf/{step}"
    actor.finalize_save = Mock()

    actor.save_model(2, force_sync=True)

    actor._save_checkpoint.assert_called_once()
    assert actor.finalize_save.call_count == 2
    actor.finalize_save.assert_called_with(wait=True)
    assert "hf/{step}" in caplog.text


def test_export_cannot_replace_an_input_or_the_native_checkpoint(actor, tmp_path):
    actor._snapshot_publisher = Mock()
    actor.args.backend.load = str(tmp_path / "resume")
    for path in (actor.args.hf_checkpoint, actor.args.backend.save, str(tmp_path), tmp_path / "resume/step-1"):
        assert "overlaps protected checkpoint" in actor.export_hf(3, path)
    actor._snapshot_publisher.write_model.assert_not_called()


@pytest.mark.parametrize("path", ["", ".", "..", "other"])
def test_export_preserves_the_working_directory_and_unrelated_files(actor, tmp_path, monkeypatch, path):
    work = tmp_path / "scratch" / "work"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    target = (work / path).resolve()
    target.mkdir(exist_ok=True)
    sentinel = target / "user-file"
    sentinel.write_text("keep")
    actor._snapshot_publisher = Mock()

    assert actor.export_hf(1, path) is not None

    assert sentinel.read_text() == "keep"
    actor._snapshot_publisher.write_model.assert_not_called()


def test_export_can_replace_a_completed_snapshot(actor, tmp_path):
    target = tmp_path / "previous"
    target.mkdir()
    (target / HF_EXPORT_COMPLETE_MARKER).touch()
    (target / "old").touch()
    actor._snapshot_publisher = Mock()

    actor.export_hf(2, str(target))

    assert is_complete_hf_export(target)
    assert not (target / "old").exists()
    actor._snapshot_publisher.write_model.assert_called_once()


def test_periodic_and_eval_exports_preserve_a_completed_reference_model(actor, tmp_path, monkeypatch):
    reference = tmp_path / "hf-003"
    reference.mkdir()
    (reference / HF_EXPORT_COMPLETE_MARKER).touch()
    weights = reference / "model.safetensors"
    weights.write_bytes(b"reference")
    alias = tmp_path / "ref"
    alias.symlink_to(reference)
    args = _parse_export_args(
        monkeypatch, "fsdp", actor.args.hf_checkpoint, actor.args.save_hf, "--ref-load", str(alias), "--use-kl-loss"
    )
    actor.args.ref_load = args.ref_load
    alias.unlink()
    alias.symlink_to(actor.args.hf_checkpoint)
    actor._snapshot_publisher = Mock()

    assert actor.save_model(3) is False
    assert "overlaps protected checkpoint" in actor.export_hf(3, str(reference))

    actor._snapshot_publisher.write_model.assert_not_called()
    assert weights.read_bytes() == b"reference"


def test_exports_preserve_the_model_path_override_of_a_frozen_engine(actor, tmp_path, monkeypatch):
    frozen = tmp_path / "hf-006"
    frozen.mkdir()
    (frozen / HF_EXPORT_COMPLETE_MARKER).touch()
    weights = frozen / "model.safetensors"
    weights.write_bytes(b"frozen")
    config = tmp_path / "engines.yaml"
    config.write_text(
        f"""sglang:
  - name: actor
    server_groups:
      - {{worker_type: regular, num_gpus: 1}}
  - name: reward
    update_weights: false
    server_groups:
      - {{worker_type: regular, num_gpus: 1, overrides: {{model_path: {frozen}}}}}
"""
    )
    args = _parse_export_args(
        monkeypatch,
        "fsdp",
        actor.args.hf_checkpoint,
        actor.args.save_hf,
        "--sglang-config",
        str(config),
        "--rollout-num-gpus",
        "2",
    )
    actor.args.sglang = args.sglang
    actor._snapshot_publisher = Mock()

    assert actor.save_model(6) is False
    assert "overlaps protected checkpoint" in actor.export_hf(6, str(frozen))
    actor._snapshot_publisher.write_model.assert_not_called()
    assert weights.read_bytes() == b"frozen"


def test_next_hf_export_preserves_previous_native_step(actor, tmp_path, caplog):
    actor.args.save_hf = str(tmp_path / "native/iter_{rollout_id:07d}")
    actor._snapshot_publisher = Mock()
    previous = tmp_path / "native/iter_0000001/model"
    previous.mkdir(parents=True)
    shard = previous / "weights.distcp"
    shard.write_bytes(b"native weights")

    actor.save_model(1)

    assert "overlaps protected checkpoint" in caplog.text
    assert shard.read_bytes() == b"native weights"
    actor._snapshot_publisher.write_model.assert_not_called()


@pytest.mark.parametrize("role,rollout_only", [("critic", False), ("actor", True)])
def test_only_the_training_actor_exports(actor, role, rollout_only):
    actor.role = role
    actor.args.debug_rollout_only = rollout_only
    actor._snapshot_publisher = Mock()
    actor.save_model(7)
    actor._snapshot_publisher.write_model.assert_not_called()


def test_failed_replacement_reports_no_export_and_finishes_native_save(actor, tmp_path, monkeypatch):
    destination = tmp_path / "hf-004"
    destination.mkdir()
    marker = destination / HF_EXPORT_COMPLETE_MARKER
    marker.write_text("old")
    actor._snapshot_publisher = Mock()
    actor.finalize_save = Mock()

    def deny_replacement(path):
        assert path == destination
        raise PermissionError("read-only checkpoint")

    monkeypatch.setattr("miles.backends.training_utils.checkpoint.io.shutil.rmtree", deny_replacement)
    assert actor.save_model(4, force_sync=True) is False
    assert marker.read_text() == "old"
    actor._snapshot_publisher.write_model.assert_not_called()
    actor._save_checkpoint.assert_called_once()
    assert actor.finalize_save.call_count == 2
    actor.finalize_save.assert_called_with(wait=True)


async def test_resume_evaluates_restored_weights_and_retires_only_its_own_export(actor, tmp_path, monkeypatch):
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    model = GPT2LMHeadModel(actor.hf_config)
    actor.weight_updater = actor._build_weight_updater(model, FSDPHfWeightIterator.build)
    actor.args.eval_uses_snapshots = True
    actor.args.eval_max_in_flight = 2
    actor.args.offload_train = False
    assert actor.save_model(4)
    old = tmp_path / "hf-004"
    original = model.transformer.wte.weight.detach().clone()
    with torch.no_grad():
        model.transformer.wte.weight.add_(1)

    # A new driver has no result for the save that produced the restored weights.
    manager = AsyncMock()
    trainer = SimpleNamespace(export_hf=AsyncMock(side_effect=actor.export_hf))
    dispatcher = EvalDispatcher(actor.args, trainer, manager)
    await dispatcher.dispatch(4, resume=True)

    path = Path(manager.eval.call_args.kwargs["hf_dir"])
    assert path != old and is_complete_hf_export(path)
    restored = GPT2LMHeadModel.from_pretrained(path, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    await dispatcher.drain()
    assert not path.exists()
    previous = GPT2LMHeadModel.from_pretrained(old, local_files_only=True)
    torch.testing.assert_close(previous.transformer.wte.weight, original, rtol=0, atol=0)


def test_export_preserves_tool_chat_template(actor, tmp_path, monkeypatch):
    monkeypatch.setattr("miles.backends.fsdp_utils.dtensor.current_platform.current_device", lambda: "cpu")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"hi": 0})))
    tokenizer.chat_template = {"default": "{{ messages[0].content }}", "tool_use": "Tool {{ messages[0].content }}"}
    source = Path(actor.args.hf_checkpoint)
    tokenizer.save_pretrained(source)
    (source / "additional_chat_templates/old.bin").write_bytes(b"old")
    actor.weight_updater = actor._build_weight_updater(GPT2LMHeadModel(actor.hf_config), FSDPHfWeightIterator.build)

    destination = tmp_path / "eval"
    actor.export_hf(1, str(destination))
    restored = AutoTokenizer.from_pretrained(destination, local_files_only=True)
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "calc"}}]
    assert restored.apply_chat_template(messages, tokenize=False) == "hi"
    assert restored.apply_chat_template(messages, tools=tools, tokenize=False) == "Tool hi"
    assert not (destination / "additional_chat_templates/old.bin").exists()


@pytest.mark.parametrize("periodic", [True, False])
def test_megatron_raw_exports_metadata_from_pinned_hub_snapshot(actor, tmp_path, monkeypatch, periodic):
    from tests.fast.fixtures.args_fixtures import parse_megatron_test_config

    from miles.backends.megatron_utils import hf_export
    from miles.backends.training_utils.checkpoint.adapter.parametrization import base_model_fingerprint
    from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher

    cache = tmp_path / "hub"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    repo = cache / "models--example--raw"
    revision, newer = "a" * 40, "b" * 40
    snapshot = repo / "snapshots" / revision
    model = GPT2LMHeadModel(actor.hf_config)
    model.save_pretrained(snapshot)
    (snapshot / "tokenizer_config.json").write_text("{}")
    GPT2Config(vocab_size=24).save_pretrained(repo / "snapshots" / newer)
    (repo / "refs").mkdir()
    ref = repo / "refs/main"
    ref.write_text(revision)
    export = ("--save-hf", actor.args.save_hf) if periodic else ("--eval-hf-dir", str(tmp_path / "stage"))
    args = parse_megatron_test_config(
        "--hf-checkpoint", "example/raw", "--hidden-size", "4", "--num-attention-heads", "1", *export
    )
    assert args.hf_checkpoint_revision == revision
    ref.write_text(newer)
    slots = MagicMock()
    slots.slot_spec.return_value = None
    hf_export.single_lora_parametrization(slots, args)
    assert slots.parametrization.call_args.kwargs["base_model_fingerprint"] == base_model_fingerprint(
        actor.hf_config.to_dict()
    )
    monkeypatch.setattr(hf_export, "get_parallel_state", MagicMock())
    monkeypatch.setattr(hf_export, "named_params_and_buffers", lambda *a, **k: model.state_dict().items())
    monkeypatch.setattr(hf_export, "is_lora_model", lambda model: False)
    iterator = Mock()
    iterator.iter_hf_weights.side_effect = lambda weights: [weights.items()]
    dest = tmp_path / ("hf-003" if periodic else "eval")
    assert hf_export.save_hf_model(
        args,
        3,
        [],
        publisher=SnapshotPublisher(iterator),
        adapter_slots=None,
        path=None if periodic else dest,
        raise_on_error=not periodic,
    )
    assert is_complete_hf_export(dest)
    assert (dest / "tokenizer_config.json").is_file()
    restored = GPT2LMHeadModel.from_pretrained(dest, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)


@pytest.fixture
def policy_cache(actor, tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    for name in ("a", "b"):
        repo = cache / f"models--example--{name}"
        actor.hf_config.save_pretrained(repo / "snapshots" / (name * 40))
        (repo / "refs").mkdir()
        (repo / "refs/main").write_text(name * 40)
    return cache


def test_megatron_raw_pins_each_policy_after_checkpoint_and_mode_overrides(actor, tmp_path, policy_cache):
    from tests.fast.fixtures.args_fixtures import parse_megatron_test_config
    from tests.fast.fixtures.megatron_config_fixtures import write_megatron_config_trainers

    from miles.utils.args.trainer_utils import compute_trainer_config

    local = tmp_path / "local"
    actor.hf_config.save_pretrained(local)
    policies = write_megatron_config_trainers(
        tmp_path,
        [
            {"model_id": "base"},
            {"model_id": "other", "overrides": {"hf_checkpoint": "example/b", "megatron_to_hf_mode": "raw"}},
            {"model_id": "local", "overrides": {"hf_checkpoint": str(local)}},
            {"model_id": "bridge", "overrides": {"megatron_to_hf_mode": "bridge"}},
        ],
    )
    config = parse_megatron_test_config(
        "--hf-checkpoint",
        "example/a",
        "--hidden-size",
        "4",
        "--num-attention-heads",
        "1",
        "--save-hf",
        actor.args.save_hf,
        "--megatron-config",
        policies,
    )
    for name in ("a", "b"):
        (policy_cache / f"models--example--{name}" / "refs/main").write_text("c" * 40)
    trainers = [compute_trainer_config(config, trainer) for trainer in config.raw_megatron.trainers]
    assert [(trainer.hf_checkpoint, trainer.hf_checkpoint_revision) for trainer in trainers] == [
        ("example/a", "a" * 40),
        ("example/b", "b" * 40),
        (str(local), None),
        ("example/a", None),
    ]


def test_weight_updater_without_snapshots_keeps_the_existing_builder_contract(actor):
    actor.args.save_hf = None
    actor.args.eval_uses_snapshots = False
    actor.args.check_weight_update_replay_dir = None
    factory = Mock()
    updater = actor._build_weight_updater(object(), factory)
    assert updater is native.WeightUpdater.return_value
    factory.assert_not_called()


@pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
@pytest.mark.parametrize("override", ["hub", "local"])
def test_named_native_trainer_pins_its_own_source(actor, tmp_path, monkeypatch, policy_cache, backend, override):
    from tests.fast.fixtures.megatron_config_fixtures import write_megatron_config_trainers

    from miles.ray.specs.train import TrainerSpec

    alias = tmp_path / "alias"
    alias.symlink_to(actor.args.hf_checkpoint)
    source = str(alias) if override == "local" else "example/b"
    reference = tmp_path / "reference"
    reference.mkdir()
    ref_alias = tmp_path / "ref"
    ref_alias.symlink_to(reference)
    overrides = {"hf_checkpoint": source, "ref_load": str(ref_alias)}
    policies = write_megatron_config_trainers(tmp_path, [{"model_id": "policy", "overrides": overrides}])
    config = _parse_export_args(
        monkeypatch,
        backend,
        "example/a",
        actor.args.save_hf,
        "--megatron-config",
        policies,
    )
    alias.unlink()
    ref_alias.unlink()
    (policy_cache / "models--example--b/refs/main").write_text("c" * 40)
    [trainer] = TrainerSpec.slice_configs(config)
    assert config.hf_checkpoint_revision == "a" * 40
    expected = (actor.args.hf_checkpoint, None) if override == "local" else ("example/b", "b" * 40)
    assert (trainer.hf_checkpoint, trainer.hf_checkpoint_revision) == expected
    assert trainer.ref_load == str(reference)


@pytest.mark.parametrize("backend", ["fsdp", "torchtitan"])
@pytest.mark.parametrize("staging", [False, True])
def test_native_destination_overlap_is_rejected_before_training(actor, tmp_path, monkeypatch, backend, staging):
    if backend == "torchtitan":
        monkeypatch.setattr(torch, "__version__", "2.14.0")
    extra = ["--save", str(tmp_path / "native")]
    target = str(tmp_path / "native/hf/step_{rollout_id}")
    if staging:
        target = actor.args.save_hf
        prompts = tmp_path / "eval.jsonl"
        prompts.write_text("{}\n")
        extra.extend(
            [
                "--eval-num-gpus",
                "1",
                "--eval-interval",
                "1",
                "--eval-hf-dir",
                str(tmp_path / "native/eval"),
                "--eval-prompt-data",
                "dummy",
                str(prompts),
            ]
        )
    with pytest.raises(ValueError, match="overlaps protected checkpoint"):
        _parse_export_args(monkeypatch, backend, actor.args.hf_checkpoint, target, *extra)


def test_relative_export_cannot_shadow_a_hub_id_on_restart(policy_cache, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="overlaps protected checkpoint"):
        _parse_export_args(monkeypatch, "fsdp", "example/a", "example/a/step_{rollout_id}")
    assert not Path("example/a").exists()
