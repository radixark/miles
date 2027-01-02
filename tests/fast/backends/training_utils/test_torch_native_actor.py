import tempfile
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from tests.ci.ci_register import register_cpu_ci
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args
from tests.fast.dist_utils import init_gloo, run_multiprocess
from tests.fast.fixtures.fsync_recorder import record_fsyncs

from miles.backends.training_utils.checkpoint.pending_save import PendingSave
from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.metrics import log_utils
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state
from miles.backends.training_utils.torch_native import actor as base_module
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.backends.training_utils.torch_native.offload import _map_optimizer_state
from miles.backends.training_utils.torch_native.step_runner import LinearStepRunner, StepMetrics
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
from miles.utils.timer import Timer

register_cpu_ci(est_time=25, suite="stage-a-cpu", labels=[])

_MODULE = "miles.backends.training_utils.torch_native.actor"


@contextmanager
def _recording(stages, name):
    stages.append(f"enter:{name}")
    yield
    stages.append(f"exit:{name}")


@contextmanager
def _noop_timer(_name):
    yield


class _Profiler:
    def iterate_train_actor(self, it):
        return it

    def iterate_train_log_probs(self, it):
        return it

    step = MagicMock()


class _DataIterator:
    def __init__(self):
        self.rollout_data = {"num_rollouts": [1]}
        self.resets = 0
        self.fetches = 0

    def reset(self):
        self.resets += 1
        return self


class _Provider(TorchNativeTrainRayActor):
    def __init__(self, *, skip_actor_forward_only: bool = False):
        self.args = SimpleNamespace(
            micro_batch_size=1,
            offload_train=False,
            colocate=False,
            debug_rollout_only=False,
            data_pad_size_multiplier=1,
            qkv_format="thd",
            ci_test=False,
            use_sampling_support_replay=False,
            score_untrained_samples=False,
            save_debug_train_data=None,
            skip_actor_forward_only=skip_actor_forward_only,
        )
        self.model_parts = [MagicMock()]
        self.optimizers = [object()]
        self.hf_config = object()
        self.prof = _Profiler()
        self.runner = object()
        self.align_token_side_channel = lambda t, pad: t
        self._heartbeat = MagicMock()

    def _step_runner(self):
        return self.runner


@pytest.fixture
def step(monkeypatch):
    stages: list = []
    calls = {"log_probs": [], "steps": [], "stages": stages}
    replay = SimpleNamespace(
        FALLTHROUGH="fallthrough",
        REPLAY_BACKWARD="replay_backward",
        stage=lambda name: _recording(stages, name),
        attach=MagicMock(side_effect=lambda *a, **k: stages.append("attach")),
        log_prob_stage=lambda args: "replay_forward",
        rewind=MagicMock(side_effect=lambda: stages.append("rewind")),
        reset=MagicMock(side_effect=lambda: stages.append("reset")),
    )
    calls["replay"] = replay
    monkeypatch.setattr(base_module, "routing_replay", replay)
    monkeypatch.setattr(
        base_module, "get_data_iterator", lambda args, parts, data, max_samples_per_microbatch: ([object()], [2])
    )
    monkeypatch.setattr(
        TorchNativeTrainRayActor,
        "_log_probs",
        lambda self, runner, it, n, store_prefix="": (
            calls["log_probs"].append((runner, store_prefix)) or {f"{store_prefix}log_probs": [1]}
        ),
    )
    monkeypatch.setattr(
        TorchNativeTrainRayActor,
        "_optimizer_steps",
        lambda self, runner, it, n, rollout_id: calls["steps"].append(runner),
    )
    monkeypatch.setattr(
        base_module, "compute_advantages_and_returns", lambda args, data, **_kwargs: data.update(adv=True)
    )
    monkeypatch.setattr(base_module, "log_rollout_data", lambda rid, args, data: None)
    monkeypatch.setattr(base_module, "timer", _noop_timer)
    return calls


def test_score_only_microbatches_reach_both_log_prob_passes_and_no_optimizer_step(step, monkeypatch):
    actor = _Provider()
    actor.args.score_untrained_samples = True
    actor.ref_runner = object()
    log_probs = MagicMock(side_effect=[{"ref_log_probs": []}, {"log_probs": [torch.tensor([-2.0])]}])
    monkeypatch.setattr(actor, "_log_probs", log_probs)
    optimize = MagicMock()
    monkeypatch.setattr(actor, "_optimizer_steps", optimize)
    shard = {"num_score_only_microbatches": 1, "rollout_log_probs": [torch.tensor([-3.0])]}

    actor._train_core(rollout_id=3, rollout_data=shard)

    assert [(call.args[0], call.args[2]) for call in log_probs.call_args_list] == [
        (actor.ref_runner, [2, 1]),
        (actor.runner, [2, 1]),
    ]
    assert optimize.call_args.args[2] == [2]
    assert shard["train_rollout_logprob_abs_diff"][0].item() == 1.0


def test_the_rollout_step_runs_ref_then_actor_then_optimizer_under_the_right_stages(step):
    actor = _Provider()
    actor.ref_runner = object()
    actor._ref_context = lambda: _recording(step["stages"], "ref")
    rollout_data = {}

    actor._train_core(rollout_id=3, rollout_data=rollout_data)

    assert step["stages"] == [
        "attach",
        "enter:fallthrough",
        "enter:ref",
        "exit:ref",
        "exit:fallthrough",
        "enter:replay_forward",
        "exit:replay_forward",
        "rewind",
        "enter:replay_backward",
        "exit:replay_backward",
    ]
    assert step["log_probs"] == [(actor.ref_runner, "ref_"), (actor.runner, "")]
    assert step["steps"] == [actor.runner]
    assert rollout_data == {"ref_log_probs": [1], "log_probs": [1], "adv": True}
    assert step["replay"].attach.call_args.kwargs["align"] is actor.align_token_side_channel


def test_skip_actor_forward_only_drops_actor_log_probs_and_keeps_ref_and_replay(step):
    """Skipping the actor pass keeps ref scoring, replay attachment, advantage computation, and training."""
    actor = _Provider(skip_actor_forward_only=True)
    actor.ref_runner = object()
    actor._ref_context = lambda: _recording(step["stages"], "ref")
    rollout_data = {}

    actor._train_core(rollout_id=3, rollout_data=rollout_data)

    assert step["stages"] == [
        "attach",
        "enter:fallthrough",
        "enter:ref",
        "exit:ref",
        "exit:fallthrough",
        "enter:replay_backward",
        "exit:replay_backward",
    ]
    assert step["log_probs"] == [(actor.ref_runner, "ref_")]
    assert step["steps"] == [actor.runner]
    assert rollout_data == {"ref_log_probs": [1], "adv": True}


def test_skip_actor_forward_only_rejects_multiple_optimizer_steps(step, monkeypatch):
    monkeypatch.setattr(
        base_module, "get_data_iterator", lambda args, parts, data, max_samples_per_microbatch: ([object()], [1, 1])
    )
    actor = _Provider(skip_actor_forward_only=True)

    with pytest.raises(AssertionError, match="--skip-actor-forward-only requires 1 optimizer step, got 2"):
        actor._train_core(rollout_id=0, rollout_data={})


def test_skip_actor_forward_only_rejects_prepopulated_actor_log_probs(step):
    actor = _Provider(skip_actor_forward_only=True)

    with pytest.raises(
        AssertionError, match="--skip-actor-forward-only requires rollout data without actor log probs"
    ):
        actor._train_core(rollout_id=0, rollout_data={"log_probs": [torch.zeros(2)]})


@pytest.mark.parametrize("dumps_train_data", [True, False])
def test_only_a_rank_that_owns_its_rollout_slice_dumps_train_data(step, monkeypatch, dumps_train_data):
    """torchtitan's CP peers share one rollout, so only one of them writes the dump."""
    dump = MagicMock()
    monkeypatch.setattr(base_module.train_dump, "save_debug_train_data", dump)
    actor = _Provider()
    actor.dumps_train_data = dumps_train_data

    actor._train_core(rollout_id=3, rollout_data={})

    assert dump.called == dumps_train_data


def test_the_step_resets_the_replay_queues_even_when_training_fails(step, monkeypatch):
    actor = _Provider()
    actor.output_store = None
    actor._before_train = lambda: None
    monkeypatch.setattr(TorchNativeTrainRayActor, "train_parallel_config", None)
    monkeypatch.setattr(base_module, "get_rollout_data", lambda **kwargs: ({}, nullcontext()))
    monkeypatch.setattr(base_module, "inverse_timer", _noop_timer)

    def fail(self, rollout_id, rollout_data):
        raise RuntimeError("the forward failed")

    monkeypatch.setattr(TorchNativeTrainRayActor, "_train_core", fail)

    with pytest.raises(RuntimeError, match="the forward failed"):
        actor.train(3, rollout_data_ref=object())

    assert step["stages"] == ["reset"]


_VOCAB_SIZE = 11
# per DP rank, (prompt length, response loss mask) per sample; one sample per micro-batch
_LOCAL_ROLLOUTS = (
    ((3, [1, 1, 1, 1]), (2, [1, 0, 1]), (4, [1, 1, 1, 1, 1, 1])),
    ((2, [1, 1]), (5, [0, 0, 0]), (1, [1, 1, 1, 1, 1, 0, 1])),
)
_NUM_MICROBATCHES = [2, 1]


def _local_samples(rank: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(rank)
    return [
        (torch.randint(_VOCAB_SIZE, (prompt_len + len(mask),), generator=generator), torch.tensor(mask))
        for prompt_len, mask in _LOCAL_ROLLOUTS[rank]
    ]


def _per_token_mean_nll(model: torch.nn.Module, samples: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    nll, num_tokens = 0, 0
    for tokens, mask in samples:
        response = tokens[-len(mask) :]
        log_probs = model(tokens)[-len(mask) - 1 : -1].log_softmax(-1).gather(-1, response[:, None]).squeeze(-1)
        nll = nll - (log_probs * mask).sum()
        num_tokens += max(int(mask.sum()), 1)
    return nll / num_tokens


def _cpu_batch(data_iterator, keys, *_args, **_kwargs) -> dict:
    batch = data_iterator.get_next(keys)
    return {**batch, "unconcat_tokens": batch["tokens"]}


def _train_one_dp_rank(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    trivial = GroupInfo(rank=0, size=1, group=None)
    dp = GroupInfo(rank=rank, size=world_size, group=dist.group.WORLD)
    set_parallel_state(
        ParallelState(
            intra_dp=dp,
            intra_dp_cp=dp,
            cp=trivial,
            tp=trivial,
            pp=trivial,
            ep=trivial,
            etp=trivial,
            indep_dp=trivial,
            is_pp_last_stage=True,
        )
    )
    torch.manual_seed(0)
    model = torch.nn.Embedding(_VOCAB_SIZE, _VOCAB_SIZE)
    step_grads = []

    def average_grads_over_dp() -> StepMetrics:
        # FSDP2's reduce-scatter averages the gradients over DP
        dist.all_reduce(model.weight.grad)
        step_grads.append(model.weight.grad / world_size)
        return StepMetrics(grad_norm=0.0)

    actor = _Provider()
    actor.args = make_args(
        loss_type="sft_loss",
        calculate_per_token_loss=True,
        use_sampling_support_replay=False,
        data_pad_size_multiplier=1,
        response_only_logits=False,
        ci_test=False,
        trie_packing=False,
    )
    samples = _local_samples(rank)
    rollout_data = {
        "tokens": [tokens for tokens, _ in samples],
        "loss_masks": [mask for _, mask in samples],
        "total_lengths": [len(tokens) for tokens, _ in samples],
        "response_lengths": [len(mask) for _, mask in samples],
    }
    runner = LinearStepRunner(
        lambda batch: model(torch.cat(batch["tokens"])).unsqueeze(0),
        lambda: model.zero_grad(set_to_none=True),
        average_grads_over_dp,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_module, "get_batch", _cpu_batch)
        logged_losses = []
        patch.setattr(
            base_module, "log_train_step", lambda **kwargs: logged_losses.append(kwargs["loss_dict"]["loss"])
        )
        # the gloo ranks have no accelerator to reduce the token counts on
        patch.setattr(base_module.platforms.current_platform, "current_device", lambda: torch.device("cpu"))
        # The first sample on each rank belongs to one rollout with 4 + 2 loss tokens.
        rollout_data.update(
            num_rollouts=[5, 2],
            num_trained_rollouts=[3, 2],
            rollout_mask_sums=[torch.tensor(n) for n in (6, 2 if rank == 0 else 0, 6)],
        )
        for per_token in (True, False):
            actor.args.backend.calculate_per_token_loss = per_token
            iterator = DataIterator(rollout_data, micro_batch_indices=[[0], [1], [2]])
            actor._optimizer_steps(runner, iterator, _NUM_MICROBATCHES, rollout_id=0)

    samples_per_rank = [_local_samples(r) for r in range(world_size)]
    expected_grads = []
    step_start = 0
    for step_id, microbatches in enumerate(_NUM_MICROBATCHES):
        step_samples = [
            sample
            for rank_samples in samples_per_rank
            for sample in rank_samples[step_start : step_start + microbatches]
        ]
        token_mean = _per_token_mean_nll(model, step_samples)
        assert logged_losses[step_id] == pytest.approx(token_mean.item())
        expected_grads.append(torch.autograd.grad(token_mean, model.weight)[0])
        step_start += microbatches
    # Step one has five rollouts, three trained, with four rows. The partial step has two.
    first = _per_token_mean_nll(model, [samples_per_rank[0][0], samples_per_rank[1][0]])
    first += sum(_per_token_mean_nll(model, [rows[1]]) for rows in samples_per_rank)
    last = sum(_per_token_mean_nll(model, [rows[2]]) for rows in samples_per_rank)
    expected_grads.extend(torch.autograd.grad(loss, model.weight)[0] for loss in (first / 5, last / 2))
    torch.testing.assert_close(torch.stack(step_grads), torch.stack(expected_grads))
    assert logged_losses[2:] == pytest.approx([first.item() / 3, last.item() / 2])


@pytest.mark.parametrize("skip", [False, True])
def test_compile_warmup_preserves_weights_logs_and_timers(step, monkeypatch, skip):
    """--compile-warmup runs a real step's passes on a synthetic shard, and rollout 0 still trains from the same state."""
    actor = _Provider(skip_actor_forward_only=skip)
    actor.ref_runner = object()
    actor._ref_context = lambda: _recording(step["stages"], "ref")
    actor.runner = MagicMock()
    actor.runner.forward_backward_step.side_effect = lambda batches, loss: Timer().add("actor_train", 5.0) or []
    log_train_step = MagicMock()
    monkeypatch.setattr(base_module, "log_train_step", log_train_step)
    monkeypatch.setattr(base_module, "log_rollout_data", MagicMock(side_effect=AssertionError("rollout logged")))
    monkeypatch.setattr(
        base_module,
        "get_data_iterator",
        lambda args, parts, data, max_samples_per_microbatch: ([_DataIterator()], [1]),
    )
    monkeypatch.setattr(base_module, "_count_step_loss_tokens", lambda it, n: [None] * len(n))
    monkeypatch.setattr(base_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(base_module, "response_layout_type", lambda args: SimpleNamespace(sample_device=None))
    monkeypatch.setattr(base_module, "process_rollout_data_shard", lambda args, shard: {**shard, "processed": True})
    prepared = []
    monkeypatch.setattr(
        base_module, "prepare_rollout_data", lambda args, shard, *, sample_device: prepared.append(shard) or shard
    )
    monkeypatch.setattr(Timer(), "timers", {"train_wait": 1.0})

    actor._compile_warmup_passes({"bucket": 2048})

    # the passes scored the processed shard: log-probs and advantages were added to it
    assert len(prepared) == 1 and prepared[0]["processed"] and prepared[0]["adv"]
    assert actor.runner.forward_backward_step.call_count == 1
    actor.runner.apply_step.assert_not_called()
    log_train_step.assert_not_called()
    # the gradients are zeroed before the step and freed after it
    assert actor.runner.zero_grad.call_count == 2
    expected = [(actor.ref_runner, "ref_")]
    if not skip:
        expected.append((actor.runner, ""))
    assert step["log_probs"] == expected
    assert Timer().timers == {"train_wait": 1.0}


def test_gradients_and_metrics_use_the_step_token_or_rollout_counts():
    run_multiprocess(_train_one_dp_rank)


def test_moving_optimizer_state_does_not_grow_state_for_parameters_that_have_none():
    model = torch.nn.Linear(4, 4, bias=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    assert model.bias not in optimizer.state

    _map_optimizer_state([optimizer], lambda tensor: tensor.to("cpu"))

    assert model.bias not in optimizer.state
    assert optimizer.state[model.weight]["exp_avg"].device.type == "cpu"


class TestPublishedWeightVersion:
    @pytest.mark.parametrize("completed", [False, True])
    @pytest.mark.parametrize("previous_version", [0, 3])
    def test_only_completed_transfers_advance_the_published_version(
        self, monkeypatch: pytest.MonkeyPatch, completed: bool, previous_version: int
    ) -> None:
        """A skipped transfer preserves the last published ordinal and its verification target."""
        actor = _Provider()
        actor.args.debug_train_only = False
        actor.args.ci_test = True
        actor._published_weight_version = previous_version
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = False
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        actor.weight_updater.update_weights.return_value = completed
        info = SimpleNamespace(
            rollout_engines=[object()],
            engine_cell_ids=["cell-0"],
            kv_offloaded_cell_ids=frozenset(),
            published_protocol_receipt=None,
            snapshot_cell_id_to_hashes={},
            attempt_context=None,
        )
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)
        monkeypatch.setattr(base_module, "clear_memory", lambda: None)

        result = TorchNativeTrainRayActor.update_weights.__wrapped__(
            actor, info, debug_weight_update_id="update-1", rollout_id=1
        )

        expected_version = previous_version + int(completed)
        assert result.weight_version == expected_version
        assert result.failed_cell_ids == ()
        assert actor._published_weight_version == expected_version
        actor.weight_updater.update_weights.assert_called_once_with(
            weight_version=previous_version + 1, export_dir=None, kv_offloaded_cell_ids=frozenset()
        )
        if expected_version:
            actor.weight_updater.verify_engine_version.assert_called_once_with(
                info.rollout_engines, weight_version=expected_version
            )
        else:
            actor.weight_updater.verify_engine_version.assert_not_called()

    @pytest.mark.parametrize("colocate", [False, True])
    def test_only_a_colocated_engine_gets_the_memory_cleared_after_a_sync(
        self, monkeypatch: pytest.MonkeyPatch, colocate: bool
    ) -> None:
        """The post-sync clear hands cached device memory to an engine on the same devices; with none it is pure cost."""
        actor = _Provider()
        actor.args.debug_train_only = False
        actor.args.colocate = colocate
        actor._published_weight_version = 0
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = False
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        clears = []
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)
        monkeypatch.setattr(base_module, "clear_memory", lambda: clears.append(True))

        TorchNativeTrainRayActor.update_weights.__wrapped__(
            actor,
            SimpleNamespace(
                rollout_engines=[],
                engine_cell_ids=[],
                kv_offloaded_cell_ids=frozenset(),
                published_protocol_receipt=None,
                snapshot_cell_id_to_hashes={},
                attempt_context=None,
            ),
            debug_weight_update_id="update-1",
            rollout_id=1,
        )

        assert len(clears) == int(colocate)

    def test_failed_transfer_keeps_the_previous_published_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed transfer cannot consume an ordinal or verify unpublished weights."""
        actor = _Provider()
        actor.args.debug_train_only = False
        actor._published_weight_version = 3
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = False
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        actor.weight_updater.update_weights.side_effect = RuntimeError("transfer failed")
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)

        with pytest.raises(RuntimeError, match="transfer failed"):
            TorchNativeTrainRayActor.update_weights.__wrapped__(
                actor,
                SimpleNamespace(
                    rollout_engines=[],
                    engine_cell_ids=[],
                    kv_offloaded_cell_ids=frozenset(),
                    published_protocol_receipt=None,
                    snapshot_cell_id_to_hashes={},
                    attempt_context=None,
                ),
                debug_weight_update_id="update-1",
                rollout_id=1,
            )

        assert actor._published_weight_version == 3
        actor.weight_updater.verify_engine_version.assert_not_called()

    def test_pending_sync_defers_commit_and_sleep_latches_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        actor = _Provider()
        actor.args.debug_train_only = False
        actor.args.ci_test = True
        actor.args.offload_train = False
        actor._published_weight_version = 2
        actor._pending_update = None
        actor._pending_verify_version = None
        actor._pending_update_error = None
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = True
        actor.weight_updater.protocol.supports_background_sync = True
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        actor.weight_updater.update_weights.return_value = True
        receipt = {"attempt": "u3"}
        actor.weight_updater.protocol.make_receipt.return_value = receipt
        info = SimpleNamespace(
            rollout_engines=[object()],
            engine_cell_ids=["cell-0"],
            kv_offloaded_cell_ids=frozenset(),
            published_protocol_receipt=None,
            snapshot_cell_id_to_hashes={"cell-0": "h0"},
            attempt_context=None,
        )
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)
        monkeypatch.setattr(base_module, "clear_memory", lambda: None)

        out = TorchNativeTrainRayActor.update_weights.__wrapped__(
            actor, info, debug_weight_update_id="u3", rollout_id=1
        )
        assert out.pending_weight_update is True
        assert out.published_receipt == receipt
        assert actor._published_weight_version == 2
        actor.weight_updater.protocol.record_candidate_receipt.assert_not_called()
        actor.weight_updater.verify_engine_version.assert_not_called()

        actor.wait_pending_weight_update()
        assert actor._published_weight_version == 3
        actor.weight_updater.protocol.record_candidate_receipt.assert_called_once_with(receipt)
        actor.weight_updater.verify_engine_version.assert_called_once_with(info.rollout_engines, weight_version=3)

        # A failure raised during sleep() must stay latched for the subsequent wait_pending_weight_update().
        actor._pending_update = (4, {"attempt": "u4"})
        actor.weight_updater.wait_pending_sync.side_effect = RuntimeError("bg boom")
        with pytest.raises(RuntimeError, match="bg boom"):
            TorchNativeTrainRayActor.sleep.__wrapped__(actor)
        actor.weight_updater.wait_pending_sync.side_effect = None
        with pytest.raises(RuntimeError, match="bg boom"):
            actor.wait_pending_weight_update()
        assert actor._published_weight_version == 3

    def test_pending_sync_requires_supports_background_sync(self, monkeypatch: pytest.MonkeyPatch) -> None:
        actor = _Provider()
        actor.args.debug_train_only = False
        actor.args.ci_test = False
        actor._published_weight_version = 2
        actor._pending_update = None
        actor._pending_verify_version = None
        actor._pending_update_error = None
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = True
        actor.weight_updater.protocol.supports_background_sync = False
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        actor.weight_updater.update_weights.return_value = True
        info = SimpleNamespace(
            rollout_engines=[object()],
            engine_cell_ids=["cell-0"],
            kv_offloaded_cell_ids=frozenset(),
            published_protocol_receipt=None,
            snapshot_cell_id_to_hashes={"cell-0": "h0"},
            attempt_context=None,
        )
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)
        monkeypatch.setattr(base_module, "clear_memory", lambda: None)

        with pytest.raises(AssertionError, match="without declaring supports_background_sync=True"):
            TorchNativeTrainRayActor.update_weights.__wrapped__(actor, info, debug_weight_update_id="u3", rollout_id=1)

    def test_verify_engine_version_failure_prevents_commit_and_candidate_receipt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        actor = _Provider()
        actor.args.debug_train_only = False
        actor.args.ci_test = True
        actor._published_weight_version = 2
        actor._pending_update = None
        actor._pending_verify_version = None
        actor._pending_update_error = None
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = False
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        actor.weight_updater.update_weights.return_value = True
        actor.weight_updater.protocol.make_receipt.return_value = {"attempt": "u3"}
        actor.weight_updater.verify_engine_version.side_effect = RuntimeError("version mismatch")
        info = SimpleNamespace(
            rollout_engines=[object()],
            engine_cell_ids=["cell-0"],
            kv_offloaded_cell_ids=frozenset(),
            published_protocol_receipt=None,
            snapshot_cell_id_to_hashes={"cell-0": "h0"},
            attempt_context=None,
        )
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)
        monkeypatch.setattr(base_module, "clear_memory", lambda: None)

        with pytest.raises(RuntimeError, match="version mismatch"):
            TorchNativeTrainRayActor.update_weights.__wrapped__(actor, info, debug_weight_update_id="u3", rollout_id=1)
        assert actor._published_weight_version == 2
        actor.weight_updater.protocol.record_candidate_receipt.assert_not_called()

        actor._pending_update = (3, {"attempt": "u3"})
        actor._pending_verify_version = (info.rollout_engines, info.engine_cell_ids, 3)
        with pytest.raises(RuntimeError, match="version mismatch"):
            actor.wait_pending_weight_update()
        assert actor._published_weight_version == 2
        actor.weight_updater.protocol.record_candidate_receipt.assert_not_called()

    def test_the_saved_version_is_durable_when_written(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Trainer rank 0 may run on another node, whose writes the committing driver cannot fsync."""
        synced = record_fsyncs(monkeypatch, base_module)
        save_root = tmp_path / "attempt"

        base_module._write_published_weight_version(str(save_root), rollout_id=3, weight_version=5)

        version_dir = save_root / "published_weight_version"
        assert (version_dir / "3").read_text() == "5"
        assert synced == [save_root, tmp_path, version_dir]


class TestFailedTargetStopsTraining:
    @pytest.mark.parametrize("ci_test", [False, True])
    @pytest.mark.parametrize("failed_cell_ids", [("cell-b",), ("cell-a", "cell-b")])
    def test_any_failed_target_raises_before_verification(
        self, monkeypatch: pytest.MonkeyPatch, ci_test: bool, failed_cell_ids: tuple[str, ...]
    ) -> None:
        """TorchNative must stop on target failures even when another target succeeds."""
        actor = _Provider()
        actor.args.debug_train_only = False
        actor.args.ci_test = ci_test
        actor._published_weight_version = 3
        actor.weight_updater = MagicMock()
        actor.weight_updater.has_pending_sync = False
        actor.weight_updater.protocol.pop_pending_publish_payload.return_value = None
        error = ConnectionError(f"Failed update targets: {failed_cell_ids}")
        cell_updater = _RolloutCellUpdater(
            args=SimpleNamespace(ft_components=[]), cell_id=failed_cell_ids[0], api_client=None
        )
        actor.weight_updater.update_weights.side_effect = lambda **kwargs: cell_updater.mark_errored(error)
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)

        with pytest.raises(ConnectionError) as raised:
            TorchNativeTrainRayActor.update_weights.__wrapped__(
                actor,
                SimpleNamespace(
                    rollout_engines=[object(), object()],
                    engine_cell_ids=["cell-a", "cell-b"],
                    kv_offloaded_cell_ids=frozenset(),
                    published_protocol_receipt=None,
                    snapshot_cell_id_to_hashes={},
                    attempt_context=None,
                ),
                debug_weight_update_id="update-4",
                rollout_id=1,
            )

        assert raised.value is error
        assert actor._published_weight_version == 3
        assert all(cell_id in str(raised.value) for cell_id in failed_cell_ids)
        actor.weight_updater.verify_engine_version.assert_not_called()


class _SavingProvider(_Provider):
    def __init__(self, futures_per_save):
        super().__init__()
        # rank 0 writes the published weight version under it
        self.args.backend = SimpleNamespace(save=tempfile.mkdtemp())
        self._published_weight_version = 0
        self.events: list[tuple[str, int]] = []
        self._futures_per_save = iter(futures_per_save)

    def _save_checkpoint(self, rollout_id, *, save_root):
        self.events.append(("save", rollout_id))
        futures = next(self._futures_per_save)
        return PendingSave(futures=futures, publish=lambda: self.events.append(("publish", rollout_id)))


def _done_future(error: Exception | None = None) -> Future:
    future = Future()
    if error is None:
        future.set_result(None)
    else:
        future.set_exception(error)
    return future


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(base_module, "_true_on_every_rank", lambda flag: flag)
    # rank 0 also writes the published weight version, which these tests do not cover
    monkeypatch.setattr(base_module.dist, "get_rank", lambda: 1)


def test_a_save_still_being_written_is_not_finalized_and_publishes_once_it_finishes(single_rank):
    writing = Future()
    actor = _SavingProvider([[writing]])
    actor.save_model(3)

    assert actor.finalize_save() is False
    writing.set_result(None)
    assert actor.finalize_save() is True
    assert actor.finalize_save() is True
    assert actor.events == [("save", 3), ("publish", 3)]


def test_a_new_save_first_finishes_the_one_in_flight_and_force_sync_waits_for_its_own(single_rank):
    actor = _SavingProvider([[_done_future()], [_done_future()]])

    actor.save_model(3)
    actor.save_model(4, force_sync=True)

    assert actor.events == [("save", 3), ("publish", 3), ("save", 4), ("publish", 4)]
    assert actor._pending_save is None


def test_a_failed_write_raises_instead_of_publishing(single_rank):
    actor = _SavingProvider([[_done_future(OSError("disk full"))]])
    actor.save_model(3)

    with pytest.raises(RuntimeError, match="failed"):
        actor.finalize_save()
    assert actor.events == [("save", 3)]
    assert actor.finalize_save() is True


def _finalize_on_ranks_that_disagree(rank, world_size, port):
    init_gloo(rank, world_size, port=port)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(base_module, "get_gloo_group", lambda: dist.group.WORLD)
    writing = _done_future() if rank == 0 else Future()
    actor = _SavingProvider([[writing]])
    actor.save_model(3)

    # rank 0 is done, rank 1 is not: both must answer alike, or the publish collectives would not match
    assert actor.finalize_save() is False
    if rank == 1:
        writing.set_result(None)
    assert actor.finalize_save() is True
    assert actor.events == [("save", 3), ("publish", 3)]

    failing = _done_future(OSError("disk full") if rank == 1 else None)
    actor = _SavingProvider([[failing]])
    actor.save_model(4)
    with pytest.raises(RuntimeError, match="failed"):
        actor.finalize_save()
    dist.destroy_process_group()


def test_every_rank_reports_the_same_finalize_state():
    run_multiprocess(_finalize_on_ranks_that_disagree)


def test_train_forwards_weight_updater_pop_metrics_to_perf_log(monkeypatch: pytest.MonkeyPatch) -> None:
    """TorchNativeTrainRayActor.train() drains weight_updater.pop_metrics() into perf logs (parity with Megatron)."""
    actor = _Provider()
    actor._before_train = MagicMock()
    actor._train_core = MagicMock()
    actor.output_store = None
    actor.token_space_processor = None
    actor.weight_updater = MagicMock()
    actor.weight_updater.pop_metrics.return_value = {"tpu_sync/d2h_net_s": 1.25}

    recorded: list[dict] = []

    monkeypatch.setattr(TorchNativeTrainRayActor, "train_parallel_config", None)
    monkeypatch.setattr(base_module, "inverse_timer", _noop_timer)
    monkeypatch.setattr(base_module, "timer", _noop_timer)
    monkeypatch.setattr(base_module, "response_layout_type", lambda _args: SimpleNamespace(sample_device="cpu"))
    monkeypatch.setattr(base_module, "get_rollout_data", lambda **_kwargs: ({}, nullcontext()))
    monkeypatch.setattr(base_module, "routing_replay", SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(base_module, "log_perf_data", lambda **kwargs: recorded.append(kwargs))

    actor.train(rollout_id=7, rollout_data_ref=None)

    actor.weight_updater.pop_metrics.assert_called_once_with()
    assert len(recorded) == 1
    assert recorded[0]["extra_metrics"] == {"tpu_sync/d2h_net_s": 1.25}

    # When weight_updater is None (e.g. debug_train_only), an empty dict is passed without error.
    actor.weight_updater = None
    actor.train(rollout_id=8, rollout_data_ref=None)
    assert recorded[1]["extra_metrics"] == {}


@pytest.mark.parametrize(
    ("global_rank", "is_metrics_rank"),
    [(0, False), (3, True)],
    ids=["rank0_non_metrics_rank", "nonzero_metrics_rank"],
)
def test_train_routes_perf_logging_through_is_metrics_rank(
    monkeypatch: pytest.MonkeyPatch, global_rank: int, is_metrics_rank: bool
) -> None:
    """`TorchNativeTrainRayActor.train()` gates perf logging on `is_metrics_rank`, not global rank 0."""
    actor = _Provider()
    actor._before_train = lambda: None
    actor._train_core = lambda **_kwargs: None
    actor.output_store = None
    actor.token_space_processor = None
    actor.weight_updater = None

    recorded: list[dict] = []

    monkeypatch.setattr(TorchNativeTrainRayActor, "train_parallel_config", None)
    monkeypatch.setattr(base_module, "inverse_timer", _noop_timer)
    monkeypatch.setattr(base_module, "timer", _noop_timer)
    monkeypatch.setattr(base_module, "response_layout_type", lambda _args: SimpleNamespace(sample_device="cpu"))
    monkeypatch.setattr(base_module, "get_rollout_data", lambda **_kwargs: ({}, nullcontext()))
    monkeypatch.setattr(base_module, "routing_replay", SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(base_module.dist, "get_rank", lambda: global_rank)
    monkeypatch.setattr(log_utils, "get_parallel_state", lambda: SimpleNamespace(is_metrics_rank=is_metrics_rank))
    monkeypatch.setattr(log_utils.perf, "log_perf_data_raw", lambda **kwargs: recorded.append(kwargs))

    actor.train(rollout_id=7, rollout_data_ref=None)

    assert len(recorded) == 1
    assert recorded[0]["is_primary_rank"] is is_metrics_rank
