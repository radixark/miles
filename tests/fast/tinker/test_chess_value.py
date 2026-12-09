from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.lora.chess_value import ChessValueHeadState
from miles.backends.training_utils.loss.hub import tinker_losses
from miles.tinker.core.input_validation import validate_batch_payload
from miles.tinker.core.types import CommandOp, GatewayConfig, UserInputError
from miles.tinker.server.encoding import build_datum


def test_chess_value_uses_last_token_and_ignores_dp_padding(monkeypatch):
    monkeypatch.setattr(tinker_losses, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    scores = torch.nn.Parameter(torch.zeros(1, 158, 128))
    batch = {
        "total_lengths": [79, 79],
        "chess_values": [torch.tensor([0.0]), torch.tensor([1.0])],
        "loss_masks": [torch.tensor([1]), torch.tensor([0])],
        "sample_indices": [0, 1],
        "loss_fn_config": {"name": "chess_value", "batch_size": 1},
    }
    loss, output = tinker_losses.chess_value_loss_function(Namespace(qkv_format="thd"), batch, scores, None)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(128.0)).item(), abs=1e-5)
    assert len(output["per_datum"]) == 2
    loss.backward()
    assert scores.grad[0, 78].abs().sum() > 0
    assert torch.count_nonzero(scores.grad[0, :78]) == 0
    assert torch.count_nonzero(scores.grad[0, 79:]) == 0


def test_chess_head_restores_weights_and_adam_state(tmp_path):
    model = torch.nn.Module()
    model.chess_value_head = torch.nn.Linear(2048, 128)
    head = ChessValueHeadState([model])
    for parameter in head.parameters:
        parameter.grad = torch.ones_like(parameter)
    adam = {
        "learning_rate": 1e-4,
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
    }
    head.step(adam)
    saved = [parameter.detach().clone() for parameter in head.parameters]
    head.save(tmp_path)
    head.reset()
    head.load(tmp_path, load_optimizer=True)
    assert all(torch.equal(parameter, expected) for parameter, expected in zip(head.parameters, saved, strict=True))
    assert all(head.optimizer.state[master]["step"] == 1 for master in head.masters)


def test_chess_wire_datum_and_head_admission():
    datum = build_datum([1] * 79, {"value": [0.5]}, 0, "custom")
    assert datum == {"tokens": [1] * 79, "target_len": 1, "target_tokens": [], "chess_value": [0.5]}
    config = GatewayConfig(
        base_model="test",
        n_slots=1,
        checkpoint_root="/tmp",
        vocab_size=100,
        exports_tinker_names=False,
        chess_value_head=True,
    )
    validate_batch_payload(
        CommandOp.FORWARD_BACKWARD,
        {"loss_fn": "custom", "loss_fn_config": {"name": "chess_value"}, "datums": [datum]},
        config,
    )
    with pytest.raises(UserInputError, match="chess_value head requires"):
        validate_batch_payload(
            CommandOp.FORWARD_BACKWARD,
            {"loss_fn": "cross_entropy", "datums": [datum]},
            config,
        )
