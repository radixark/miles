"""Train and checkpoint the small chess head beside one LoRA adapter slot."""

from pathlib import Path

import torch

HEAD_FILENAME = "chess_value_head.pt"


def add_chess_value_head(model) -> None:
    """Attach the trainable head after LoRA freezes the backbone, before DDP wrapping."""
    model.chess_value_head = torch.nn.Linear(model.config.hidden_size, 128, bias=True)


class ChessValueHeadState:
    def __init__(self, model) -> None:
        # Native LoRA argument validation also imports this module on hosts without Megatron.
        from megatron.core.utils import unwrap_model

        self.head = unwrap_model(model[0]).chess_value_head
        self.parameters = list(self.head.parameters())
        self.initial = [parameter.detach().clone() for parameter in self.parameters]
        self.masters = [torch.nn.Parameter(parameter.detach().float().clone()) for parameter in self.parameters]
        self.optimizer = torch.optim.Adam(self.masters)

    def reset(self) -> None:
        for parameter, initial, master in zip(self.parameters, self.initial, self.masters, strict=True):
            parameter.data.copy_(initial)
            master.data.copy_(initial.float())
            self._zero_grad(parameter)
        self.optimizer.state.clear()

    def discard_grads(self) -> None:
        for parameter in self.parameters:
            self._zero_grad(parameter)

    @staticmethod
    def _zero_grad(parameter: torch.nn.Parameter) -> None:
        if (
            main_grad := getattr(parameter, "main_grad", None)
        ) is not None:  # config-access-exempt: only Megatron DDP attaches a main_grad buffer
            main_grad.zero_()
        parameter.grad = None

    def step(self, adam_params: dict) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = adam_params["learning_rate"]
            group["betas"] = (adam_params["beta1"], adam_params["beta2"])
            group["eps"] = adam_params["eps"]
            group["weight_decay"] = adam_params["weight_decay"]
        for parameter, master in zip(self.parameters, self.masters, strict=True):
            grad = getattr(
                parameter, "main_grad", None
            )  # config-access-exempt: unwrapped torch parameters store gradients in grad only
            if grad is None:
                grad = parameter.grad
            assert grad is not None, "chess_value head has no gradient"
            master.grad = grad.detach().float().clone()
        clip = adam_params["grad_clip_norm"]
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(self.masters, clip)
        self.optimizer.step()
        for parameter, master in zip(self.parameters, self.masters, strict=True):
            parameter.data.copy_(master.data)
            self._zero_grad(parameter)
        self.optimizer.zero_grad(set_to_none=True)

    def save(self, directory: Path) -> None:
        torch.save(
            {
                "head": self.head.state_dict(),
                "masters": [master.detach() for master in self.masters],
                "optimizer": self.optimizer.state_dict(),
            },
            directory / HEAD_FILENAME,
        )

    def load(self, directory: Path, *, load_optimizer: bool) -> None:
        state = torch.load(directory / HEAD_FILENAME, map_location="cpu", weights_only=True)
        self.head.load_state_dict(state["head"])
        for parameter, master, saved in zip(self.parameters, self.masters, state["masters"], strict=True):
            master.data.copy_(saved)
            parameter.data.copy_(master.data)
            self._zero_grad(parameter)
        self.optimizer.state.clear()
        if load_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
