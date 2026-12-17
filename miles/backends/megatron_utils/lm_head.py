"""``--log-probs-backend fused_lm_head``: the model returns the output layer's input instead of its logits.

``GPTModel``'s ``output_processor`` hook runs in place of the vocab-parallel output layer. The processor
gathers the layer's input over the tensor-parallel group and returns it as ``[b, s, h]``; the loss then runs
the output layer itself on the rows it scores, a tile at a time (``fused_lm_head_log_probs_and_entropy``),
through ``LMHeadContext.project``.

``tile_mtp_loss`` runs the MTP layers' loss through the same op where Megatron's own linear cross entropy cannot run.
"""

import inspect
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from megatron.core.fusions.fused_linear_cross_entropy import Platform as LinearCrossEntropyPlatform
from megatron.core.tensor_parallel import ColumnParallelLinear
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer.linear_cross_entropy import LinearCrossEntropyModule
from megatron.core.utils import unwrap_model

from miles.backends.megatron_utils.megatron_config import ACTOR_ROLE
from miles.backends.training_utils.loss.hub.logit_processors import lm_head_tile_rows

logger = logging.getLogger(__name__)


@dataclass
class LMHeadContext:
    """One micro-batch's output layer, recorded by ``hidden_states_output_processor`` during the forward."""

    output_layer: torch.nn.Module | None = None
    output_weight: torch.Tensor | None = None  # the shared embedding when tied; None: the layer's own weight
    scale_logits: Callable[[torch.Tensor], torch.Tensor] | None = None  # GPTModel's MuP output scaling

    def project(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        """``[n, h]`` rows, whole on every TP rank, to this rank's ``[n, V / TP]`` logits; called once per tile
        by ``fused_lm_head_log_probs_and_entropy``.

        Runs the output layer itself, which sums the hidden gradient over TP in its backward; the rows are
        already gathered, so its own sequence-parallel gather is off, here and when checkpointing replays it.
        """
        with _sequence_parallel_off(self.output_layer):
            logits, _ = self.output_layer(
                hidden_rows.unsqueeze(1), weight=self.output_weight, runtime_gather_output=False
            )
        if self.scale_logits is not None:
            logits = self.scale_logits(logits)
        return logits.squeeze(1)


@contextmanager
def _sequence_parallel_off(output_layer: torch.nn.Module) -> Iterator[None]:
    sequence_parallel = output_layer.sequence_parallel
    output_layer.sequence_parallel = False
    try:
        yield
    finally:
        output_layer.sequence_parallel = sequence_parallel


def hidden_states_output_processor(
    *,
    hidden_states: torch.Tensor,
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    context: LMHeadContext,
    scale_logits: Callable[[torch.Tensor], torch.Tensor] | None = None,  # absent before Megatron had MuP
    **_: Any,
) -> torch.Tensor:
    """``GPTModel`` ``output_processor``: the ``[s, b, h]`` decoder output as ``[b, s, h]``, whole on every TP rank.

    With sequence parallelism the gather's backward only splits the gradient back: ``project`` has already
    summed it over the group, tile by tile.
    """
    if output_layer.sequence_parallel:
        # no backward reduce-scatter here: project runs the layer with SP off, whose backward all-reduces dhidden
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False, group=output_layer.tp_group
        )
    context.output_layer = output_layer
    context.output_weight = output_weight
    context.scale_logits = scale_logits
    return hidden_states.transpose(0, 1).contiguous()


def lm_head_forward_kwargs(
    args: Any, model_chunks: Sequence[torch.nn.Module]
) -> tuple[dict[str, Any], LMHeadContext | None]:
    """The model kwargs that switch the output layer to ``hidden_states_output_processor``, and their context.

    Empty unless ``--log-probs-backend fused_lm_head`` and the actor's model: the critic's value head keeps its output.
    """
    if args.log_probs_backend != "fused_lm_head" or model_chunks[0].role != ACTOR_ROLE:
        return {}, None
    context = LMHeadContext()
    return {"output_processor": hidden_states_output_processor, "output_processor_context": context}, context


def check_model_takes_output_processor(model_chunks: Sequence[torch.nn.Module]) -> None:
    """Fail at model build, not at the first forward, on a model without ``GPTModel``'s hook (e.g. ``HybridModel``)."""
    for chunk in model_chunks:
        module = unwrap_model(chunk)
        # the class's forward: in bridge mode miles wraps the instance's in a (*args, **kwargs) pass-through
        if "output_processor" not in inspect.signature(type(module).forward).parameters:
            raise ValueError(
                f"--log-probs-backend fused_lm_head needs a model whose forward takes output_processor "
                f"(GPTModel); {type(module).__name__} does not"
            )


def tile_mtp_loss(args: Any, model_chunks: Sequence[torch.nn.Module]) -> None:
    """Compute the actor's MTP loss a tile of rows at a time where Megatron's linear cross entropy cannot run.

    With ``--cross-entropy-fusion-impl linear`` Megatron's ``process_mtp_loss`` builds no MTP logits: it asks the
    output layer for each MTP layer's per-token loss. Megatron answers with a kernel it has for Blackwell GPUs only, and
    ``HybridModel``'s output layer cannot answer at all. Where Megatron answers, its kernel stays. Elsewhere miles
    answers with the op ``--log-probs-backend fused_lm_head`` runs for the policy.
    """
    if model_chunks[0].role != ACTOR_ROLE:  # the critic's output layer is a value head
        return
    for chunk in model_chunks:
        model = unwrap_model(chunk)
        config = model.config
        # what makes process_mtp_loss call the output layer with output_cross_entropy_loss=True
        if not (
            model.post_process
            and config.mtp_num_layers
            and config.cross_entropy_loss_fusion
            and config.cross_entropy_fusion_impl == "linear"
        ):
            continue
        if _megatron_computes_linear_cross_entropy(model.output_layer):
            continue
        _check_output_layer_can_be_tiled(model.output_layer, config)
        tile_output_layer_cross_entropy(
            model.output_layer,
            vocab_size=args.backend.vocab_size,
            tile_rows=lm_head_tile_rows(args.log_probs_chunk_size),
            # Megatron's linear branch hands the layer no MuP scaling, so the layer applies the model's (a no-op
            # without MuP), as process_mtp_loss's logits branch does
            scale_logits=model._scale_logits,
        )


def _megatron_computes_linear_cross_entropy(output_layer: torch.nn.Module) -> bool:
    """Whether Megatron's own kernel answers the layer's loss call: ``GPTModel``'s layer, on a GPU Megatron has a
    kernel for. Megatron is asked, so a GPU it adds a kernel for keeps that kernel."""
    if not isinstance(output_layer, LinearCrossEntropyModule):
        return False
    try:
        LinearCrossEntropyPlatform()  # picks the kernel for this GPU, as the first loss call would
    except ValueError as error:  # "Unsupported architecture"
        logger.info(f"Megatron has no linear cross entropy kernel for this GPU ({error}): tiling the MTP loss")
        return False
    return True


def _check_output_layer_can_be_tiled(output_layer: torch.nn.Module, config: Any) -> None:
    """Fail at model build on what the tiles do not cover. Megatron's kernel has neither limit, so both are checked
    here, where the GPU and the layer are known, and not at launch."""
    # Megatron stashes the output layer's input on each call, and the tiles' checkpoint replay stashes it twice
    if config.defer_embedding_wgrad_compute:
        raise ValueError(
            "--enable-mtp-training with --cross-entropy-fusion-impl linear does not support "
            "--defer-embedding-wgrad-compute where Megatron's kernel does not run"
        )
    # LoRA replaces the layer (bridge) or its forward (native), and the tiles read Megatron's own layer
    if not isinstance(output_layer, ColumnParallelLinear) or "forward" in vars(output_layer):
        raise ValueError(
            "--enable-mtp-training with --cross-entropy-fusion-impl linear does not support LoRA on the output layer "
            "where Megatron's kernel does not run. Leave it out of --target-modules, e.g. --target-modules attn,mlp"
        )


def tile_output_layer_cross_entropy(
    output_layer: torch.nn.Module,
    *,
    vocab_size: int | None,
    tile_rows: int,
    scale_logits: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Make ``output_layer(..., output_cross_entropy_loss=True, labels=...)`` return the ``[b, s]`` per-token cross
    entropy without building the logits. Every other call runs the layer as before.

    The call is ``LinearCrossEntropyModule``'s, the one ``process_mtp_loss`` makes. ``vocab_size`` leaves Megatron's
    vocabulary padding out of the softmax, as the policy's log-probs do. None keeps it, as Megatron's own loss does.
    """
    plain_forward = output_layer.forward

    def forward(
        input_: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
        output_cross_entropy_loss: bool = False,
        labels: torch.Tensor | None = None,
        reduction: str = "none",
        ignore_index: int = -100,
    ) -> Any:
        if not output_cross_entropy_loss:
            return plain_forward(input_, weight=weight, runtime_gather_output=runtime_gather_output)
        # runtime_gather_output only shapes logits, which the loss path never returns (nor does LinearCrossEntropyModule)
        if reduction != "none":
            raise ValueError(f"the tiled output-layer loss returns per-token losses, not reduction={reduction!r}")
        # imported here: the op needs triton, which not every host that imports this module has
        from miles.backends.training_utils.loss.hub.fused_log_probs import fused_lm_head_log_probs_and_entropy

        context = LMHeadContext()
        hidden = hidden_states_output_processor(
            hidden_states=input_,
            output_layer=output_layer,
            output_weight=weight,
            context=context,
            scale_logits=scale_logits,
        )
        assert (
            hidden.shape[:-1] == labels.shape
        ), f"{tuple(hidden.shape)} hidden states vs {tuple(labels.shape)} labels"
        rows = hidden.flatten(0, 1)  # [b * s, h], in the order of labels.flatten()
        ignored = labels == ignore_index
        log_probs, _ = fused_lm_head_log_probs_and_entropy(
            rows,
            context.project,
            None,  # every row, so each tile is a view of rows
            labels.masked_fill(ignored, 0).flatten(),  # an ignored row scores token 0, and its loss is zeroed below
            tp_group=output_layer.tp_group,
            vocab_size=vocab_size,
            tile_rows=tile_rows,
        )
        return (-log_probs).view_as(labels).masked_fill(ignored, 0.0)

    output_layer.forward = forward
