import copy
import importlib
import inspect
import logging
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MethodType, ModuleType

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch.distributed.tensor import DTensor
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config import TrainingConfig
from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import ContextParallelTransform, TokenDispatcherTransform
from torchtitan.config.transform.apply import transform_model_config_
from torchtitan.distributed.activation_remat import ActivationRematConfig, FullActivationRematConfig
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base import BaseModel
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.attention import (
    Attention,
    FlexInnerAttention,
    InnerAttention,
    MLAAttention,
    SlidingWindowFlexInnerAttention,
)
from torchtitan.models.common.attention.cp_attention import AllGatherKVFlexInnerAttention, CPInnerAttention, Ulysses
from torchtitan.models.common.attention.gdn import GDN, InnerGDN
from torchtitan.models.common.attention.kda import InnerKDA
from torchtitan.models.common.attention.linear_attention import LinearAttention
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, RoutedExperts
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.gpt_oss.model import GptOssAttention, GptOssModel

from miles import platforms
from miles.backends.torchtitan_utils import float8, lora
from miles.backends.torchtitan_utils.allgather_token_dispatcher import AllGatherTokenDispatcher
from miles.backends.torchtitan_utils.checkpoint_paths import latest_torchtitan_step_dir
from miles.backends.torchtitan_utils.components import TiedCheckpointManager
from miles.backends.torchtitan_utils.loss import RLLossAdapter
from miles.backends.torchtitan_utils.trainer import TitanTrainer
from miles.backends.training_utils.weight_update.protocol import (
    get_weight_transfer_protocol_class,
    resolve_weight_transfer_protocol_args,
)
from miles.platforms import current_platform
from miles.utils.args.runtime import TrainerConfig
from miles.utils.hf_utils.config import load_hf_config

logger = logging.getLogger(__name__)


_MODEL_PACKAGE_ROOTS = ("miles.backends.torchtitan_utils.models", "torchtitan.models")
_ATTN_BACKEND = "flex"


def _model_package(name: str) -> ModuleType:
    for root in _MODEL_PACKAGE_ROOTS:
        module_name = f"{root}.{name}"
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            if e.name != module_name:
                raise
    raise ValueError(
        f"--titan-model-name {name!r} is neither a miles model package nor a torchtitan one "
        f"(looked for {', '.join(f'{root}.{name}' for root in _MODEL_PACKAGE_ROOTS)})"
    )


def build_model_config(
    args: TrainerConfig, *, parallelism: ParallelismConfig, hf_assets_path: str | None = None
) -> BaseModel.Config:
    module = _model_package(args.backend.titan_model_name)
    builder = getattr(
        module, "build_model_config", None
    )  # config-access-exempt: imported TorchTitan model packages may omit the config builder entry point
    if builder is None:
        raise ValueError(f"{module.__name__} exposes no build_model_config(); cannot build its model")
    kwargs = dict(parallelism=parallelism, seq_len=args.backend.seq_length, attn_backend=_ATTN_BACKEND)
    if "hf_config" in inspect.signature(builder).parameters:
        if hf_assets_path is None:
            raise ValueError(f"{module.__name__} sizes its model from the HF config; pass hf_assets_path")
        kwargs["hf_config"] = load_hf_config(hf_assets_path)
    model = builder(args.backend.titan_model_flavor, **kwargs)
    _disable_load_balancing(model)
    if not platforms.current_platform.grouped_mm:
        _use_neuron_routed_experts(model, seq_len=args.backend.seq_length)
    if parallelism.expert_parallel_degree > 1 and not platforms.current_platform.dynamic_shapes:
        dispatcher = TokenDispatcherTransform(
            dispatcher=AllGatherTokenDispatcher, kwargs={"capacity_factor": args.backend.titan_moe_capacity_factor}
        )
        model = transform_model_config_(model, [dispatcher])
    if not platforms.current_platform.flex_attention:
        _replace_inner_attention(model)
        _check_gated_delta_runs_without_tp(model, tp=parallelism.tensor_parallel_degree)
    if parallelism.context_parallel_degree > 1:
        if not platforms.current_platform.flex_attention and not platforms.IS_TPU:
            raise NotImplementedError(
                f"--context-parallel-size {parallelism.context_parallel_degree} is not supported on "
                f"{platforms.current_platform.device_type}"
            )
        if platforms.current_platform.flex_attention:
            cp_attention = {FlexInnerAttention: AllGatherKVFlexInnerAttention}
        else:
            repeats_kv_heads = _check_heads_divide_across_cp(
                model, cp=parallelism.context_parallel_degree, tp=parallelism.tensor_parallel_degree
            )
            cp_attention = {
                TpuFlashInnerAttention: (
                    KVRepeatUlyssesTpuFlashInnerAttention if repeats_kv_heads else UlyssesTpuFlashInnerAttention
                ),
                TpuGatedDeltaInnerAttention: UlyssesTpuGatedDeltaInnerAttention,
            }
        model = transform_model_config_(model, [ContextParallelTransform(inner_attention_map=cp_attention)])
        if args.backend.titan_cp_exchange == "all_gather":
            for _, inner, _, _ in model.traverse(CPInnerAttention.Config):
                inner.all_gather_exchange = True
    return model


@dataclass(kw_only=True, slots=True)
class _SegmentIdsConfig(InnerAttention.Config):
    """The metadata of the inner attentions on miles.kernels.tpu: each token's segment id."""

    def build_attention_metadata(
        self,
        positions: torch.Tensor,
        *,
        padding_mask: torch.Tensor | None = None,
        max_num_documents: int | None = None,
        max_context_length: int | None = None,
    ) -> torch.Tensor:
        # positions restart at 0 in every sequence and the padding tail, so each token's segment is the index of
        # its sequence's first token; no cumsum: with the scan emitter off, torch_tpu cannot lower an int64 cumsum
        return torch.arange(positions.shape[-1], device=positions.device, dtype=torch.int32) - positions.to(
            torch.int32
        )


def _local_attention_sinks(out_transform, num_heads: int) -> torch.Tensor | None:
    if out_transform is None:
        return None
    if not isinstance(out_transform, MethodType) or out_transform.__func__ is not GptOssAttention._apply_sinks:
        raise NotImplementedError("TPU flash attention only supports GptOssAttention._apply_sinks as out_transform")

    sinks = out_transform.__self__.sinks
    if isinstance(sinks, DTensor):
        sinks = sinks.to_local()
    assert sinks.shape == (num_heads,), f"expected one sink per local head ({num_heads},), got {tuple(sinks.shape)}"
    return sinks


class TpuFlashInnerAttention(InnerAttention):
    """torchtitan's inner attention on miles.kernels.tpu, causal or with a sliding window (`window_size` tokens, the
    current one included); its metadata is each token's segment id, shared by the full and sliding-window layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(_SegmentIdsConfig):
        window_size: int | None = None

        @property
        def is_full_attention(self) -> bool:
            return self.window_size is None

    def __init__(self, config: Config) -> None:
        super().__init__()
        # imported here, eagerly and on TPU only: it needs jax and torch_tpu, and registers its torch ops at import,
        # which a compiled region cannot trace
        from miles.kernels.tpu.flash_attention import bind_packed_attention

        self.window_size = config.window_size
        self.packed_attention = bind_packed_attention(window_size=config.window_size)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_metadata: torch.Tensor,
        score_mod=None,
        scale: float | None = None,
        enable_gqa: bool = False,
        out_transform=None,
    ) -> torch.Tensor:
        if score_mod is not None:
            raise NotImplementedError("the TPU flash attention takes no score_mod")
        return self.packed_attention(
            q, k, v, attention_metadata, sinks=_local_attention_sinks(out_transform, q.shape[1]), scale=scale
        )


class NeuronFlashInnerAttention(InnerAttention):
    """torchtitan's inner attention on the nkilib flash kernels; its metadata is each token's segment id."""

    @dataclass(kw_only=True, slots=True)
    class Config(_SegmentIdsConfig):
        @property
        def is_full_attention(self) -> bool:
            return True

    def __init__(self, config: Config) -> None:
        super().__init__()
        # imported here, eagerly and on neuron only: it needs nkilib and torch_neuronx
        from miles.kernels.neuron.flash_attention import packed_causal_attention

        self.packed_causal_attention = packed_causal_attention

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_metadata: torch.Tensor,
        score_mod=None,
        scale: float | None = None,
        enable_gqa: bool = False,
        out_transform=None,
    ) -> torch.Tensor:
        if score_mod is not None or out_transform is not None:
            raise NotImplementedError("the Neuron flash attention takes no score_mod or out_transform")
        # torchtitan passes [tokens, heads, dim]; the kernels take [heads, tokens, dim] and run GQA themselves
        out_HTD, _ = self.packed_causal_attention(
            q.transpose(0, 1),
            k.transpose(0, 1),
            v.transpose(0, 1),
            attention_metadata,
            scale if scale is not None else q.shape[-1] ** -0.5,
        )
        return out_HTD.transpose(0, 1)


class UlyssesTpuFlashInnerAttention(Ulysses, TpuFlashInnerAttention):
    """TpuFlashInnerAttention under Ulysses CP: all-to-alls trade the token shard for a head shard around the kernel,
    which then sees the whole sequence and its global segment ids."""

    @dataclass(kw_only=True, slots=True)
    class Config(Ulysses.Config, TpuFlashInnerAttention.Config):
        all_gather_exchange: bool = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.all_gather_exchange = config.all_gather_exchange

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        group = spmd_mesh_group(MeshAxisName.CP)
        # [tokens / cp, heads, dim] -> [tokens, heads / cp, dim]
        q, k, v = (_cp_exchange(x, group, 1, 0, all_gather=self.all_gather_exchange) for x in (q, k, v))
        out = super().forward(q, k, v, **kwargs)
        return _cp_exchange(out, group, 0, 1, all_gather=self.all_gather_exchange)


class KVRepeatUlyssesTpuFlashInnerAttention(CPInnerAttention, TpuFlashInnerAttention):
    """UlyssesTpuFlashInnerAttention for fewer key/value heads than CP ranks: each key/value head is repeated until
    they divide, so every rank receives the ones its query heads read, and autograd sums the copies' gradients.

    Not an `Ulysses` subclass: torchtitan's validation requires an `Ulysses` attention's key/value heads to divide.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config, TpuFlashInnerAttention.Config):
        all_gather_exchange: bool = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.all_gather_exchange = config.all_gather_exchange

    @staticmethod
    def prepare_cp_metadata(attention_metadata: torch.Tensor, *, permutation: torch.Tensor | None) -> torch.Tensor:
        if permutation is not None:
            raise ValueError("head-parallel context parallelism needs contiguous token shards, not a permutation")
        return attention_metadata

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        group = spmd_mesh_group(MeshAxisName.CP)
        repeat = _kv_head_repeat(k.shape[1], group.size())
        k, v = (x.repeat_interleave(repeat, dim=1) for x in (k, v))
        q, k, v = (_cp_exchange(x, group, 1, 0, all_gather=self.all_gather_exchange) for x in (q, k, v))
        out = super().forward(q, k, v, **kwargs)
        return _cp_exchange(out, group, 0, 1, all_gather=self.all_gather_exchange)


def _kv_head_repeat(n_kv_heads: int, cp: int) -> int:
    """How often each key/value head is repeated so that `cp` ranks get whole ones: 1 when they already divide."""
    return cp // math.gcd(n_kv_heads, cp)


# this rank's CP rank as an int64 [1] tensor, set once by the trainer. Module-level so torch.compile lifts it as a graph
# input: every CP rank then compiles one program, where a Python int would bake the rank into each rank's own program
_cp_rank_I: torch.Tensor | None = None


def set_cp_rank(rank: int, device: torch.device) -> None:
    global _cp_rank_I
    _cp_rank_I = torch.tensor([rank], dtype=torch.int64, device=device)


def _cp_rank() -> torch.Tensor:
    if _cp_rank_I is None:
        raise RuntimeError(
            "a context-parallel forward ran before set_cp_rank() was called in this process (TitanTrainer does it "
            "at construction; a probe or test has to call it itself)"
        )
    return _cp_rank_I


def _cp_local_share(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """This CP rank's slice of a per-head parameter every rank holds whole; its gradient reaches only this slice, and
    the data-parallel gradient reduction sums the ranks' slices."""
    chunks = x.reshape(group.size(), x.shape[0] // group.size(), *x.shape[1:])
    return chunks.index_select(0, _cp_rank()).squeeze(0)


def _cp_exchange(
    x: torch.Tensor, group: dist.ProcessGroup, split_dim: int, concat_dim: int, *, all_gather: bool
) -> torch.Tensor:
    """Split `split_dim` across the group's ranks and concatenate what they send along `concat_dim`.

    A functional collective with equal splits: torch_tpu lowers it inside a compiled block, where Ulysses'
    `spmd.redistribute` (an autograd.Function Dynamo does not trace) cannot run. `all_gather` (--titan-cp-exchange
    all_gather) gathers every rank's whole tensor and keeps this rank's slice: the same result for CP times the
    received bytes.
    """
    size = group.size()
    shape = list(x.shape)
    if all_gather:
        received = funcol.all_gather_tensor_autograd(x.unsqueeze(0).contiguous(), 0, group)
    else:
        chunks = x.reshape(*shape[:split_dim], size, shape[split_dim] // size, *shape[split_dim + 1 :])
        received = funcol.all_to_all_single_autograd(chunks.movedim(split_dim, 0).contiguous(), None, None, group)
    # eager funcol returns an AsyncCollectiveTensor; a traced one is already waited, and torch_tpu rejects a second wait
    if isinstance(received, funcol.AsyncCollectiveTensor):
        received = received.wait()
    if all_gather:
        share = shape[split_dim] // size
        dim = split_dim + 1
        blocks = received.reshape(*received.shape[:dim], size, share, *received.shape[dim + 1 :])
        received = blocks.index_select(dim, _cp_rank()).squeeze(dim)
    shape[split_dim] //= size
    shape[concat_dim] *= size
    return received.movedim(0, concat_dim).reshape(shape)


@dataclass(kw_only=True, slots=True)
class FullRematKeepingUlyssesAttention(ActivationRematConfig):
    """torchtitan's FullActivationRematConfig, except that blocks whose attention runs Ulysses around the TPU flash
    kernel retain that inner attention: replaying it (exchange + kernel + exchange) in backward never finished on
    TPU. Without such blocks it is FullActivationRematConfig."""

    save_regions: list[str] = field(default_factory=list)

    def apply(self, model, **kwargs) -> None:
        ActivationRematConfig.apply(self, model, **kwargs)
        ulysses = (UlyssesTpuFlashInnerAttention, KVRepeatUlyssesTpuFlashInnerAttention)
        blocks = list(model.get_submodule("layers").children())
        kept = [block for block in blocks if any(isinstance(module, ulysses) for module in block.modules())]
        for block in kept:
            block.configure_remat_regions(["*.inner_attention"], self.recompute_regions)
        # logged at every CP degree: a CP 1 run (nothing retained) and a CP > 1 run do not share a remat policy
        logger.info(
            "remat: %d of %d blocks retain their Ulysses attention region (*.inner_attention)", len(kept), len(blocks)
        )


def _full_remat_config() -> ActivationRematConfig:
    # the TPU flash kernel's replay is the one region full remat cannot replay; every other platform replays all
    if current_platform.titan_cp_retains_flash_attention:
        return FullRematKeepingUlyssesAttention()
    return FullActivationRematConfig()


def _check_heads_divide_across_cp(model: BaseModel.Config, *, cp: int, tp: int) -> bool:
    """Ulysses splits each rank's heads (a tensor-parallel share of them) across the CP ranks.

    Returns whether some attention's key/value heads must be repeated to divide (`_kv_head_repeat`).
    """
    if isinstance(model, GptOssModel.Config):
        raise NotImplementedError(
            "GPT-OSS does not support Ulysses context parallelism on TPU because its per-head sinks are not sharded over CP."
        )
    shards = tp * cp
    repeats_kv_heads = False
    for layer in model.layers:
        for _, attention, _, _ in layer.traverse(Attention.Config):
            if isinstance(attention, LinearAttention.Config):
                continue
            n_kv_heads = (
                getattr(attention, "n_kv_heads", None)  # config-access-exempt: MLA attention has no n_kv_heads
                or attention.n_heads
            )
            # a repeat must keep each query head reading one key/value head; a TP shard of them is not repeated
            can_repeat = tp == 1 and (attention.n_heads // n_kv_heads) % _kv_head_repeat(n_kv_heads, cp) == 0
            if attention.n_heads % shards or (n_kv_heads % shards and not can_repeat):
                raise ValueError(
                    f"Ulysses context parallelism shards attention heads across {tp} TP x {cp} CP ranks; "
                    f"{attention.n_heads} query and {n_kv_heads} key/value heads do not divide by {shards}"
                )
            repeats_kv_heads |= n_kv_heads % shards != 0
        for _, gated_delta, _, _ in layer.traverse(GDN.Config):
            n_key_heads = gated_delta.in_proj_q.out_features // gated_delta.key_head_dim
            if n_key_heads % cp or gated_delta.n_heads % cp:
                raise ValueError(
                    f"context parallelism shards the gated delta-net heads across {cp} CP ranks; "
                    f"{n_key_heads} key and {gated_delta.n_heads} value heads do not divide by {cp}"
                )
    return repeats_kv_heads


def _check_gated_delta_runs_without_tp(model: BaseModel.Config, *, tp: int) -> None:
    """The TPU gated delta-net replaces `InnerGDN` without its head-parallel sharding, so each rank needs every head."""
    # TODO: carry InnerGDN's sharding config over to the replacement and test it with TP > 1
    gated_delta = (TpuGatedDeltaInnerAttention.Config, TpuKimiDeltaInnerAttention.Config)
    if tp > 1 and any(
        True for layer in model.layers for kind in gated_delta for _ in layer.traverse(kind, recurse=True)
    ):
        raise ValueError(
            f"--tensor-model-parallel-size {tp}: the TPU gated delta-net layers do not shard their heads across "
            "tensor-parallel ranks yet; use --tensor-model-parallel-size 1"
        )


class TpuGatedDeltaInnerAttention(InnerAttention):
    """torchtitan's `InnerGDN` (short convs, decay gate, delta rule) on miles.kernels.tpu, without attn_gym."""

    @dataclass(kw_only=True, slots=True)
    class Config(_SegmentIdsConfig):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__()
        # patches torch's scan dispatch, so only for a model with these layers
        from miles.kernels.tpu.gated_delta_rule import allow_scan_in_selective_checkpoint, packed_gated_delta_net

        allow_scan_in_selective_checkpoint()
        self.packed_gated_delta_net = packed_gated_delta_net

    def forward(
        self,
        query_TC: torch.Tensor,
        key_TC: torch.Tensor,
        value_TC: torch.Tensor,
        a_TH: torch.Tensor,
        b_TH: torch.Tensor,
        conv_q_weight_C1W: torch.Tensor,
        conv_k_weight_C1W: torch.Tensor,
        conv_v_weight_C1W: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_H: torch.Tensor,
        *,
        key_head_dim: int,
        value_head_dim: int,
        attention_metadata: torch.Tensor,
    ) -> torch.Tensor:
        return self.packed_gated_delta_net(
            query_TC,
            key_TC,
            value_TC,
            a_TH,
            b_TH,
            (conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W),
            A_log_H,
            dt_bias_H,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            segment_ids=attention_metadata,
        )


class UlyssesTpuGatedDeltaInnerAttention(Ulysses, TpuGatedDeltaInnerAttention):
    """TpuGatedDeltaInnerAttention under CP, head-parallel as Ulysses is for attention: the convolutions and the
    recurrence run in order through whole sequences, so all-to-alls trade the token shard for a head shard (whole key
    heads and the value heads that read them) and the kernel runs every token with this rank's per-head parameters.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Ulysses.Config, TpuGatedDeltaInnerAttention.Config):
        all_gather_exchange: bool = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.all_gather_exchange = config.all_gather_exchange

    def forward(
        self,
        query_TC: torch.Tensor,
        key_TC: torch.Tensor,
        value_TC: torch.Tensor,
        a_TH: torch.Tensor,
        b_TH: torch.Tensor,
        conv_q_weight_C1W: torch.Tensor,
        conv_k_weight_C1W: torch.Tensor,
        conv_v_weight_C1W: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_H: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        group = spmd_mesh_group(MeshAxisName.CP)
        # [tokens / cp, channels] -> [tokens, channels / cp]; channels are head-major
        tokens = (
            _cp_exchange(x, group, 1, 0, all_gather=self.all_gather_exchange)
            for x in (query_TC, key_TC, value_TC, a_TH, b_TH)
        )
        params = (
            _cp_local_share(x, group)
            for x in (conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W, A_log_H, dt_bias_H)
        )
        out_THV = super().forward(*tokens, *params, **kwargs)
        # [tokens, value heads / cp, dim] -> [tokens / cp, value heads, dim]
        return _cp_exchange(out_THV, group, 0, 1, all_gather=self.all_gather_exchange)


class TpuKimiDeltaInnerAttention(InnerAttention):
    """Kimi's per-channel bounded forget gate with the same packed recurrence and backward as GDN."""

    @dataclass(kw_only=True, slots=True)
    class Config(_SegmentIdsConfig):
        lower_bound: float

    def __init__(self, config: Config) -> None:
        super().__init__()
        # Defer the TPU scan hooks until a model actually builds this attention.
        from miles.kernels.tpu.gated_delta_rule import allow_scan_in_selective_checkpoint, gated_delta_rule, short_conv

        allow_scan_in_selective_checkpoint()
        self.gated_delta_rule = gated_delta_rule
        self.short_conv = short_conv
        self.lower_bound = config.lower_bound

    def forward(
        self,
        query_TC,
        key_TC,
        value_TC,
        raw_gate_THK,
        raw_beta_TH,
        conv_q_weight_C1W,
        conv_k_weight_C1W,
        conv_v_weight_C1W,
        A_log_H,
        dt_bias_HK,
        *,
        attention_metadata,
    ):
        def conv(x, weight):
            return self.short_conv(x, weight, segment_ids=attention_metadata).reshape_as(raw_gate_THK)

        rate = A_log_H.float().exp()[:, None]
        g = self.lower_bound * torch.sigmoid(rate * (raw_gate_THK.float() + dt_bias_HK.float()))
        return self.gated_delta_rule(
            conv(query_TC, conv_q_weight_C1W),
            conv(key_TC, conv_k_weight_C1W),
            conv(value_TC, conv_v_weight_C1W),
            g,
            raw_beta_TH.float().sigmoid(),
            segment_ids=attention_metadata,
            chunk_size=16,
            log_decay_lower_bound=self.lower_bound,
        )


class NeuronRoutedExperts(RoutedExperts):
    """`RoutedExperts` on the NKI blockwise kernels (miles.kernels.neuron); the token dispatcher is not used.

    Keeps torchtitan's `w13` [E, 2, F, D] / `w2` [E, D, F], so checkpoints, the HF adapter and weight sync are
    unchanged; each forward copies them into the kernel's layout.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        def __post_init__(self) -> None:
            RoutedExperts.Config.__post_init__(self)
            if not isinstance(self.activation_fn, SwiGLU.Config) or self.output_postprocess is not None:
                raise NotImplementedError("the NKI MoE kernels compute SwiGLU experts with no output postprocess")

        @classmethod
        def from_routed_experts(cls, config: RoutedExperts.Config) -> "NeuronRoutedExperts.Config":
            return cls(
                **{
                    field.name: getattr(config, field.name)  # config-access-exempt: copies every dataclass field
                    for field in fields(config)
                }
            )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # imported here, eagerly and on neuron only: it needs nkilib and torch_neuronx
        from miles.kernels.neuron.routed_experts import routed_experts

        self.routed_experts = routed_experts

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # padding rows are computed like real tokens, as RoutedExperts does
        del num_local_tokens_per_expert_E, padding_mask_T
        masked_scores_TE = torch.zeros(
            x_TD.shape[0], self.w13.weight.shape[0], dtype=topk_scores_TK.dtype, device=topk_scores_TK.device
        ).scatter(1, topk_expert_ids_TK.to(torch.int64), topk_scores_TK)
        output_TD = self.routed_experts(
            x_TD.bfloat16(),
            masked_scores_TE,
            self.w13.weight.bfloat16().permute(0, 3, 1, 2).contiguous(),
            self.w2.weight.bfloat16().transpose(1, 2).contiguous(),
            topk_expert_ids_TK.shape[1],
        )
        return output_TD.type_as(x_TD)


# the NKI blockwise MoE kernels take a multiple of this many tokens a call
_NEURON_MOE_TOKEN_MULTIPLE = 8192


def _use_neuron_routed_experts(model: BaseModel.Config, *, seq_len: int) -> None:
    for layer in model.layers:
        for _, experts, parent, field_name in layer.traverse(RoutedExperts.Config, recurse=True):
            # every microbatch pads to --seq-length (static shapes)
            if seq_len % _NEURON_MOE_TOKEN_MULTIPLE:
                raise ValueError(
                    f"--seq-length {seq_len} must be a multiple of {_NEURON_MOE_TOKEN_MULTIPLE} for MoE on neuron: "
                    "its MoE kernels take that many tokens a call"
                )
            setattr(parent, field_name, NeuronRoutedExperts.Config.from_routed_experts(experts))


def _replace_inner_attention(model: BaseModel.Config) -> None:
    """Swap in inner attentions keyed on segment ids, for platforms without sparse FlexAttention or attn_gym."""
    replacements: dict[type[InnerAttention.Config], Callable[[InnerAttention.Config], InnerAttention.Config]] = (
        {
            FlexInnerAttention.Config: lambda _: TpuFlashInnerAttention.Config(),
            SlidingWindowFlexInnerAttention.Config: lambda inner: TpuFlashInnerAttention.Config(
                window_size=inner.window_size
            ),
            InnerGDN.Config: lambda _: TpuGatedDeltaInnerAttention.Config(),
            InnerKDA.Config: lambda inner: TpuKimiDeltaInnerAttention.Config(lower_bound=inner.kernel.lower_bound),
        }
        if platforms.IS_TPU
        else {FlexInnerAttention.Config: lambda _: NeuronFlashInnerAttention.Config()}
    )
    for layer in model.layers:
        for _, inner, parent, field_name in layer.traverse(InnerAttention.Config, recurse=True):
            # MLA wraps the attention kernel it runs
            if isinstance(inner, MLAAttention.Config):
                continue
            replacement = replacements.get(type(inner))
            if replacement is None:
                raise ValueError(
                    f"on {platforms.current_platform.device_type} {type(inner).__qualname__} has no replacement; "
                    f"only {', '.join(c.__qualname__ for c in replacements)} do"
                )
            setattr(parent, field_name, replacement(inner))


def _without_multimodal_encoders(model: BaseModel.Config) -> BaseModel.Config:
    """The language model alone, for where the encoders cannot train (`--multimodal-keys` is refused there).

    torchtitan runs each encoder on dummy inputs every step even without images; on TPU the encoder's FlexAttention
    recompiles every step and torch_remat's eager replay of its recompute aborts.
    """
    # TODO(multimodal on TPU): give the encoders' attention a TPU kernel and a replayable recompute, then keep them
    model_cls = type(model)._owner
    if not issubclass(model_cls, MultimodalModel):
        return model
    language_model = copy.copy(model)
    for encoder_fqn in model_cls.multimodal_encoder_fqns:
        setattr(language_model, encoder_fqn, None)
    return language_model


# not FreezeMoERoutingTransform: it also freezes the router gate, which RL trains
def _disable_load_balancing(model: BaseModel.Config) -> None:
    for _, moe, _, _ in model.traverse(MoE.Config):
        moe.router.aux_loss = None
        moe.freeze_expert_bias = True


def _parallelism_config(args: TrainerConfig) -> ParallelismConfig:
    return ParallelismConfig(
        data_parallel_replicate_degree=args.backend.dp_replicate_size,
        tensor_parallel_degree=args.backend.tensor_model_parallel_size,
        pipeline_parallel_degree=args.backend.pipeline_model_parallel_size,
        context_parallel_degree=args.backend.context_parallel_size,
        expert_parallel_degree=args.backend.expert_model_parallel_size,
        num_pp_microbatches=_num_pipeline_microbatches(args),
        # --titan-fsdp-gather-once: one all-gather per pass and one reduce-scatter per step, holding full params and grads
        fsdp_reshard_after_forward="never" if args.backend.titan_fsdp_gather_once else "default",
        fsdp_defer_gradient_reduction=args.backend.titan_fsdp_gather_once,
    )


def _num_pipeline_microbatches(args: TrainerConfig) -> int:
    model_parallel_size = (
        args.backend.tensor_model_parallel_size
        * args.backend.pipeline_model_parallel_size
        * args.backend.context_parallel_size
    )
    dp_size = dist.get_world_size() // model_parallel_size
    if args.backend.pipeline_model_parallel_size > 1 and args.backend.global_batch_size % (
        dp_size * args.backend.micro_batch_size
    ):
        raise ValueError(
            f"--global-batch-size {args.backend.global_batch_size} must be a multiple of dp * micro_batch_size "
            f"({dp_size} * {args.backend.micro_batch_size}) under pipeline parallelism"
        )
    return max(args.backend.global_batch_size // dp_size // args.backend.micro_batch_size, 1)


def _optim_config(args: TrainerConfig) -> Optim.Config:
    if args.backend.lr_decay_style == "constant":
        lr_scheduler = LRSchedulersContainer.Config(warmup_steps=args.backend.lr_warmup_iters, min_lr_factor=1.0)
    else:
        lr_scheduler = LRSchedulersContainer.Config(
            warmup_steps=args.backend.lr_warmup_iters,
            decay_type=args.backend.lr_decay_style,
            min_lr_factor=args.backend.min_lr / args.backend.lr,
        )
    adamw = AdamW.Config(
        pattern=r".*",
        lr=args.backend.lr,
        betas=(args.backend.adam_beta1, args.backend.adam_beta2),
        eps=args.backend.adam_eps,
        weight_decay=args.backend.weight_decay,
    )
    return Optim.Config(
        optimizer=OptimizersContainer.Config(optimizers=[adamw]),
        lr_scheduler=lr_scheduler,
        max_norm=args.backend.clip_grad,
    )


def _checkpointer_config(args: TrainerConfig, *, dump_subdir: str, with_lora: bool) -> TiedCheckpointManager.Config:
    resume_from = latest_torchtitan_step_dir(args.backend.load, dump_subdir)
    if with_lora:
        _assert_lora_not_resumed_by_checkpointer(args, dump_subdir, resume_from)
        resume_from = None
    # torchtitan writes last-step saves synchronously
    save_mode = dict(async_mode="async", interval=1) if args.backend.async_save else dict(async_mode="disabled")
    if resume_from is None:
        return TiedCheckpointManager.Config(
            last_save_model_only=False, initial_load_model_only=True, initial_load_in_hf=True, **save_mode
        )
    return TiedCheckpointManager.Config(
        last_save_model_only=False,
        initial_load_path=resume_from,
        initial_load_model_only=False,
        initial_load_in_hf=False,
        **save_mode,
    )


def _assert_lora_not_resumed_by_checkpointer(args: TrainerConfig, dump_subdir: str, load_step: str | None) -> None:
    # torchtitan's checkpointer resumes from the latest step dir under --save whatever initial_load_path says
    save_step = latest_torchtitan_step_dir(args.backend.save, dump_subdir)
    if save_step:
        raise ValueError(
            f"--save holds the torchtitan checkpoint {save_step}, which torchtitan's checkpointer would resume from "
            f"on its own: move {save_step} out of --save and pass its new path as --lora-adapter-path"
        )
    if args.lora_adapter_path is not None:
        return
    # a restart without --lora-adapter-path would start fresh: from the base model, overwriting any adapters
    if load_step:
        raise ValueError(
            f"--load holds the torchtitan checkpoint {load_step}, which LoRA does not resume from: resume it with "
            f"--lora-adapter-path {load_step}"
        )
    for flag, root in (("--load", args.backend.load), ("--save", args.backend.save)):
        if root and any(Path(root).glob("iter_*/adapter")):
            raise ValueError(
                f"{flag} {root} holds LoRA adapter checkpoints (iter_*/adapter): resume one with "
                f"--lora-adapter-path, or point {flag} elsewhere"
            )


def _compile_backend() -> str | None:
    platform = platforms.current_platform
    # a static-shape platform (TPU) compiles each block: eager runs every op as its own program
    if platform.dynamic_shapes:
        return None
    return platform.compile_backend


def _prepare_blocks_for_compile(model: BaseModel.Config) -> None:
    # the compiled blocks trace these regions in; compiled alone they would take inductor options
    model.local_compile_regions = []
    # a traced backward cannot add a weight gradient into .grad in place
    for layer in model.layers:
        for _, linear, _, _ in layer.traverse(Linear.Config):
            linear.inplace_wgrad_accum = False


def build_trainer_config(
    args: TrainerConfig,
    *,
    hf_assets_path: str,
    lr_total_steps: int,
    dump_subdir: str,
    with_lora: bool = False,
) -> TitanTrainer.Config:
    if args.backend.optimizer != "adam":
        raise ValueError(f"torchtitan backend supports --optimizer adam, got {args.backend.optimizer!r}")

    params_on_device = args.backend.titan_params_on_device
    hf_config = load_hf_config(hf_assets_path)
    ties_embeddings = hf_config.tie_word_embeddings
    if ties_embeddings and args.backend.pipeline_model_parallel_size > 1:
        raise ValueError(
            "the checkpoint ties lm_head to the embedding, which torchtitan cannot do across pipeline "
            "stages: it would train a separate lm_head that the HF export then has no tensor to ship "
            "into. Use --pipeline-model-parallel-size 1 or an untied checkpoint."
        )
    if args.backend.titan_fp8_recipe is not None:
        quant_config = hf_config.to_dict().get("quantization_config")
        if isinstance(quant_config, dict):
            raise ValueError(
                f"--hf-checkpoint {hf_assets_path} is pre-quantized "
                f"(quant_method={quant_config.get('quant_method')!r}); --titan-fp8-recipe trains BF16 weights with "
                "dynamic rowwise FP8 GEMMs and exports BF16 weights over ICI, so pass an unquantized BF16 checkpoint "
                "(and serve it with --quantization fp8 --tpu-fp8-runtime channelwise)"
            )

    parallelism = _parallelism_config(args)
    model = build_model_config(args, parallelism=parallelism, hf_assets_path=hf_assets_path)
    get_weight_transfer_protocol_class(args).validate_model_config(resolve_weight_transfer_protocol_args(args), model)
    model.enable_weight_tying = ties_embeddings
    if ties_embeddings:
        logger.info("Checkpoint ties lm_head to the embedding; excluding lm_head.weight from the HF export")
    if args.backend.titan_fp8_recipe is not None:
        float8.apply_float8_to_model_config(
            model,
            recipe_name=args.backend.titan_fp8_recipe,
            filter_fqns=args.backend.titan_fp8_filter_fqns,
            tp_degree=parallelism.tensor_parallel_degree,
        )
    if with_lora:
        model = lora.convert_model_config(
            model, hf_targets=args.hf_lora_targets, rank=args.lora_rank, alpha=args.lora_alpha
        )
    compile_backend = _compile_backend()
    if compile_backend is not None:
        _prepare_blocks_for_compile(model)

    # the checkpoint keeps the encoders' layout, so its adapter is built from the full config
    trained_model = (
        model if platforms.current_platform.trains_multimodal_encoders else _without_multimodal_encoders(model)
    )
    return TitanTrainer.Config(
        model=trained_model,
        checkpoint_model=model,
        hf_assets_path=hf_assets_path,
        compile_backend=compile_backend,
        true_on_policy=args.true_on_policy_mode,
        params_on_device=params_on_device,
        output_dir=os.path.join(
            args.backend.save or tempfile.mkdtemp(prefix="miles-torchtitan-"), "torchtitan", dump_subdir
        ),
        parallelism=parallelism,
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=args.backend.seq_length,
            max_context_length=args.backend.seq_length,
            mixed_precision_reduce=args.backend.titan_fsdp_reduce_dtype,
            steps=max(lr_total_steps, 1),
            enable_cpu_offload=args.backend.optimizer_cpu_offload and not params_on_device,
            disable_cuda_graphs=True,
        ),
        optim=_optim_config(args),
        checkpointer=_checkpointer_config(args, dump_subdir=dump_subdir, with_lora=with_lora),
        activation_remat=_full_remat_config() if args.backend.gradient_checkpointing else None,
        loss=RLLossAdapter.Config(),
        debug=DebugConfig(seed=args.backend.seed, distinct_seed_mesh_axes=["pp", "dp_shard"]),
    )
