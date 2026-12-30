import argparse
import copy
import functools
import logging
import os
import re
import sys
from argparse import Namespace
from typing import Any, ClassVar, Literal

import pydantic
import yaml

from miles.backends.training_utils.checkpoint.tracker import find_tracked_checkpoint
from miles.utils.args.custom_function import resolve_custom_function_overrides
from miles.utils.args.enhanced_argparse_namespace import EnhancedArgparseNamespace, SerializableConfigDict
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.megatron_args_utils import compute_trainer_num_cells
from miles.utils.msc_utils import is_msc_path, join_storage_path, storage_is_dir
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.argv_utils import coerce_dict_to_args, declared_arg_dests
from miles.utils.workers.naming import DNS_LABEL_PATTERN, TRAINER_ID_MAX_LENGTH

logger = logging.getLogger(__name__)


# ---------------------------- constants -----------------------------

ACTOR_ROLE = "actor"
CRITIC_ROLE = "critic"
DEFAULT_MODEL_ROLE = ACTOR_ROLE
TrainerRole = Literal["actor", "critic"]
TRAINER_CHECKPOINT_DIRNAME = "trainers"
MODEL_ID_PATTERN = re.compile(rf"\A{DNS_LABEL_PATTERN}\Z")
RESERVED_MODEL_ID = "eval"

PER_POLICY_ARGS: frozenset[str] = frozenset(
    {
        "hf_checkpoint",
        "ref_load",
        "megatron_to_hf_mode",
        "optimizer",
        "lr",
        "min_lr",
        "lr_decay_style",
        "lr_warmup_iters",
        "lr_warmup_fraction",
        "weight_decay",
        "adam_beta1",
        "adam_beta2",
        "clip_grad",
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "sequence_parallel",
        "global_batch_size",
        "micro_batch_size",
        "max_tokens_per_gpu",
        "use_dynamic_batch_size",
        "advantage_estimator",
        "use_kl_loss",
        "kl_loss_coef",
        "kl_loss_type",
        "entropy_coef",
        "eps_clip",
        "eps_clip_high",
    }
)

MODEL_DEFINITION_ARGS: frozenset[str] = frozenset(
    {
        "activation_func_clamp_value",
        "add_bias_linear",
        "add_qkv_bias",
        "apply_layernorm_1p",
        "attention_dropout",
        "attention_output_gate",
        "attention_softmax_in_fp32",
        "beta_fast",
        "beta_slow",
        "custom_model_provider_path",
        "dsa_indexer_head_dim",
        "dsa_indexer_n_heads",
        "dsa_indexer_topk",
        "dsv4_compress_ratios",
        "dsv4_compress_rope_theta",
        "dsv4_hc_mult",
        "dsv4_hc_sinkhorn_iters",
        "dsv4_n_hash_layers",
        "dsv4_o_groups",
        "dsv4_o_lora_rank",
        "dsv4_window_size",
        "enable_experimental",
        "experimental_attention_variant",
        "ffn_hidden_size",
        "group_query_attention",
        "hidden_dropout",
        "hidden_size",
        "kv_channels",
        "kv_lora_rank",
        "layernorm_epsilon",
        "make_vocab_size_divisible_by",
        "max_position_embeddings",
        "moe_aux_loss_coeff",
        "moe_ffn_hidden_size",
        "moe_grouped_gemm",
        "moe_latent_size",
        "moe_layer_freq",
        "moe_permute_fusion",
        "moe_router_bias_update_rate",
        "moe_router_dtype",
        "moe_router_enable_expert_bias",
        "moe_router_group_topk",
        "moe_router_load_balancing_type",
        "moe_router_num_groups",
        "moe_router_pre_softmax",
        "moe_router_score_function",
        "moe_router_topk",
        "moe_router_topk_scaling_factor",
        "moe_shared_expert_gate",
        "moe_shared_expert_intermediate_size",
        "moe_token_dispatcher_type",
        "moe_token_drop_policy",
        "mscale",
        "mscale_all_dim",
        "mtp_num_layers",
        "multi_latent_attention",
        "no_moe_permute_fusion",
        "norm_epsilon",
        "normalization",
        "num_attention_heads",
        "num_experts",
        "num_layers",
        "num_query_groups",
        "original_max_position_embeddings",
        "position_embedding_type",
        "post_mlp_layernorm",
        "post_self_attn_layernorm",
        "q_lora_rank",
        "qk_head_dim",
        "qk_layernorm",
        "qk_pos_emb_head_dim",
        "rope_type",
        "rotary_base",
        "rotary_interleaved",
        "rotary_percent",
        "rotary_scaling_factor",
        "seq_length",
        "softmax_type",
        "spec",
        "swiglu",
        "untie_embeddings_and_output_weights",
        "use_rope_scaling",
        "use_rotary_position_embeddings",
        "v_head_dim",
        "vocab_size",
        "window_attn_skip_freq",
        "window_size",
    }
)


# ---------------------------- raw config -----------------------------


class _RawMegatronTrainerConfig(FrozenStrictBaseModel):
    model_id: str
    role: TrainerRole = DEFAULT_MODEL_ROLE
    trainer_id: str | None = None
    overrides: dict[str, Any] = {}


class _RawMegatronConfig(FrozenStrictBaseModel):
    trainers: list[_RawMegatronTrainerConfig] = pydantic.Field(
        validation_alias=pydantic.AliasChoices("trainers", "megatron")
    )

    @classmethod
    def from_file_arg(cls, value: str) -> "_RawMegatronConfig":
        return cls.model_validate(yaml.safe_load(resolve_file_arg(value)))


# ---------------------------- resolved config -----------------------------


class MegatronArgsNamespace(EnhancedArgparseNamespace):
    backend_name: Literal["megatron"]
    _mutable_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "ckpt_format",
            "ckpt_step",
            "consumed_train_samples",
            "consumed_valid_samples",
            "finetune",
            "load",
            "lr_decay_iters",
            "model_type",
            "modelopt_enabled",
            "no_load_optim",
            "no_load_rng",
            "padded_vocab_size",
            "pretrained_checkpoint",
            "rank",
            # swapped per save by _megatron_saving_into
            "save",
            "skipped_train_samples",
            "train_iters",
            "vocab_size",
            "world_size",
        }
    )

    def __init__(self, *, backend_name: Literal["megatron"] = "megatron", **values: Any) -> None:
        assert backend_name == "megatron", f"Invalid Megatron backend name: {backend_name!r}"
        super().__init__(backend_name=backend_name, **values)


class MegatronTrainerConfig(FrozenStrictBaseModel):
    trainer_id: str
    model_id: str | None
    role: TrainerRole
    actor_index: int | None
    overrides: dict[str, Any]

    @classmethod
    def resolve(cls, raw: _RawMegatronTrainerConfig, *, actor_index: int) -> "MegatronTrainerConfig":
        return cls(
            trainer_id=raw.trainer_id if raw.trainer_id is not None else f"{raw.model_id}-{raw.role}",
            model_id=raw.model_id,
            role=raw.role,
            actor_index=actor_index,
            overrides=_resolve_overrides(raw.overrides, model_id=raw.model_id),
        )


class MegatronConfig(FrozenStrictBaseModel):
    trainers: list[MegatronTrainerConfig]
    base_args: SerializableConfigDict = {}

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        from megatron.training.arguments import add_megatron_arguments

        add_megatron_arguments(parser)

    @pydantic.model_validator(mode="after")
    def _validate_ids(self) -> "MegatronConfig":
        _assert_valid_ids(self.model_ids, kind="model")
        _assert_no_reserved_model_id(self.model_ids)
        _assert_valid_trainer_ids([t.trainer_id for t in self.trainers])
        return self

    @pydantic.model_validator(mode="after")
    def _validate_one_actor_per_model(self) -> "MegatronConfig":
        actor_model_ids = [t.model_id for t in self.trainers if t.role == ACTOR_ROLE]
        assert len(set(actor_model_ids)) == len(actor_model_ids), (
            f"--megatron-config declares several actors for the same model id ({actor_model_ids}); the run "
            f"keys its trainers by model id, so all but the last one would be launched and then ignored"
        )
        return self

    @property
    def model_ids(self) -> list[str]:
        return list(dict.fromkeys(t.model_id for t in self.trainers if t.model_id is not None))

    @property
    def leader_model_id(self) -> str | None:
        return self.trainers[0].model_id

    @property
    def is_multi_policy(self) -> bool:
        return len(set(self.model_ids)) > 1

    def get(self, model_id: str) -> MegatronTrainerConfig:
        for trainer in self.trainers:
            if trainer.model_id == model_id:
                return trainer
        raise KeyError(f"Unknown trainer model id {model_id!r}, known ids: {self.model_ids}")


def resolve_megatron_config(args: Namespace, *, base_args: dict[str, Any]) -> MegatronConfig:
    return MegatronConfig(trainers=_compute_trainers(args), base_args=base_args)


def _compute_trainers(args: Namespace) -> list[MegatronTrainerConfig]:
    if (raw := _resolve_raw_megatron_config(args.megatron_config)) is None:
        trainers = [
            MegatronTrainerConfig(trainer_id=ACTOR_ROLE, model_id=None, role=ACTOR_ROLE, actor_index=0, overrides={})
        ]
    else:
        _assert_no_declared_critic(raw)
        trainers = [MegatronTrainerConfig.resolve(raw=t, actor_index=i) for i, t in enumerate(raw.trainers)]
        assert trainers, "--megatron-config must declare at least one trainer"

    if args.use_critic:
        assert (
            len({trainer.model_id for trainer in trainers}) == 1
        ), "training several policy models does not support --use-critic"
        trainers = [*trainers, _compute_critic_trainer(args, policy=trainers[0])]

    return trainers


def _compute_critic_trainer(args: Namespace, *, policy: MegatronTrainerConfig) -> MegatronTrainerConfig:
    model_id = policy.model_id
    return MegatronTrainerConfig(
        trainer_id=CRITIC_ROLE if model_id is None else f"{model_id}-{CRITIC_ROLE}",
        model_id=model_id,
        role=CRITIC_ROLE,
        actor_index=None,
        overrides={**policy.overrides, **_compute_critic_overrides(args)},
    )


def _compute_critic_overrides(args: Namespace) -> dict[str, Any]:
    overrides = {
        "kl_coef": 0,
        "use_opd": False,
        "disable_param_buffers_cpu_backup": False,
        "save": args.critic_save,
        "lr": args.critic_lr,
        "lr_warmup_iters": args.critic_lr_warmup_iters,
    }
    if (x := args.critic_load) is not None:
        overrides["load"] = x
        # TODO: Separate fresh initialization weights from reference-model weights instead of overloading ref_load.
        overrides["ref_load"] = x
    return overrides


def _resolve_raw_megatron_config(value: str | None) -> "_RawMegatronConfig | None":
    if value is None:
        return None
    return _RawMegatronConfig.from_file_arg(value)


def _assert_no_declared_critic(raw: "_RawMegatronConfig") -> None:
    # TODO: accept a declared critic once the critic overrides are applied to it too, not only to a synthesized one
    declared = [t.model_id for t in raw.trainers if t.role == CRITIC_ROLE]
    assert not declared, (
        f"--megatron-config declares a critic for {declared}, which is not supported yet: the critic "
        f"checkpoint, learning rate and neutralized knobs are only applied to the critic the run "
        f"synthesizes itself from --use-critic"
    )


# ---------------------------- per policy args -----------------------------


_ROLLOUT_SHARED_ARGS: frozenset[str] = frozenset(
    {"advantage_estimator", "max_tokens_per_gpu", "micro_batch_size", "use_dynamic_batch_size"}
)


def compute_trainer_args(args: Namespace, trainer: MegatronTrainerConfig) -> Namespace:
    # TODO: support policies with different global batch sizes.
    assert "global_batch_size" not in trainer.overrides, (
        f"--megatron-config trainer {trainer.trainer_id!r} overrides global_batch_size; every policy has to "
        f"share the run's"
    )

    # TODO: let policies differ in these once the rollout side reads per-trainer arguments.
    forbidden = _ROLLOUT_SHARED_ARGS & set(trainer.overrides)
    assert not forbidden, (
        f"--megatron-config trainer {trainer.trainer_id!r} overrides {sorted(forbidden)}; every policy has to "
        f"share the run's rollout arguments"
    )

    ans = copy.deepcopy(args)
    ans.trainer_id = trainer.trainer_id
    ans.trainer_model_id = trainer.model_id
    ans.trainer_role = trainer.role
    ans.trainer_actor_index = trainer.actor_index

    overrides = resolve_custom_function_overrides(trainer.overrides, args=args)
    for key, value in overrides.items():
        assert hasattr(ans, key), (  # config-access-exempt: attribute selected at runtime from key
            f"--megatron-config trainer {trainer.trainer_id!r} overrides {key!r}, which this run's argument "
            f"parser does not know"
        )
        setattr(ans, key, value)

    _apply_critical_derived_overrides(ans, base=args, trainer=trainer)

    if trainer.role == CRITIC_ROLE:
        ans.loss_type = "value_loss"

    if ans.debug_deterministic_collective:
        from miles.utils.test_utils.det_process_group import DET_NCCL_BACKEND_NAME

        ans.distributed_backend = DET_NCCL_BACKEND_NAME

    if trainer.model_id is not None:
        ans.save = compute_trainer_checkpoint_dir(base_dir=ans.save, trainer_id=trainer.trainer_id)
        ans.load = compute_trainer_checkpoint_dir(base_dir=ans.load, trainer_id=trainer.trainer_id)
        ans.save_hf = compute_trainer_checkpoint_dir(base_dir=ans.save_hf, trainer_id=trainer.trainer_id)

    # TODO: a --use-critic critic keeps the actor's requested_load, so a hot restart reads the actor's checkpoint.

    ans.trainer_init_expected_num_cells = _resolve_trainer_init_expected_num_cells(ans, base=args, trainer=trainer)

    return ans


def _resolve_trainer_init_expected_num_cells(
    ans: Namespace, *, base: Namespace, trainer: MegatronTrainerConfig
) -> int:
    from miles.utils.args.trainer_utils import compute_trainer_total_gpus

    declared = base.trainer_init_expected_num_cells
    if isinstance(declared, dict):
        declared = declared[trainer.trainer_id]
    if declared is not None:
        return declared
    total_gpus = compute_trainer_total_gpus(base, role=trainer.role)
    return compute_trainer_num_cells(ans, total_gpus=total_gpus)


def _apply_critical_derived_overrides(ans: Namespace, *, base: Namespace, trainer: MegatronTrainerConfig) -> None:
    # TODO: most derived defaults are still computed from the base args; revisit after the arguments refactor
    if "hf_checkpoint" in trainer.overrides and base.tokenizer_model == base.hf_checkpoint:
        ans.tokenizer_model = ans.hf_checkpoint
    if "mtp_num_layers" in trainer.overrides:
        resolve_mtp_num_layers(ans)
    if _MTP_LR_CHECK_INPUTS & set(trainer.overrides):
        assert_valid_mtp_lr(ans)
    _resolve_moe_permute_fusion(ans, trainer=trainer)


def _resolve_moe_permute_fusion(ans: Namespace, *, trainer: MegatronTrainerConfig) -> None:
    """A trainer that sets one of --moe-permute-fusion / --no-moe-permute-fusion replaces the run's other.

    A policy's model args (e.g. from ``compute_model_args_overrides``) carry one of the pair, while the base
    command line may carry the other from another policy's model script. Keeping both would leave raw Megatron
    on the fused permute and Bridge off it.
    """
    overridden = {"moe_permute_fusion", "no_moe_permute_fusion"} & set(trainer.overrides)
    if overridden == {"no_moe_permute_fusion"} and ans.no_moe_permute_fusion:
        ans.moe_permute_fusion = False
    elif overridden == {"moe_permute_fusion"} and ans.moe_permute_fusion:
        ans.no_moe_permute_fusion = False
    elif len(overridden) == 2:
        assert not (ans.moe_permute_fusion and ans.no_moe_permute_fusion), (
            f"--megatron-config trainer {trainer.trainer_id!r} sets both moe_permute_fusion and "
            f"no_moe_permute_fusion, which contradict each other"
        )


def resolve_mtp_num_layers(args: Namespace) -> None:
    """Keep the model's MTP layers only under --enable-mtp-training, since Megatron trains every MTP layer it builds."""
    if args.enable_mtp_training:
        assert args.mtp_num_layers, "--enable-mtp-training needs --mtp-num-layers > 0 to build the MTP layers"
        return
    if args.mtp_num_layers:
        logger.info(
            f"--mtp-num-layers {args.mtp_num_layers} without --enable-mtp-training: building no MTP layers, "
            "so exported checkpoints carry no MTP weights"
        )
    # None, not 0: Megatron treats any non-None value as an MTP model, e.g. in its overlap_moe_expert_parallel_comm check
    args.mtp_num_layers = None


# What assert_valid_mtp_lr reads: a policy that overrides one of them is checked again.
_MTP_LR_CHECK_INPUTS = frozenset({"enable_mtp_training", "mtp_lr", "lr", "min_lr", "lr_warmup_init"})


def assert_valid_mtp_lr(args: Namespace) -> None:
    """--mtp-lr is the max_lr of the MTP param groups, so it obeys the bounds Megatron's scheduler puts on --lr."""
    if args.mtp_lr is None:
        return
    assert args.enable_mtp_training, "--mtp-lr needs --enable-mtp-training"
    # Megatron warms every group up from --lr-warmup-init and decays it to --min-lr; a lower peak would run backwards.
    assert args.mtp_lr >= max(args.min_lr, args.lr_warmup_init), (
        f"--mtp-lr {args.mtp_lr} must be at least --min-lr {args.min_lr} "
        f"and --lr-warmup-init {args.lr_warmup_init}"
    )
    # A peak equal to the policy's gives the MTP layers no param groups of their own.
    if args.mtp_lr != args.lr:
        _assert_megatron_pairs_param_groups_by_max_lr(args)


def _assert_megatron_pairs_param_groups_by_max_lr(args: Namespace) -> None:
    # imported on use: this module is also imported where Megatron is not
    from megatron.core.optimizer.optimizer import param_group_identifier_keys

    # The MTP groups differ from the policy's only in max_lr. A checkpoint load that pairs saved and live groups
    # without it resumes both at one learning rate, or fails to load under a non-distributed optimizer.
    assert "max_lr" in param_group_identifier_keys, (
        f"--mtp-lr {args.mtp_lr} differs from --lr {args.lr}, but this Megatron-LM pairs a checkpoint's param groups "
        f"by {param_group_identifier_keys}, not by max_lr, so a resume could not tell the MTP groups from the "
        "policy's. Use a Megatron-LM that has NVIDIA/Megatron-LM#4705, or set --mtp-lr to --lr."
    )


# ---------------------------- checkpoint dirs -----------------------------


def compute_trainer_checkpoint_dir(*, base_dir: str | None, trainer_id: str) -> str | None:
    if base_dir is None:
        return None
    return join_storage_path(base_dir, TRAINER_CHECKPOINT_DIRNAME, trainer_id)


def resolve_args_checkpoint_load(args: Namespace, *, role: str) -> bool:
    if (
        role == CRITIC_ROLE
        and args.ckpt_step is not None
        and has_hf_checkpoint(args.load)
        and not has_megatron_checkpoint(args.load, ckpt_step=args.ckpt_step)
    ):
        # The actor's step selector does not apply to HF initialization of the critic.
        args.ckpt_step = None

    # TODO: refactor
    args.requested_load = args.load
    resume_from_ckpt = has_megatron_checkpoint(args.load)

    explicit_selection = args.ckpt_step is not None or args.exit_on_missing_checkpoint
    if explicit_selection:
        if args.load is None:
            raise ValueError("an explicit checkpoint selection requires --load")
        return resume_from_ckpt

    if resume_from_ckpt:
        return True

    # TODO: During loading, we need to set the start_rollout_id here.
    # MSC references are Megatron weights even in bridge mode. Honor the selected step
    # without restoring the reference run's optimizer or RNG state.
    if args.megatron_to_hf_mode == "bridge" and not is_msc_path(args.ref_load):
        args.load = args.ref_load or args.hf_checkpoint
        args.start_rollout_id = 0
    else:
        args.no_load_optim = True
        args.no_load_rng = True
        args.finetune = True
        args.load = args.ref_load
        if args.ref_ckpt_step is not None:
            args.ckpt_step = args.ref_ckpt_step
        args.start_rollout_id = 0

    return resume_from_ckpt


def has_megatron_checkpoint(load_dir: str | None, ckpt_step: int | None = None) -> bool:
    # An empty --load is no checkpoint; find_tracked_checkpoint("") would resolve to the working directory.
    if not load_dir:
        return False
    if find_tracked_checkpoint(load_dir) is not None:
        return True
    selected = find_tracked_checkpoint(load_dir, iteration=ckpt_step) if ckpt_step is not None else None
    return selected is not None and storage_is_dir(selected.directory)


def has_hf_checkpoint(load_dir: str | None) -> bool:
    return load_dir is not None and os.path.isfile(os.path.join(load_dir, "config.json"))


# ---------------------------- validation -----------------------------


def _assert_valid_trainer_ids(trainer_ids: list[str]) -> None:
    assert len(set(trainer_ids)) == len(trainer_ids), (
        f"--megatron-config trainer ids must be unique, got {trainer_ids}; a trainer id addresses one trainer "
        f"controller and its engine pool, so two entries sharing it would land in the same pool"
    )
    _assert_valid_ids(trainer_ids, kind="trainer")

    too_long_trainer_ids = [trainer_id for trainer_id in trainer_ids if len(trainer_id) > TRAINER_ID_MAX_LENGTH]
    assert not too_long_trainer_ids, (
        f"--megatron-config trainer ids {too_long_trainer_ids} are longer than {TRAINER_ID_MAX_LENGTH} "
        f"characters; shorten them"
    )


def _assert_no_reserved_model_id(model_ids: list[str]) -> None:
    assert (
        RESERVED_MODEL_ID not in model_ids
    ), f"--megatron-config declares the model id {RESERVED_MODEL_ID!r}, which names the shared eval rollouts"


def _assert_valid_ids(ids: list[str], *, kind: str) -> None:
    bad_ids = [identifier for identifier in ids if MODEL_ID_PATTERN.match(identifier) is None]
    assert not bad_ids, (
        f"--megatron-config {kind} ids {bad_ids} are not usable as Kubernetes pool names or path components: "
        f"each must match {MODEL_ID_PATTERN.pattern}"
    )


# ---------------------------- override coercion -----------------------------


def _resolve_overrides(overrides: dict[str, Any], *, model_id: str) -> dict[str, Any]:
    if not overrides:
        return overrides

    parser = get_megatron_arg_parser()
    return coerce_dict_to_args(
        overrides,
        parser=parser,
        allowed_names=PER_POLICY_ARGS | (MODEL_DEFINITION_ARGS & declared_arg_dests(parser)),
        context=f"--megatron-config model {model_id!r}",
    )


def get_megatron_arg_parser() -> argparse.ArgumentParser:
    """Shared by every caller with the same command line, so treat it as read-only."""
    return _build_megatron_arg_parser(tuple(sys.argv))


@functools.cache
def _build_megatron_arg_parser(argv: tuple[str, ...]) -> argparse.ArgumentParser:
    # argv only keys the cache: plugin add_arguments come from paths in sys.argv
    # TODO: revisit once the args refactor lands; this throwaway construction may then be optimized
    from miles.backends.megatron_utils.arguments import parse_args
    from miles.utils.arguments import get_miles_extra_args_provider

    class ParserCaptured(Exception):
        def __init__(self, parser: argparse.ArgumentParser) -> None:
            super().__init__("the throwaway parser was captured before anything was parsed")
            self.parser = parser

    def capture(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        raise ParserCaptured(get_miles_extra_args_provider()(parser))

    try:
        parse_args(extra_args_provider=capture)
    except ParserCaptured as captured:
        return captured.parser
    raise AssertionError(
        "megatron's parse_args returned without calling the extra args provider, so the arguments this "
        "run declares could not be read; --megatron-config overrides cannot be typed"
    )
