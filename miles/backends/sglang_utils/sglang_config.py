"""Configuration models for SGLang engine deployment."""

import argparse
import logging
import os
from argparse import Namespace
from dataclasses import dataclass
from typing import Any

import pydantic
import yaml

from miles.backends.sglang_utils.arguments import (
    _EVAL_SKIPPED_SERVER_ARGS,
    _SKIPPED_SERVER_ARGS,
    _add_prefixed_server_args,
    collect_eval_sglang_overrides,
    sglang_attention_dp_enabled,
)
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_scaling_config import ServerGroupScalingConfig, SglangScalingConfig
from miles.utils.args.configs.sglang_client import SglangClientConfig
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.lora.utils import (
    LORA_ADAPTER_NAME,
    engine_loads_adapter_from_disk,
    is_multi_lora_enabled,
    lora_rollout_enabled,
)
from miles.utils.output_store.config import SGLANG_OUTPUT_STORE_FIELDS
from miles.utils.pydantic_utils import FrozenStrictBaseModel

logger = logging.getLogger(__name__)


# ---------------------------- raw config -----------------------------


class _RawServerGroupConfig(FrozenStrictBaseModel):
    """Configuration for a single server group.

    Attributes:
        worker_type: One of the WorkerType values.
                     "placeholder" reserves GPU slots without creating engines.
        num_gpus: Total number of GPUs for this group.
        num_gpus_per_engine: GPUs per engine for this group.  Overrides the
                             model-level or global ``--rollout-num-gpus-per-engine``.
        overrides: Optional dict of SGLang ``ServerArgs`` field overrides.
                   These are applied on top of the base CLI ``--sglang-*``
                   arguments in ``_compute_server_args``.
    """

    worker_type: WorkerType
    num_gpus: int
    num_gpus_per_engine: int | None = None
    overrides: dict = {}


class _RawModelConfig(FrozenStrictBaseModel):
    """Configuration for a single model deployment.

    Attributes:
        name: Unique name for this model (e.g. "actor", "reward").
        model_path: HF checkpoint path.  Falls back to ``args.hf_checkpoint``.
        num_gpus_per_engine: Default GPUs per engine for all groups in this
                             model.  Individual groups can override.
        server_groups: Server group configurations for this model.
        update_weights: Whether this model receives weight updates from
                        training.  Set to ``False`` for frozen models
                        (reference, reward, etc.).  When ``None`` (default),
                        automatically inferred in ``resolve()``: ``True`` if
                        model_path matches ``args.hf_checkpoint``, ``False``
                        otherwise.
    """

    name: str
    model_path: str | None = None
    num_gpus_per_engine: int | None = None
    server_groups: list[_RawServerGroupConfig] = pydantic.Field(
        default_factory=list,
        validation_alias=pydantic.AliasChoices("server_groups", "engine_groups"),
    )
    update_weights: bool | None = None

    @property
    def total_num_gpus(self) -> int:
        return sum(g.num_gpus for g in self.server_groups)


class _RawSglangConfig(FrozenStrictBaseModel):
    """Configuration for SGLang engine deployment.

    Loaded from ``--sglang-config``: either a YAML file path or an inline ``base64:`` payload.

    **Config format**::

        sglang:
          - name: actor
            model_path: /path/to/actor
            update_weights: true          # receives training weight updates (default)
            num_gpus_per_engine: 2
            server_groups:
              - worker_type: prefill
                num_gpus: 4
                num_gpus_per_engine: 2
              - worker_type: decode
                num_gpus: 8
                num_gpus_per_engine: 4
          - name: ref
            model_path: /path/to/ref
            update_weights: false          # frozen, no weight updates
            server_groups:
              - worker_type: regular
                num_gpus: 4

    Each model gets its own router.  ``placeholder`` groups reserve GPU
    slots without creating engines.  ``overrides`` are ``ServerArgs``
    field names applied on top of the base ``--sglang-*`` CLI args.

    Set ``update_weights: false`` for frozen models (reference, reward,
    etc.) that should not receive weight updates from training.

    .. note::

       ``engine_groups`` is accepted as a backward-compatible alias for
       ``server_groups`` in the YAML config.
    """

    models: list[_RawModelConfig] = pydantic.Field(validation_alias=pydantic.AliasChoices("models", "sglang"))

    @classmethod
    def from_file_arg(cls, value: str) -> "_RawSglangConfig":
        return cls.model_validate(yaml.safe_load(resolve_file_arg(value)))

    @staticmethod
    def from_prefill_num_servers(args) -> "_RawSglangConfig":
        """Build a config equivalent to the legacy --prefill-num-servers flag."""
        total_gpus = args.rollout_num_gpus
        prefill_gpus = args.prefill_num_servers * args.rollout_num_gpus_per_engine
        decode_gpus = total_gpus - prefill_gpus
        assert decode_gpus > 0, f"No decode GPUs: total {total_gpus}, prefill {prefill_gpus}"
        return _RawSglangConfig(
            models=[
                _RawModelConfig(
                    name="default",
                    server_groups=[
                        _RawServerGroupConfig(worker_type=WorkerType.PREFILL, num_gpus=prefill_gpus),
                        _RawServerGroupConfig(worker_type=WorkerType.DECODE, num_gpus=decode_gpus),
                    ],
                )
            ]
        )

    @property
    def total_num_gpus(self) -> int:
        return sum(m.total_num_gpus for m in self.models)


# ---------------------------- resolved config -----------------------------


class ServerGroupConfig(FrozenStrictBaseModel):
    worker_type: WorkerType
    num_gpus_per_engine: int = pydantic.Field(gt=0)
    pp_size: int = pydantic.Field(gt=0)
    overrides: dict = pydantic.Field(default_factory=dict)
    needs_offload: bool

    @property
    def model_path(self) -> str:
        return self.overrides["model_path"]

    @property
    def tp_size(self) -> int:
        # An SGLang engine spans tp_size * pp_size GPUs, so its TP is per pipeline stage.
        return self.num_gpus_per_engine // self.pp_size

    @classmethod
    def resolve(
        cls,
        raw: _RawServerGroupConfig,
        args,
        default_gpus_per_engine: int,
        default_model_path: str,
        offset_cursor: "_OffsetCursor",
    ) -> tuple["ServerGroupConfig", "ServerGroupScalingConfig"]:
        assert not ({"host", "port", "gated_launch_port", "disaggregation_mode"} & set(raw.overrides)), (
            f"sglang_overrides must not override host/port/disaggregation_mode ({raw.overrides=}): the rollout "
            f"process derives each engine's url from the addr allocator and its disaggregation_mode from "
            f"worker_type, so an override would make it talk to the wrong endpoint or serve a different role "
            f"than the one it registers with"
        )
        assert not (set(SGLANG_OUTPUT_STORE_FIELDS) & set(raw.overrides)), (
            f"sglang_overrides must not set {SGLANG_OUTPUT_STORE_FIELDS} ({raw.overrides=}): --use-output-store "
            f"configures the output store of every engine"
        )

        rollout_pg_offset = _compute_rollout_offset(args)
        megatron_num_gpus = _compute_megatron_num_gpus(args)

        gpu_offset = offset_cursor.gpu
        group_abs_start = rollout_pg_offset + gpu_offset
        needs_offload = args.offload_rollout and group_abs_start < megatron_num_gpus

        num_gpus_per_engine = x if (x := raw.num_gpus_per_engine) is not None else default_gpus_per_engine
        overrides = {
            "model_path": default_model_path,
            **({"enable_memory_saver": False} if args.offload_rollout and not needs_offload else {}),
            **raw.overrides,
        }
        pp_size = overrides.get("pp_size", args.sglang_pp_size)
        assert num_gpus_per_engine % pp_size == 0, (
            f"{num_gpus_per_engine} GPUs per engine do not split into pp_size {pp_size} pipeline stages; "
            f"each stage needs the same number of GPUs"
        )

        config = cls(
            worker_type=raw.worker_type,
            num_gpus_per_engine=num_gpus_per_engine,
            pp_size=pp_size,
            overrides=overrides,
            needs_offload=needs_offload,
        )
        scaling = ServerGroupScalingConfig(
            num_gpus=raw.num_gpus, gpu_offset=gpu_offset, engine_offset=offset_cursor.engine
        )

        offset_cursor.gpu += raw.num_gpus
        offset_cursor.engine += raw.num_gpus // min(num_gpus_per_engine, args.num_gpus_per_node)
        return config, scaling


class ModelConfig(FrozenStrictBaseModel):
    name: str
    model_path: str | None
    server_groups: list[ServerGroupConfig]
    update_weights: bool

    @classmethod
    def resolve(
        cls, raw: _RawModelConfig, args, offset_cursor: "_OffsetCursor"
    ) -> tuple["ModelConfig", list["ServerGroupScalingConfig"]]:
        """Resolve per-group defaults from model-level then args-level values."""
        default_model_path = p if (p := raw.model_path) is not None else args.hf_checkpoint
        default_gpus_per_engine = n if (n := raw.num_gpus_per_engine) is not None else args.rollout_num_gpus_per_engine
        resolved = [
            ServerGroupConfig.resolve(
                g,
                args,
                default_gpus_per_engine=default_gpus_per_engine,
                default_model_path=default_model_path,
                offset_cursor=offset_cursor,
            )
            for g in raw.server_groups
        ]
        server_groups = [config for config, _ in resolved]

        if server_groups:
            model_paths = {g.overrides["model_path"] for g in server_groups}
            assert len(model_paths) == 1, (
                f"Model '{raw.name}' has server groups with different model_path values: "
                f"{model_paths}. All server groups within a model must use the same model_path."
            )
            effective_model_path = model_paths.pop()
        else:
            effective_model_path = default_model_path

        update_weights = raw.update_weights
        if is_multi_lora_enabled(args):
            assert update_weights is not True, "Tinker loads a frozen base; update_weights must be false"
            # Adapters reach the engines from disk and the base is never synced, so model_path may name another
            # copy of the trainer's base, such as a quantized one.
            update_weights = False
        elif update_weights is None:
            if effective_model_path != args.hf_checkpoint:
                logger.warning(
                    f"Model '{raw.name}' uses model_path='{effective_model_path}' which differs "
                    f"from hf_checkpoint='{args.hf_checkpoint}'. Defaulting update_weights to False. "
                    f"Set update_weights explicitly in the config to suppress this warning."
                )
                update_weights = False
            else:
                update_weights = True
        if not update_weights:
            # Only the trained model's sessions are forced, and a frozen model need not be MoE.
            # The group's own overrides still win over this default.
            server_groups = [
                group.model_copy(update=dict(overrides={"enable_routed_experts_forcing": False} | group.overrides))
                for group in server_groups
            ]

        config = cls(
            name=raw.name,
            model_path=raw.model_path,
            server_groups=server_groups,
            update_weights=update_weights,
        )
        return config, [scaling for _, scaling in resolved]

    @property
    def has_pd_disaggregation(self) -> bool:
        return any(g.worker_type in (WorkerType.PREFILL, WorkerType.DECODE) for g in self.server_groups)

    def num_server_cells(self, scaling: SglangScalingConfig) -> int:
        return sum(
            group_scaling.num_gpus // group.num_gpus_per_engine
            for group, group_scaling in zip(self.server_groups, scaling.groups[self.name], strict=True)
            if group.worker_type != WorkerType.PLACEHOLDER
        )


class SglangConfig(FrozenStrictBaseModel):
    models: list[ModelConfig]
    base_args: dict[str, Any]

    @classmethod
    def parse_args(cls, args: Namespace) -> tuple["SglangConfig", SglangScalingConfig]:
        base_args = _extract_base_args(args)
        if args.sglang_max_loras_per_batch is None and not is_multi_lora_enabled(args) and lora_rollout_enabled(args):
            base_args.pop("max_loras_per_batch", None)
        if args.fp16:
            base_args["dtype"] = "float16"
        config, scaling = cls.resolve(raw=_compute_raw_sglang_config(args), args=args, base_args=base_args)
        if not is_multi_lora_enabled(args) and lora_rollout_enabled(args):
            for model in config.models:
                for group in model.server_groups:
                    if group.worker_type != WorkerType.PLACEHOLDER:
                        config.lora_server_args(args, model, group.overrides)
        return config, scaling

    def get_value(self, name: str, group: ServerGroupConfig) -> Any:
        return group.overrides.get(name, self.base_args[name])

    def launch_load_format(self, overrides: dict) -> str | None:
        """Explicit group settings take precedence over the dummy-load environment switch."""
        if "load_format" in overrides:
            return overrides["load_format"]
        if os.environ.get("MILES_SGLANG_DUMMY_LOAD") == "1":
            return "dummy"
        return self.base_args.get("load_format")

    def actor_load_formats(self) -> list[str | None]:
        formats = [
            self.launch_load_format(group.overrides)
            for model in self.models
            if model.update_weights
            for group in model.server_groups
            if group.worker_type != WorkerType.PLACEHOLDER
        ]
        return formats or [self.launch_load_format({})]

    def requires_prefill_weight_versions(self, model_id: str | None) -> bool:
        """A sample identifies its model, but not which of its prompt workers served it."""
        actor_names = {model.name for model in self.models if model.update_weights}
        if model_id is not None and actor_names and model_id not in actor_names:
            raise ValueError(f"Unknown trainer_model_id {model_id!r}, expected one of {sorted(actor_names)}")
        prompt_groups = [
            self.base_args | group.overrides
            for model in self.models
            if model.update_weights and (model_id is None or model.name == model_id)
            for group in model.server_groups
            if group.worker_type in (WorkerType.PREFILL, WorkerType.REGULAR)
        ]
        return _list_of_dicts_get(prompt_groups or [self.base_args], "enable_prefill_weight_versions")

    def _all_group_args(self) -> list[dict[str, Any]]:
        groups = [
            self.base_args | group.overrides
            for model in self.models
            for group in model.server_groups
            if group.worker_type != WorkerType.PLACEHOLDER
        ]
        return groups or [self.base_args]

    def _actor_group_args(self, model_id: str | None = None) -> list[dict[str, Any]]:
        groups = [
            self.base_args | group.overrides
            for model in self.models
            if model.update_weights and (model_id is None or model.name == model_id)
            for group in model.server_groups
            if group.worker_type != WorkerType.PLACEHOLDER
        ]
        return groups or [self.base_args]

    def values(self, name: str) -> list[Any]:
        """Effective values of ``name`` across all non-placeholder server groups (or base_args if none)."""
        dicts = self._all_group_args()
        if any(name not in g for g in dicts):
            raise AttributeError(f"No common field {name!r}")
        return [g[name] for g in dicts]

    def actor_values(self, name: str, *, model_id: str | None = None) -> list[Any]:
        """Effective values of ``name`` across all updatable actor server groups (or base_args if none)."""
        dicts = self._actor_group_args(model_id)
        if any(name not in g for g in dicts):
            raise AttributeError(f"No common field {name!r}")
        return [g[name] for g in dicts]

    def common_value(self, name: str) -> Any:
        return _list_of_dicts_get(self._all_group_args(), name)

    def actor_value(self, name: str) -> Any:
        """The actor engines' value of ``name``; raises when their groups disagree.

        Actor engines belong to a model with ``update_weights``: they receive the trainer's weights and produce
        its samples. A frozen reference, reward or eval model may set ``name`` differently. With no actor engine
        (``--debug-train-only``) the base args stand in.
        """
        return _list_of_dicts_get(self._actor_group_args(), name)

    def model_speculative_algorithm(self, name: str | None = None) -> str | None:
        """Sessions use the primary router (model 0). Dedicated eval updates select the eval model."""
        if not self.models:
            return self.base_args["speculative_algorithm"]
        model = self.models[0] if name is None else next(model for model in self.models if model.name == name)
        for group in model.server_groups:
            if group.worker_type == WorkerType.PLACEHOLDER:
                continue
            # Sessions only count generated tokens. An explicit sync reaches prefill runners too.
            if name is not None or group.worker_type != WorkerType.PREFILL:
                if algorithm := self.get_value("speculative_algorithm", group):
                    return algorithm
        return None

    def actor_speculative_algorithm(self) -> str | None:
        """Effective speculative decoding algorithm for actor engines, or None when none enables it."""
        return next((v for v in self.actor_values("speculative_algorithm") if v is not None), None)

    def actor_has_attention_dp(self, model_id: str | None = None) -> bool:
        """The trainer submits one pinned flag to every receiver of this policy."""
        return any(
            sglang_attention_dp_enabled(attn_dp_size=v) for v in self.actor_values("attn_dp_size", model_id=model_id)
        )

    def lora_server_args(self, args: Namespace, model: ModelConfig | None, overrides: dict) -> dict:
        """Size the single-adapter pool after resolving the engine's actual settings."""
        local = self.base_args | overrides
        disk = engine_loads_adapter_from_disk(args)
        pinned = sglang_attention_dp_enabled(attn_dp_size=local["attn_dp_size"])
        registers = (
            not args.debug_skip_weight_update
            and not args.debug_rollout_only
            and (model is None or model.update_weights)
        )
        if registers:
            pinned |= self.actor_has_attention_dp(model.name if model else None)

        result = {"enable_lora": True}
        if disk:
            result["lora_paths"] = (
                [{"lora_name": LORA_ADAPTER_NAME, "lora_path": args.lora_adapter_path, "pinned": True}]
                if pinned
                else [f"{LORA_ADAPTER_NAME}={args.lora_adapter_path}"]
            )
        paths = overrides.get("lora_paths", result.get("lora_paths", local.get("lora_paths"))) or []
        enabled = overrides.get("enable_lora", True)
        reserved = {path["lora_name"] for path in paths if isinstance(path, dict) and path.get("pinned")}
        if registers and pinned:
            reserved.add(LORA_ADAPTER_NAME)
        # SGLang keeps the last slot available for an unpinned request.
        minimum = len(reserved) + 1
        slots = local.get("max_loras_per_batch", minimum)
        if (enabled or (enabled is None and paths)) and slots < minimum:
            raise ValueError(f"LoRA requires max_loras_per_batch >= {minimum} for pinned adapters, got {slots}")
        result["max_loras_per_batch"] = slots
        return result

    def fp8_moe_scale_formats(self, model_id: str | None = None) -> set[str | None]:
        """Distinct FP8 MoE scale formats (``"ue8m0"`` or ``None`` for FP32) required by actor server groups."""
        runner_backends = self.actor_values("moe_runner_backend", model_id=model_id)
        a2a_backends = (
            self.actor_values("moe_a2a_backend", model_id=model_id)
            if any(runner == "auto" for runner in runner_backends)
            else [None] * len(runner_backends)
        )
        return {
            (
                "ue8m0"
                if (
                    runner_backend == "deep_gemm"
                    or (runner_backend == "auto" and a2a_backend in ("deepep", "mooncake"))
                )
                else None
            )
            for runner_backend, a2a_backend in zip(runner_backends, a2a_backends, strict=True)
        }

    def resolve_fp8_moe_scale_format(self, model_id: str | None = None) -> str | None:
        """Resolve the single FP8 MoE scale format across actor server groups; fail loud if groups disagree."""
        moe_scale_formats = self.fp8_moe_scale_formats(model_id)
        assert len(moe_scale_formats) == 1, (
            "Heterogeneous FP8 MoE scale formats across rollout server groups are not supported: "
            f"resolved {sorted('fp32' if fmt is None else fmt for fmt in moe_scale_formats)}. "
            "Align moe_runner_backend / moe_a2a_backend across prefill and decode groups or use BF16."
        )
        return next(iter(moe_scale_formats))

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        SglangClientConfig.add_arguments(parser=parser)

        _add_prefixed_primary_server_args(parser)
        # Preserve an omitted capacity until the single-adapter policy can size its own pool.
        parser.set_defaults(sglang_max_loras_per_batch=None)
        _add_prefixed_server_args(
            parser,
            flag_prefix="eval-sglang",
            dest_prefix="eval_sglang_",
            skipped_args=_EVAL_SKIPPED_SERVER_ARGS,
            inherit=True,
        )

        parser.add_argument(
            "--sglang-config",
            type=str,
            default=None,
            help=(
                "Path to a YAML config for SGLang engine deployment. "
                "Defines server_groups with worker_type (regular/prefill/decode/placeholder), "
                "num_gpus per group, and optional per-group 'overrides' dict of "
                "ServerArgs field names that override the base --sglang-* CLI args. "
                "Placeholder groups reserve GPU slots without creating engines. "
                "A 'name: eval' model is filled in from the --eval-* args (model_path, "
                "num_gpus_per_engine, --eval-sglang-* overrides) wherever the YAML leaves them unset. "
                "Mutually exclusive with --prefill-num-servers."
            ),
        )

    @classmethod
    def resolve(
        cls, raw: _RawSglangConfig, args: Namespace, *, base_args: dict[str, Any]
    ) -> tuple["SglangConfig", SglangScalingConfig]:
        offset_cursor = _OffsetCursor(gpu=0, engine=0)
        resolved = [ModelConfig.resolve(m, args, offset_cursor) for m in raw.models]

        assert offset_cursor.gpu == raw.total_num_gpus
        models = [config for config, _ in resolved]
        if args.sglang_pp_layer_partition is not None:
            _validate_pp_layer_partition(args.sglang_pp_layer_partition, models)
        return (
            cls(models=models, base_args=base_args),
            SglangScalingConfig(groups={config.name: scalings for config, scalings in resolved}),
        )

    @property
    def has_pd_disaggregation(self) -> bool:
        return any(m.has_pd_disaggregation for m in self.models)

    @property
    def has_updatable_pd_disaggregation(self) -> bool:
        return any(m.has_pd_disaggregation for m in self.models if m.update_weights)


def _validate_pp_layer_partition(partition: str, models: list[ModelConfig]) -> None:
    # SGLang gives the one partition to every pipelined engine and checks it only when loading the model.
    engine_groups = [
        group for model in models for group in model.server_groups if group.worker_type != WorkerType.PLACEHOLDER
    ]
    pipelined = {(group.model_path, group.pp_size) for group in engine_groups if group.pp_size > 1}
    if engine_groups and not pipelined:
        raise ValueError(
            f"--sglang-pp-layer-partition {partition} applies only to engines with pp_size > 1, and no server group "
            f"has one; set --sglang-pp-size or drop the flag"
        )
    try:
        stage_layers = [int(layers) for layers in partition.split(",")]
    except ValueError:
        stage_layers = []
    for model_path, pp_size in sorted(pipelined):
        num_layers = load_hf_config(model_path).get_text_config().num_hidden_layers
        if len(stage_layers) != pp_size or min(stage_layers) < 1 or sum(stage_layers) != num_layers:
            raise ValueError(
                f"--sglang-pp-layer-partition {partition} must give each of the {pp_size} pipeline stages a "
                f"positive layer count, {num_layers} in total for {model_path}"
            )


def _extract_base_args(args: Namespace) -> dict[str, Any]:
    parser = argparse.ArgumentParser(add_help=False)
    _add_prefixed_primary_server_args(parser)
    values = vars(args)
    if values.get("sglang_max_loras_per_batch", argparse.SUPPRESS) is None:
        # Keep the upstream default when building the serialized server arguments.
        values = values | {"sglang_max_loras_per_batch": parser.get_default("sglang_max_loras_per_batch")}
    return {
        action.dest.removeprefix("sglang_"): values[action.dest]
        for action in parser._actions
        # sglang's deprecated choice aliases default to SUPPRESS: no dest unless given
        if action.default is not argparse.SUPPRESS or action.dest in values
    }


def _add_prefixed_primary_server_args(parser: argparse.ArgumentParser) -> None:
    _add_prefixed_server_args(
        parser, flag_prefix="sglang", dest_prefix="sglang_", skipped_args=_SKIPPED_SERVER_ARGS, inherit=False
    )


def _list_of_dicts_get(dicts: list[dict[str, Any]], key: str) -> Any:
    if not dicts or any(key not in values for values in dicts):
        raise AttributeError(f"No common field {key!r}")
    value = dicts[0][key]
    assert all(values[key] == value for values in dicts[1:]), f"Field {key!r} differs across configurations"
    return value


@dataclass
class _OffsetCursor:
    gpu: int
    engine: int


def _compute_raw_sglang_config(args) -> _RawSglangConfig:
    if not args.starts_inference_engines:
        return _RawSglangConfig(models=[])

    eval_num_gpus = args.eval_num_gpus
    rollout_num_gpus = args.rollout_num_gpus or 0

    if args.sglang_config is not None:
        config = _RawSglangConfig.from_file_arg(args.sglang_config)
        expected = rollout_num_gpus + eval_num_gpus
        actual = config.total_num_gpus
        assert (
            actual == expected
        ), f"sglang_config total GPUs ({actual}) != rollout_num_gpus + eval_num_gpus ({expected})"
        if eval_num_gpus == 0:
            return config
        eval_models = [m for m in config.models if m.name == "eval"]
        assert len(eval_models) == 1 and eval_models[0].total_num_gpus == eval_num_gpus, (
            f"--eval-num-gpus {eval_num_gpus} requires the sglang_config YAML to contain "
            f"exactly one model named 'eval' with that many GPUs."
        )
        return _RawSglangConfig(
            models=[_compute_eval_raw_model(m, args) if m.name == "eval" else m for m in config.models]
        )

    if rollout_num_gpus == 0:
        config = _RawSglangConfig(models=[])
    elif args.prefill_num_servers is not None:
        config = _RawSglangConfig.from_prefill_num_servers(args)
    else:
        config = _RawSglangConfig(
            models=[
                _RawModelConfig(
                    name="default",
                    server_groups=[
                        _RawServerGroupConfig(worker_type=WorkerType.REGULAR, num_gpus=args.rollout_num_gpus)
                    ],
                )
            ]
        )

    if eval_num_gpus == 0:
        return config

    eval_model = _compute_eval_raw_model(
        _RawModelConfig(
            name="eval",
            server_groups=[_RawServerGroupConfig(worker_type=WorkerType.REGULAR, num_gpus=eval_num_gpus)],
        ),
        args,
    )
    return _RawSglangConfig(models=[*config.models, eval_model])


def _eval_sglang_overrides(args) -> dict:
    """Eval-fleet engine settings; anything absent is inherited from the rollout engines."""
    overrides = {
        # Eval samples never feed training, so the replay side-channels are pure overhead.
        "enable_return_routed_experts": False,
        "enable_return_indexer_topk": False,
        "enable_routed_experts_forcing": False,
    }
    if args.eval_num_gpus_per_engine != args.rollout_num_gpus_per_engine:
        # Inheriting these across a different engine size gives an engine SGLang refuses to boot.
        size_coupled = ("dp_size", "attn_dp_size", "pp_size", "ep_size", "attn_cp_size")
        overrides |= dict.fromkeys(size_coupled, 1)
        logger.info(
            f"Eval engines span {args.eval_num_gpus_per_engine} GPUs and rollout engines "
            f"{args.rollout_num_gpus_per_engine}; {', '.join(size_coupled)} default to 1. "
            f"Override with --eval-sglang-*."
        )
    return overrides | collect_eval_sglang_overrides(args)


def _compute_eval_raw_model(raw: _RawModelConfig, args) -> _RawModelConfig:
    """Fill the eval model from the ``--eval-*`` args: YAML > ``--eval-sglang-*`` > ``--sglang-*``."""
    overrides = _eval_sglang_overrides(args)
    return raw.model_copy(
        update=dict(
            # Never joins the training broadcast group; the fleet is synced by snapshot only.
            update_weights=False if raw.update_weights is None else raw.update_weights,
            server_groups=[
                group.model_copy(
                    update=dict(
                        num_gpus_per_engine=group.num_gpus_per_engine or args.eval_num_gpus_per_engine,
                        overrides=overrides | group.overrides,
                    )
                )
                for group in raw.server_groups
            ],
        )
    )


def _compute_rollout_offset(args) -> int:
    """Offset (in PG bundle slots) where rollout GPUs start."""
    assert not hasattr(  # config-access-exempt: reject the removed critic_train_only field
        args, "critic_train_only"
    ), "critic_train_only is not supported"
    if args.debug_rollout_only or args.colocate or not args.starts_inference_engines:
        return 0
    offset = args.actor_num_nodes * args.actor_num_gpus_per_node
    return offset


def _compute_megatron_num_gpus(args) -> int:
    """Total number of megatron (actor + critic) GPU slots in the placement group."""
    assert not hasattr(  # config-access-exempt: reject the removed critic_train_only field
        args, "critic_train_only"
    ), "critic_train_only is not supported"
    if args.debug_rollout_only:
        return 0
    num = args.actor_num_nodes * args.actor_num_gpus_per_node
    return num
