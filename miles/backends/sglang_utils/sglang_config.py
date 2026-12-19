"""Configuration models for SGLang engine deployment."""

import argparse
import enum
import logging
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
)
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_engine import MILES_OWNED_DIFFUSION_ARGS
from miles.backends.sglang_utils.sglang_scaling_config import ServerGroupScalingConfig, SglangScalingConfig
from miles.router.backend import RouterKind
from miles.utils.args.configs.sglang_client import SglangClientConfig
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.lora.utils import is_multi_lora_enabled
from miles.utils.output_store.config import SGLANG_OUTPUT_STORE_FIELDS
from miles.utils.pydantic_utils import FrozenStrictBaseModel

logger = logging.getLogger(__name__)


class EngineKind(str, enum.Enum):
    TEXT = "text"
    DIFFUSION = "diffusion"


class ModelRole(str, enum.Enum):
    """What a model's engines serve; only ``policy`` engines count toward the policy's request cap."""

    POLICY = "policy"
    EVAL = "eval"
    REWARD = "reward"
    DIFFUSION = "diffusion"


# A diffusion model's request settings, which its clients read from its model entry.
REQUEST_SETTINGS = frozenset({"request_defaults", "request_timeout_secs", "max_concurrent_requests"})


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
        engine_kind: ``text`` (``sglang.launch_server``) or ``diffusion``
                     (``sglang.multimodal_gen``, a frozen image generator).
    """

    worker_type: WorkerType
    num_gpus: int
    num_gpus_per_engine: int | None = None
    overrides: dict = {}
    engine_kind: EngineKind = EngineKind.TEXT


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
        role: What the model's engines serve: ``policy`` (the policy and
              any model serving its requests, such as a reference model),
              ``eval``, ``reward`` (a frozen model a reward function calls,
              such as a judge) or ``diffusion``.  Only ``policy`` engines
              count toward the policy's request cap, HTTP pool and
              tokens-per-GPU metric.  When ``None`` (default): ``eval`` for
              the model named ``eval``, ``diffusion`` for a diffusion model,
              ``policy`` otherwise.
        request_defaults: Diffusion models only. Request fields every call to
                          this model sends unless the call sets the field
                          itself; empty leaves SGLang Diffusion's per-model
                          defaults.
        request_timeout_secs: Diffusion models only. One image request's
                              timeout, or one clip's whole deadline; ``None``
                              keeps the client's default.
        max_concurrent_requests: Diffusion models only. Calls in flight from
                                 the diffusion tools to this model per host
                                 across a rollout's agent processes; ``None``
                                 means no cap. Clients a reward function
                                 builds are not capped by it.
    """

    name: str
    model_path: str | None = None
    num_gpus_per_engine: int | None = None
    server_groups: list[_RawServerGroupConfig] = pydantic.Field(
        default_factory=list,
        validation_alias=pydantic.AliasChoices("server_groups", "engine_groups"),
    )
    update_weights: bool | None = None
    role: ModelRole | None = None
    request_defaults: dict[str, Any] = pydantic.Field(default_factory=dict)
    request_timeout_secs: float | None = pydantic.Field(default=None, gt=0)
    max_concurrent_requests: int | None = pydantic.Field(default=None, ge=1)

    @pydantic.model_validator(mode="after")
    def _request_settings_need_a_diffusion_model(self) -> "_RawModelConfig":
        set_fields = sorted(REQUEST_SETTINGS & self.model_fields_set)
        if set_fields and not any(g.engine_kind == EngineKind.DIFFUSION for g in self.server_groups):
            raise ValueError(f"model '{self.name}' sets {set_fields}, which only a diffusion model takes")
        return self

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
    etc.) that should not receive weight updates from training, and
    ``role: reward`` as well for one a reward function calls rather than
    the policy.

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
    engine_kind: EngineKind = EngineKind.TEXT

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
        # enable_memory_saver is a text-server arg; sglang.multimodal_gen would reject it.
        disables_memory_saver = args.offload_rollout and not needs_offload and raw.engine_kind == EngineKind.TEXT
        overrides = {
            "model_path": default_model_path,
            **({"enable_memory_saver": False} if disables_memory_saver else {}),
            **raw.overrides,
        }
        # A diffusion engine is one stage on one GPU; the run-wide --sglang-pp-size is a text-server arg.
        pp_size = 1 if raw.engine_kind == EngineKind.DIFFUSION else overrides.get("pp_size", args.sglang_pp_size)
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
            engine_kind=raw.engine_kind,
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
    role: ModelRole = ModelRole.POLICY
    request_defaults: dict[str, Any] = pydantic.Field(default_factory=dict)
    request_timeout_secs: float | None = None
    max_concurrent_requests: int | None = None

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
            # A diffusion group's overrides are sglang.multimodal_gen args, which have no routed experts.
            server_groups = [
                (
                    group
                    if group.engine_kind == EngineKind.DIFFUSION
                    else group.model_copy(
                        update=dict(overrides={"enable_routed_experts_forcing": False} | group.overrides)
                    )
                )
                for group in server_groups
            ]

        config = cls(
            name=raw.name,
            model_path=raw.model_path,
            server_groups=server_groups,
            update_weights=update_weights,
            role=raw.role or _default_role(raw.name, server_groups),
            request_defaults=raw.request_defaults,
            request_timeout_secs=raw.request_timeout_secs,
            max_concurrent_requests=raw.max_concurrent_requests,
        )
        return config, [scaling for _, scaling in resolved]

    @property
    def has_pd_disaggregation(self) -> bool:
        return any(g.worker_type in (WorkerType.PREFILL, WorkerType.DECODE) for g in self.server_groups)

    @property
    def engine_kind(self) -> EngineKind:
        """``diffusion`` when any group is; ``_validate_diffusion_models`` makes that every group."""
        if any(g.engine_kind == EngineKind.DIFFUSION for g in self.server_groups):
            return EngineKind.DIFFUSION
        return EngineKind.TEXT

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
        if args.fp16:
            base_args["dtype"] = "float16"
        return cls.resolve(raw=_compute_raw_sglang_config(args), args=args, base_args=base_args)

    @property
    def primary_model_index(self) -> int:
        """The model default generation and the session server go to: the first policy, else the first model."""
        return next((i for i, model in enumerate(self.models) if model.role == ModelRole.POLICY), 0)

    def get_value(self, name: str, group: ServerGroupConfig) -> Any:
        return group.overrides.get(name, self.base_args[name])

    def common_value(self, name: str) -> Any:
        values = [
            self.base_args | group.overrides
            for model in self.models
            for group in model.server_groups
            # A diffusion group's overrides are sglang.multimodal_gen args, not text-server ones.
            if group.worker_type != WorkerType.PLACEHOLDER and group.engine_kind == EngineKind.TEXT
        ]
        return _list_of_dicts_get(values or [self.base_args], name)

    def actor_value(self, name: str) -> Any:
        """The actor engines' value of ``name``; raises when their groups disagree.

        Actor engines belong to a model with ``update_weights``: they receive the trainer's weights and produce
        its samples. A frozen reference, reward or eval model may set ``name`` differently. With no actor engine
        (``--debug-train-only``) the base args stand in.
        """
        values = [
            self.base_args | group.overrides
            for model in self.models
            if model.update_weights
            for group in model.server_groups
            if group.worker_type != WorkerType.PLACEHOLDER
        ]
        return _list_of_dicts_get(values or [self.base_args], name)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        SglangClientConfig.add_arguments(parser=parser)

        _add_prefixed_primary_server_args(parser)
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
                "Each model has a role (policy, eval, reward or diffusion; by default eval for the model named eval, "
                "diffusion for a diffusion model, policy otherwise), and only policy engines count toward the "
                "policy's request cap; set 'role: reward' on a frozen model a reward function calls, such as a judge. "
                "A group with 'engine_kind: diffusion' serves a frozen sglang.multimodal_gen image or video "
                "generator, which must be a later, update_weights: false model whose engines each fit on one "
                "node and fill its groups' GPUs, with --router miles; its model entry may set request_defaults, request_timeout_secs and "
                "max_concurrent_requests for the clients that call it. "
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
        _validate_roles(models)
        if args.sglang_pp_layer_partition is not None:
            _validate_pp_layer_partition(args.sglang_pp_layer_partition, models)
        return (
            cls(models=models, base_args=base_args),
            SglangScalingConfig(groups={config.name: scalings for config, scalings in resolved}),
        )

    @property
    def has_pd_disaggregation(self) -> bool:
        return any(m.has_pd_disaggregation for m in self.models)


def request_settings(sglang: "SglangConfig | None", model_name: str) -> dict[str, Any]:
    """``model_name``'s request settings as plain JSON; the defaults for a model ``sglang`` does not declare."""
    model = next((m for m in sglang.models if m.name == model_name), None) if sglang is not None else None
    if model is None:
        return {
            name: ModelConfig.model_fields[name].get_default(call_default_factory=True) for name in REQUEST_SETTINGS
        }
    return model.model_dump(mode="json", include=set(REQUEST_SETTINGS))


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


def _validate_diffusion_models(raw: _RawSglangConfig, args: Namespace) -> None:
    """A diffusion model is a frozen generator beside the text policy; reject every rule it breaks at once.

    Reads the YAML as written, before anything resolves it, so no generic check can preempt these rules.
    """
    for index, model in enumerate(raw.models):
        groups = model.server_groups
        if not any(g.engine_kind == EngineKind.DIFFUSION for g in groups):
            continue
        gpus_per_engine = [
            next(
                n
                for n in (g.num_gpus_per_engine, model.num_gpus_per_engine, args.rollout_num_gpus_per_engine)
                if n is not None
            )
            for g in groups
        ]
        owned_overrides = sorted({key for g in groups for key in g.overrides if key in MILES_OWNED_DIFFUSION_ARGS})
        broken = [
            rule
            for rule, holds in [
                ("update_weights must be set to false", model.update_weights is False),
                ("it must not be the first model, whose router serves the policy", index > 0),
                ("it must not be named eval, the name of the text eval fleet", model.name != "eval"),
                (
                    "every server group must set engine_kind: diffusion",
                    all(g.engine_kind == EngineKind.DIFFUSION for g in groups),
                ),
                (
                    "--router miles is required, since sgl-router has no image route",
                    RouterKind(args.router) == RouterKind.MILES,
                ),
                (
                    "every server group must be worker_type: regular",
                    all(g.worker_type == WorkerType.REGULAR for g in groups),
                ),
                (
                    f"num_gpus_per_engine must be 1 to {args.num_gpus_per_node}, so an engine fits on one node",
                    all(1 <= n <= args.num_gpus_per_node for n in gpus_per_engine),
                ),
                (
                    "num_gpus must be a multiple of num_gpus_per_engine, so every reserved GPU serves an engine",
                    all(n < 1 or g.num_gpus % n == 0 for g, n in zip(groups, gpus_per_engine, strict=True)),
                ),
                (f"overrides must not set what Miles sets for the engine: {owned_overrides}", not owned_overrides),
                ("--colocate is not supported", not args.colocate),
            ]
            if not holds
        ]
        if broken:
            raise ValueError(f"Diffusion model '{model.name}' breaks these rules: " + "; ".join(broken))


def _default_role(name: str, server_groups: list[ServerGroupConfig]) -> ModelRole:
    if name == "eval":
        return ModelRole.EVAL
    if any(g.engine_kind == EngineKind.DIFFUSION for g in server_groups):
        return ModelRole.DIFFUSION
    return ModelRole.POLICY


def _validate_roles(models: list[ModelConfig]) -> None:
    for index, model in enumerate(models):
        is_diffusion = model.engine_kind == EngineKind.DIFFUSION
        rules = [
            # The eval fleet is still found by its name, so the name and the role must agree.
            ("only the model named eval has role eval", (model.role == ModelRole.EVAL) == (model.name == "eval")),
            ("role diffusion is for diffusion models only", (model.role == ModelRole.DIFFUSION) == is_diffusion),
        ]
        if model.role == ModelRole.REWARD:
            rules += [
                ("update_weights must be false", not model.update_weights),
                ("it must not be the first model, whose router serves the policy", index > 0),
                # Offloaded engines drop their weights at startup, and only update_weights models get theirs back.
                (
                    "its GPUs must not be offloaded for the trainer, which would lose its weights "
                    "(use --no-offload-rollout)",
                    not any(group.needs_offload for group in model.server_groups),
                ),
            ]
        broken = [rule for rule, holds in rules if not holds]
        if broken:
            raise ValueError(
                f"Model '{model.name}' with role {model.role.value} breaks these rules: " + "; ".join(broken)
            )


def _extract_base_args(args: Namespace) -> dict[str, Any]:
    parser = argparse.ArgumentParser(add_help=False)
    _add_prefixed_primary_server_args(parser)
    values = vars(args)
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
        _validate_diffusion_models(config, args)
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
