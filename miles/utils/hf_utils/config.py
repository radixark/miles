"""HuggingFace config loader with model-type alias registration and overrides.

`load_hf_config` is the single entry point miles uses to load an HF config from a
local checkpoint. It supports 2 customizations:

- Registers model_type aliases before calling AutoConfig, in case the model is
  not recognized in huggingface.
- Accepts an `overrides` dict applied via setattr after loading, so callers can
  adjust fields without touching the checkpoint.

The default behavior is exactly the same as `AutoConfig.from_pretrained`.
"""

import importlib
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from transformers.utils import cached_file
from transformers.utils.hub import extract_commit_hash


@dataclass(frozen=True)
class _HFConfigAlias:
    model_type: str
    base_module: str
    base_class: str
    compat_class_name: str
    auto_model_classes: tuple = (AutoModelForCausalLM,)
    # Set True to override transformers' native config.
    override_hf_native: bool = False
    # Name of a module-level function applied to the config kwargs before the base __init__.
    normalize_kwargs: str | None = None


# DeepSeek-V4.1's vision_config, under the names the trainer's tower reads. The processor's own fields
# (resize limits) stay out: the trainer preprocesses through SGLang's strategy, which reads its own config.
_V41_VISION_FIELDS = {
    "num_hidden_layers": "vision_n_layers",
    "hidden_size": "vision_dim",
    "num_attention_heads": "vision_n_heads",
    "intermediate_size": "vision_inter_dim",
    "patch_size": "vision_patch_size",
    "rope_theta": "vision_rope_theta",
    "downsample_ratio": "vision_downsample_ratio",
}


def _normalize_deepseek_v41_kwargs(kwargs: dict) -> dict:
    """Flatten the composite HF config: text_config holds the decoder, vision_config the frozen tower.

    Every V4.1 layer is MoE, so DeepseekV3Config's first_k_dense_replace=3 default does not apply.
    """
    kwargs = dict(kwargs)
    text = kwargs.pop("text_config", None)
    vision = kwargs.pop("vision_config", None) or {}
    if isinstance(text, dict):
        text = dict(text)
        text.pop("model_type", None)
        kwargs = {**text, **kwargs}
    for source, target in _V41_VISION_FIELDS.items():
        if source in vision:
            kwargs.setdefault(target, vision[source])
    # A checkpoint cast without its vision tensors has no vision_config, and trains as text-only.
    kwargs.setdefault("vision_n_layers", 0)
    kwargs.setdefault("first_k_dense_replace", 0)
    return kwargs


def _normalize_qwen4_moe_kwargs(kwargs: dict) -> dict:
    """Qwen4 ships the Qwen4Exp schema under new model_type names; point the nested configs back at it."""
    kwargs = dict(kwargs)
    for key, sub_model_type in (("text_config", "qwen4_exp_text"), ("vision_config", "qwen4_exp_vision")):
        if isinstance(kwargs.get(key), dict):
            kwargs[key] = {**kwargs[key], "model_type": sub_model_type}
    return kwargs


_CONFIG_ALIASES: tuple[_HFConfigAlias, ...] = (
    _HFConfigAlias(
        model_type="deepseek_v32",
        base_module="transformers.models.deepseek_v3.configuration_deepseek_v3",
        base_class="DeepseekV3Config",
        compat_class_name="DeepseekV32Config",
        override_hf_native=True,
    ),
    _HFConfigAlias(
        model_type="deepseek_v41",
        base_module="transformers.models.deepseek_v3.configuration_deepseek_v3",
        base_class="DeepseekV3Config",
        compat_class_name="DeepseekV41Config",
        auto_model_classes=(),
        override_hf_native=True,
        normalize_kwargs="_normalize_deepseek_v41_kwargs",
    ),
    _HFConfigAlias(
        model_type="qwen4_moe",
        base_module="transformers.models.qwen4_exp.configuration_qwen4_exp",
        base_class="Qwen4ExpConfig",
        compat_class_name="Qwen4MoeConfig",
        # the HF model carries the per-expert -> packed conversion that LoRA adapter naming resolves through
        auto_model_classes=(AutoModelForImageTextToText,),
        normalize_kwargs="_normalize_qwen4_moe_kwargs",
    ),
)

_REGISTERED_ALIASES: set[str] = set()


def register_hf_config_aliases() -> None:
    """Register miles model_type aliases with transformers. Idempotent.

    Already called inside `load_hf_config` and `load_tokenizer`. Only call
    directly before a third-party entry point that won't go through either
    (e.g. megatron's `_build_tokenizer`).
    """
    for alias in _CONFIG_ALIASES:
        if alias.model_type in _REGISTERED_ALIASES:
            continue
        if alias.model_type in CONFIG_MAPPING_NAMES and not alias.override_hf_native:
            raise RuntimeError(
                f"transformers now natively supports model_type={alias.model_type!r}; "
                f"set override_hf_native=True to override."
            )
        module = importlib.import_module(alias.base_module)
        base_config = getattr(
            module, alias.base_class
        )  # config-access-exempt: attribute selected at runtime from alias.base_class
        attrs = {"model_type": alias.model_type, "__module__": __name__}
        if alias.normalize_kwargs is not None:
            normalize = globals()[alias.normalize_kwargs]
            model_type = alias.model_type

            def __init__(self, *args, _normalize=normalize, _model_type=model_type, _base=base_config, **kwargs):
                kwargs = _normalize(kwargs)
                kwargs["model_type"] = _model_type
                _base.__init__(self, *args, **kwargs)

            attrs["__init__"] = __init__
        compat_config = type(alias.compat_class_name, (base_config,), attrs)
        AutoConfig.register(alias.model_type, compat_config, exist_ok=alias.override_hf_native)
        for auto_cls in alias.auto_model_classes:
            base_model_cls = auto_cls._model_mapping[base_config]
            compat_model_cls = type(
                base_model_cls.__name__, (base_model_cls,), {"config_class": compat_config, "__module__": __name__}
            )
            auto_cls.register(compat_config, compat_model_cls, exist_ok=alias.override_hf_native)
        _REGISTERED_ALIASES.add(alias.model_type)

    try:
        import sglang.srt.configs.inkling  # noqa: F401
    except ImportError:
        pass
    try:
        import sglang.srt.configs.inkling2  # noqa: F401
    except ImportError:
        pass

    try:
        import sglang.srt.configs.muse_spark  # noqa: F401
    except ImportError:
        pass

    # Ergo exports ship no config code; sglang's config class is the only definition of model_type "ergo"
    try:
        from sglang.srt.configs.ergo import ErgoConfig

        AutoConfig.register(ErgoConfig.model_type, ErgoConfig, exist_ok=True)
    except ImportError:
        pass

    try:
        from sglang.srt.configs.beam import BeamConfig
    except ImportError:
        pass
    else:
        AutoConfig.register("beam", BeamConfig, exist_ok=True)


def resolve_hf_checkpoint(checkpoint: str) -> tuple[str, str | None]:
    """Pin a local directory or Hub commit before loading any training assets."""
    directory = Path(checkpoint)
    if directory.is_dir():
        return str(directory.resolve(strict=True)), None
    config = cached_file(checkpoint, "config.json")
    revision = extract_commit_hash(config, None)
    if revision is None:
        raise ValueError(f"Cannot identify the Hub revision of {checkpoint} for HF export")
    return checkpoint, revision


def load_hf_config(
    checkpoint_path: str,
    *,
    overrides: dict | None = None,
    trust_remote_code: bool = True,
    **autoconfig_kwargs,
):
    """Load an HF config from a local checkpoint.

    Registers model aliases first for pre-set aliases.

    overrides: optional dict of attributes to setattr on the returned config
        after loading. Lets callers patch fields without mutating the checkpoint.
    """
    register_hf_config_aliases()
    config = AutoConfig.from_pretrained(checkpoint_path, trust_remote_code=trust_remote_code, **autoconfig_kwargs)
    # MiniMax-M3's remote config class keeps the nested text config as a plain dict
    if isinstance(getattr(config, "text_config", None), dict):  # config-access-exempt: optional key
        config.text_config = PretrainedConfig.from_dict(config.text_config)

    if overrides:
        for key, value in overrides.items():
            setattr(config, key, value)
    return config


def is_dsa(hf_config) -> bool:
    return getattr(hf_config, "model_type", None) in (
        "deepseek_v32",
        "glm_moe_dsa",
        "glm5_next",
        "kimi_k31",
    )  # config-access-exempt: model-family schemas differ in optional model_type metadata


# Written by HF exports after all ranks finish, so consumers can tell finished from partial.
HF_EXPORT_COMPLETE_MARKER = ".complete"


def is_complete_hf_export(path: str | Path) -> bool:
    return (Path(path) / HF_EXPORT_COMPLETE_MARKER).exists()


def native_hf_protected_paths(args, source: str | Path) -> tuple[str | Path | None, ...]:
    # Creating a local directory named after a Hub ID would shadow the repo on restart.
    return (source, args.ref_load, *args.sglang.engine_model_paths, args.backend.load, args.backend.save)


def validate_hf_export_dirs(save_hf: str | None, eval_hf_dir: str, rollout_id: int) -> Path:
    """Eval retires its snapshots, so its staging tree must not own periodic exports."""
    if not eval_hf_dir.strip():
        raise ValueError("--eval-hf-dir requires a nonempty staging directory")
    staging = Path(eval_hf_dir).resolve()
    if save_hf is None:
        return staging
    periodic = Path(save_hf.format(rollout_id=rollout_id)).resolve()
    if periodic.is_relative_to(staging) or staging.is_relative_to(periodic):
        raise ValueError(
            f"--save-hf {periodic} overlaps --eval-hf-dir {staging}. "
            "Choose separate directories or omit --eval-hf-dir to reuse periodic checkpoints."
        )
    return staging
