from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

DEFAULT_ENV_MODULE = "examples.geo3k_vlm.multi_turn.env_geo3k"


class BaseInteractionEnv:
    """
    Base class that defines the explicit contract for interaction environments.
    """

    def reset(self):
        raise NotImplementedError

    def step(self, response_text: str):
        raise NotImplementedError

    def close(self):
        pass

    def format_observation(self, observation: dict) -> dict:
        observation = observation or {}
        content = []
        multimodal = observation.get("multi_modal_data") or {}

        for _, images in multimodal.items():
            for image in images:
                content.append({"type": "image", "image": image})

        content.append({"type": "text", "text": observation.get("obs_str", "")})
        return {"role": "user", "content": content}


def load_env_module(env_path: str | None):
    """Load an interaction environment module from a dotted module path or a ``.py`` file path."""
    target = env_path or DEFAULT_ENV_MODULE
    module_path = Path(target)
    if module_path.suffix == ".py" and module_path.exists():
        spec = importlib.util.spec_from_file_location(f"rollout_env_{module_path.stem}", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import environment module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(target)


def build_env(env_module: Any, sample: Any, args: Any) -> BaseInteractionEnv:
    """Instantiate the interaction environment using the module's ``build_env(sample, args)`` factory."""
    build_fn = env_module.build_env
    if not callable(build_fn):
        raise ValueError("Environment module must expose a callable `build_env(sample, args)`.")
    try:
        return build_fn(sample=sample, args=args)
    except TypeError:
        return build_fn(sample, args)
