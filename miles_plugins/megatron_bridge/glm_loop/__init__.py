"""Megatron-Bridge support for GLM LoopLM (``GlmLoopForConditionalGeneration``, model_type ``glm_loop``).

GLM-5's decoder (MLA, DSA with a shared indexer, MoE) whose loop layers run twice, between a prelude and a coda,
through two damp gates. This path trains on Megatron with ``--megatron-to-hf-mode bridge`` at PP 1 with TP, CP and EP;
see ``docs/models/glm/glm5-4.md``.

* :mod:`.config` flattens the checkpoint's ``text_config`` for GLM-5's bridge;
* :mod:`.bridge` registers :class:`~.bridge.GlmLoopBridge` and its provider, which refuses the layouts the loop does
  not run;
* :mod:`.loop` replaces the built decoder's forward and hooks Megatron-Core's DSA for the cycle-1 attention.

Importing this package registers the bridge, and the HF config when nothing else registered ``glm_loop``.
"""

from miles_plugins.megatron_bridge.glm_loop import bridge  # noqa: F401  (registers GlmLoopBridge)
from miles_plugins.megatron_bridge.glm_loop.config import register_glm_loop_config

register_glm_loop_config()
