"""Per-architecture expert-selection hooks for rollout routing replay."""

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.utils.replay_base import routing_replay_manager


def _qwen3_router_forward(self, hidden_states):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = F.linear(hidden_states, self.weight)
    router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = self._miles_replay_topk(router_probs, self.top_k)
    if getattr(
        self, "norm_topk_prob", True
    ):  # config-access-exempt: router implementations differ in top-k normalization support
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
    router_top_value = router_top_value.to(router_logits.dtype)
    return router_logits, router_top_value, router_indices


def install_qwen3_router_replay(router: nn.Module) -> None:
    """Hook ``Qwen3MoeTopKRouter`` / ``Qwen3_5MoeTopKRouter``, whose forwards are identical apart
    from qwen3_5 always renormalizing."""
    router._miles_replay_topk = routing_replay_manager.get_topk_fn(
        lambda scores, k: torch.topk(scores, k, dim=-1), return_probs=True
    )
    router.forward = types.MethodType(_qwen3_router_forward, router)


def _glm4_moe_lite_router_forward(self, hidden_states):
    # Match Glm4MoeLiteTopkRouter.forward in Transformers 5.19.
    hidden_states = hidden_states.view(-1, self.hidden_dim)
    router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
    scores = router_logits.sigmoid()
    scores_for_choice = scores + self.e_score_correction_bias
    group_scores = (
        scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group).topk(2, dim=-1)[0].sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, self.num_group, self.num_experts // self.num_group)
        .reshape(-1, self.num_experts)
    )
    scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    # Rollout IDs can be int32. HF's eager experts use one_hot, which requires long indices.
    topk_indices = self._miles_replay_topk(scores_for_choice, self.top_k).long()
    # Replay can select experts outside the current groups. Gather from the unmasked scores.
    topk_weights = scores.gather(1, topk_indices)
    if self.norm_topk_prob:
        denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        topk_weights /= denominator
    topk_weights = topk_weights * self.routed_scaling_factor
    return router_logits, topk_weights, topk_indices


def install_glm4_moe_lite_router_replay(router: nn.Module) -> None:
    """Hook the final expert-selection top-k in ``Glm4MoeLiteTopkRouter``."""
    router._miles_replay_topk = routing_replay_manager.get_topk_fn(
        lambda scores, k: torch.topk(scores, k, dim=-1, sorted=False)[1], return_probs=False
    )
    router.forward = types.MethodType(_glm4_moe_lite_router_forward, router)
