from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.loss.hub.logit_processors import SelectedTokenLogProbs, get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.score_centering_loss import score_candidates
from miles.backends.training_utils.parallel import ParallelState, set_parallel_state
from miles.utils.score_centering import validate_score_centering_args


def _single_rank_parallel_state() -> ParallelState:
    alone = SimpleNamespace(rank=0, size=1, group=None, gloo_group=None)
    return ParallelState(
        intra_dp=alone,
        intra_dp_cp=alone,
        cp=alone,
        tp=alone,
        pp=alone,
        ep=alone,
        etp=alone,
        indep_dp=alone,
        meshes={},
        is_pp_last_stage=True,
        vpp_size=1,
    )


def _sc_args(
    *,
    advantage_estimator: str = "grpo",
    use_sampling_support_replay: bool = False,
    use_kl_loss: bool = False,
    entropy_coef: float = 0.0,
    observe_training_entropy: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        loss_type="score_centering",
        advantage_estimator=advantage_estimator,
        qkv_format="thd",
        true_on_policy_mode=False,
        rollout_temperature=1.0,
        rollout_top_k=128 if use_sampling_support_replay else -1,
        rollout_top_p=0.95 if use_sampling_support_replay else 1.0,
        rollout_top_logprobs_num=4,
        score_centering_is="mis",
        score_centering_tis_clip=2.0,
        score_centering_mis_low=0.2,
        score_centering_mis_high=5.0,
        use_sampling_support_replay=use_sampling_support_replay,
        use_kl_loss=use_kl_loss,
        use_tis=False,
        custom_tis_function_path=None,
        use_opsm=False,
        recompute_logprobs_via_prefill=False,
        custom_pg_loss_reducer_function_path=None,
        multi_lora=False,
        use_opd=False,
        custom_convert_samples_to_train_data_path=None,
        sglang_speculative_algorithm=None,
        sglang_speculative_accept_threshold_single=1.0,
        sglang_speculative_accept_threshold_acc=1.0,
        entropy_coef=entropy_coef,
        observe_training_entropy=observe_training_entropy,
        train_backend="fsdp",
        backend=SimpleNamespace(calculate_per_token_loss=False, vocab_size=None),
    )


@pytest.mark.parametrize("use_sampling_support_replay", [False, True])
@pytest.mark.parametrize("use_kl_loss", [False, True])
def test_selected_token_logprobs_matches_score_candidates(use_sampling_support_replay: bool, use_kl_loss: bool):
    set_parallel_state(_single_rank_parallel_state())
    torch.manual_seed(0)
    total_lengths = [6, 5]
    response_lengths = [3, 2]
    t_total, vocab, k = sum(total_lengths), 24, 4
    logits = torch.randn(t_total, vocab, requires_grad=True)

    tokens = torch.randint(0, vocab, (t_total,))
    resp_pos = torch.cat([torch.arange(2, 5), torch.arange(8, 10)])
    cand_ids = torch.randint(0, vocab, (resp_pos.numel(), k))
    cand_ids[1, 2:] = -1

    full_ids = torch.full((t_total, 1 + k), -1, dtype=torch.long)
    full_ids[:, 0] = tokens.roll(-1)
    full_ids[resp_pos, 1:] = cand_ids

    full_lp = torch.log_softmax(logits, dim=-1)
    gathered = torch.where(full_ids >= 0, full_lp.gather(1, full_ids.clamp(min=0)), 0.0)
    full_ent = -(full_lp.exp() * full_lp).sum(dim=-1)

    args = _sc_args(
        use_sampling_support_replay=use_sampling_support_replay,
        use_kl_loss=use_kl_loss,
        entropy_coef=0.1,
    )
    packed = SelectedTokenLogProbs(gathered.unsqueeze(0), full_ent.unsqueeze(0))
    got = packed.response_slices(
        args=args,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=True,
        entropy_requires_grad=True,
        candidate_ids=cand_ids,
    )

    resp_ids = torch.cat((full_ids[resp_pos, :1], cand_ids), dim=-1)
    want = score_candidates(args, logits[resp_pos], resp_ids, chunk_size=4)

    valid_cols = torch.cat(
        (torch.ones((cand_ids.shape[0], 1), dtype=torch.bool), cand_ids >= 0),
        dim=-1,
    )
    torch.testing.assert_close(got["selected"][valid_cols], want["selected"][valid_cols], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got["entropy"], want["entropy"], atol=1e-6, rtol=1e-6)
    if use_kl_loss:
        torch.testing.assert_close(got["kl_log_probs"], want["kl_log_probs"], atol=1e-6, rtol=1e-6)
    else:
        assert "kl_log_probs" not in got


def test_get_log_probs_and_entropy_accepts_selected_token_logprobs():
    set_parallel_state(_single_rank_parallel_state())
    selected = torch.randn(1, 7, 5)
    entropy = torch.rand(1, 7)
    out = get_log_probs_and_entropy(
        SelectedTokenLogProbs(selected, entropy),
        args=_sc_args(),
        unconcat_tokens=[torch.zeros(7, dtype=torch.long)],
        total_lengths=[7],
        response_lengths=[3],
        with_entropy=True,
        entropy_requires_grad=False,
    )
    torch.testing.assert_close(out["log_probs"][0], selected[0, 3:6, 0])
    torch.testing.assert_close(out["entropy"][0], entropy[0, 3:6])
    assert not out["entropy"][0].requires_grad


@pytest.mark.parametrize("estimator", ["grpo"])
def test_validate_score_centering_args_accepts_supported_estimators(estimator: str):
    validate_score_centering_args(
        _sc_args(advantage_estimator=estimator), sglang=SimpleNamespace(generating_engine_args=lambda: ())
    )


def test_validate_score_centering_args_rejects_unsupported_estimator():
    with pytest.raises(ValueError, match="grpo"):
        validate_score_centering_args(
            _sc_args(advantage_estimator="ppo"), sglang=SimpleNamespace(generating_engine_args=lambda: ())
        )
