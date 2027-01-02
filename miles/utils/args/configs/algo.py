import argparse

from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.fipo import FIPO_VALID_KL_MODES, FipoConfig


def _parse_optional_float(value: str) -> float | None:
    return None if value.strip().lower() in ("none", "null") else float(value)


class AlgoConfig(BaseConfig):
    use_critic: bool
    # Derived in miles_validate_args: a sample whose loss is identically zero, or whose advantage is exactly
    # zero, cannot change the update. False is the safe value: every sample is trained on.
    sample_without_loss_has_no_gradient: bool = False
    zero_advantage_has_no_gradient: bool = False

    ref_load: A[
        str | None,
        Arg(
            help=(
                "The checkpoint for reference model. "
                "When --load is not set, this will be used as the initial checkpoint for training. "
            )
        ),
    ] = None
    ref_ckpt_step: A[
        int | None,
        Arg(help="The checkpoint step for reference model. "),
    ] = None
    save_hf: A[
        str | None,
        Arg(
            help=(
                "Path to save the model in HuggingFace format when using Megatron backend. "
                "The model will be saved to `save_hf.format(rollout_id)`. "
            )
        ),
    ] = None
    save_trigger_sentinel: A[
        str | None,
        Arg(
            help=(
                "Path to a sentinel file for externally-triggered checkpoint saving. If the file "
                "exists at an iteration's save point, a checkpoint is saved and the file is removed."
            )
        ),
    ] = None
    keep_recent_checkpoints: A[
        int | None,
        Arg(
            help=(
                "Checkpoint decay: after each save, keep this many newest checkpoint steps and, of the older "
                "ones, only every --keep-checkpoint-every-th rollout. Off when unset."
            )
        ),
    ] = None
    keep_checkpoint_every: A[
        int | None,
        Arg(
            help=(
                "Checkpoint decay: keep every Nth rollout older than the newest --keep-recent-checkpoints. "
                "Must be a multiple of --save-interval."
            )
        ),
    ] = None
    custom_megatron_post_save_hook_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Path to a custom function invoked on rank 0 after every checkpoint save. "
                "Signature: def hook(args, rollout_id: int, checkpoint_dir: str, "
                "hf_checkpoint_dir: str | None) -> None."
            ),
        ),
    ] = None
    custom_checkpointer_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Path to a factory that builds the driver's checkpointer, replacing the in-place save on the "
                "--save-interval schedule. Signature: def factory(args, context: "
                "miles.ray.checkpointer.CheckpointerContext) -> miles.ray.checkpointer.Checkpointer. The factory "
                "may declare its own flags (a config_class), registered only when it is selected."
            ),
        ),
    ] = None
    save_finalize_timeout_s: A[
        float,
        Arg(
            help=(
                "Seconds an installed checkpointer waits on each finalize of a pending async save or engine weights "
                "export, including time queued behind a train step. Past it, the trainer cell that wrote the save is "
                "killed and the save is lost."
            )
        ),
    ] = 3600.0
    save_engine_weights_interval: A[
        int | None,
        Arg(
            help=(
                "Every N rollouts, and on the last one, the weight update also writes the weights it sends to the "
                "rollout engines next to that step's checkpoint, in --save-engine-weights-format, so an engine can "
                "start from the step. Must be a multiple of --save-interval and --update-weights-interval. Off when "
                "unset."
            )
        ),
    ] = None
    save_engine_weights_format: A[
        str,
        Arg(
            help=(
                "'hf': the tensors the engines receive, as an HF checkpoint in the engines' format (quantized ones "
                "included) that any engine loads; needs a weight transfer that gives every rank every bucket. "
                "Any other value is an encoding the weight transfer protocol writes itself."
            )
        ),
    ] = "hf"
    num_critic_only_steps: A[
        int,
        Arg(
            help=(
                "Number of initial rollout steps where only the critic trains (value-function warmup) "
                "while the actor stays frozen. Only takes effect when --advantage-estimator is ppo."
            )
        ),
    ] = 0
    critic_load: A[str | None, Arg(help="The checkpoint for critic model.")] = None
    critic_save: A[
        str | None,
        Arg(
            help=(
                "Where to save critic checkpoints. If not set, it defaults to the --save path with a "
                "'_critic' suffix appended, e.g. --save /ckpts/run1 saves the critic to /ckpts/run1_critic."
            )
        ),
    ] = None
    critic_lr: A[float | None, Arg(help="The lr for critic model")] = None
    critic_lr_warmup_iters: A[
        int,
        Arg(help="number of iterations to linearly warmup for critic model."),
    ] = 0

    eps_clip: A[float, Arg(help="PPO clip range")] = 0.2
    eps_clip_high: A[float | None, Arg(help="PPO clip upper range")] = None
    eps_clip_c: A[
        float | None,
        Arg(help="lower bound of the value for Dual-clip PPO from https://arxiv.org/pdf/1912.09729"),
    ] = None
    value_clip: A[float, Arg(help="the clip for value loss")] = 0.2
    kl_coef: A[
        float,
        Arg(
            help="KL penalty coefficient for reward shaping. This is applied to the reward signal before advantage calculation."
        ),
    ] = 0.00
    loss_type: A[
        str,
        Arg(
            choices=["policy_loss", "fipo_loss", "sft_loss", "custom_loss", "score_centering"],
            help=(
                "Choose policy_loss for PPO, fipo_loss for Future-KL weighted PPO, sft_loss for supervised "
                "fine-tuning, score_centering for score centering, or custom_loss with --custom-loss-function-path."
            ),
        ),
    ] = "policy_loss"
    fipo_gamma: A[float, Arg(help="Per-token discount for future KL.")] = FipoConfig.gamma
    fipo_alpha: A[float, Arg(help="Scale future KL before exponentiation.")] = FipoConfig.alpha
    fipo_kl_mode: A[str, Arg(choices=list(FIPO_VALID_KL_MODES), help="Token KL estimator.")] = FipoConfig.kl_mode
    fipo_clip_low: A[float | None, Arg(type_parser=_parse_optional_float, help="Lower influence bound or none.")] = (
        FipoConfig.clip_low
    )
    fipo_clip_high: A[float | None, Arg(type_parser=_parse_optional_float, help="Upper influence bound or none.")] = (
        FipoConfig.clip_high
    )
    fipo_safety_threshold: A[
        float | None,
        Arg(type_parser=_parse_optional_float, help="Ratio triggering the negative-advantage cap or none."),
    ] = FipoConfig.safety_threshold
    fipo_safety_min_weight: A[float, Arg(help="Minimum influence when the safety cap applies.")] = (
        FipoConfig.safety_min_weight
    )
    fipo_dual_clip_participation_mask: A[
        bool, Arg(action=argparse.BooleanOptionalAction, help="Exclude ratios above --eps-clip-c from future KL.")
    ] = FipoConfig.dual_clip_participation_mask
    fipo_max_future_kl: A[float, Arg(help="Absolute limit on scaled future KL before exponentiation.")] = (
        FipoConfig.max_future_kl
    )
    fipo_chunk_size: A[int, Arg(help="Block width of the discounted suffix scan.")] = FipoConfig.chunk_size
    score_centering_is: A[str, Arg(choices=["none", "tis", "mis"])] = "none"
    score_centering_tis_clip: A[float, Arg()] = 2.0
    score_centering_mis_low: A[float, Arg()] = 0.5
    score_centering_mis_high: A[float, Arg()] = 5.0
    custom_loss_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Path to the custom loss function, if the loss_type is `custom_loss`, "
                "we will use this function to calculate the loss. "
            ),
        ),
    ] = None
    kl_loss_type: A[
        str,
        Arg(
            choices=["k1", "k2", "k3", "low_var_kl"],
            help="Choose KL loss type: kl, k2, k3, low_var_kl",
        ),
    ] = "k1"
    advantage_estimator: A[
        str,
        Arg(
            choices=["grpo", "gspo", "reinforce_plus_plus", "reinforce_plus_plus_baseline", "ppo"],
            help=(
                "Advantage estimator to use. Note: on-policy distillation (OPD) is now orthogonal "
                "to the advantage estimator. Use --opd-kl-coef > 0 to enable OPD on top of any estimator."
            ),
        ),
    ] = "grpo"
    compute_advantages_and_returns: A[
        bool,
        Arg(
            cli_name="--disable-compute-advantages-and-returns",
            action="store_false",
            help=(
                "Whether to disable computing advantages and returns. "
                "If set, we will not compute the advantages and returns, "
                "This is useful for sft or custom loss function."
            ),
        ),
    ] = True
    use_kl_loss: A[bool, Arg(help="whether to use KL loss from GRPO")] = False
    kl_loss_coef: A[
        float,
        Arg(help="KL penalty coefficient for the loss function. This is added to the final PPO loss."),
    ] = 0.0
    use_unbiased_kl: A[
        bool,
        Arg(help="Whether to enable unbiased KL estimation."),
    ] = False
    ref_update_interval: A[
        int | None,
        Arg(help="Interval (in rollout steps) to update ref model from actor. If None, ref model is not updated."),
    ] = None
    entropy_coef: A[float, Arg(help="Entropy loss coef")] = 0.0
    gamma: A[float, Arg(help="PPO GAE gamma")] = 1.0
    lambd: A[float, Arg(help="PPO GAE lambd")] = 1.0
    normalize_advantages: A[bool, Arg()] = False
    use_rollout_entropy: A[
        bool,
        Arg(
            help=(
                "Whether to calculate the entropy when calculating the logprobs from actor and reference model. "
                "This is useful for doing special loss mask."
            )
        ),
    ] = False
    observe_training_entropy: A[
        bool,
        Arg(
            help=(
                "Compute training entropy as a logged metric even when --entropy-coef is 0. "
                "When the coefficient is 0, the observed entropy is detached and does not affect backward."
            )
        ),
    ] = False
    get_mismatch_metrics: A[
        bool,
        Arg(help="Whether to calculate the mismatch metrics."),
    ] = False
    reset_optimizer_states: A[
        bool,
        Arg(
            help=(
                "Whether to reset optimizer states after each rollout. "
                "If enabled, the optimizer's history will be cleared at the end of each rollout, which can sometimes help with training stability or fulfill specific experiment requirements."
            )
        ),
    ] = False
    use_rollout_logprobs: A[
        bool,
        Arg(
            help=(
                "Whether to use the rollout logprobs when calculating the importance sampling ratios. "
                "If not set, we will use the logprobs from the actor model."
            )
        ),
    ] = False
    skip_actor_forward_only: A[
        bool | None,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Skip separate actor scoring for one optimizer step per rollout. Megatron and TorchTitan "
                "on TPU skip automatically when safe. Use --no-skip-actor-forward-only to keep scoring."
            ),
        ),
    ] = None
    # Off-Policy Correction using Importance Sampling: https://fengyao.notion.site/off-policy-rl
    use_tis: A[
        bool,
        Arg(help="Enable TIS from https://fengyao.notion.site/off-policy-rl#279721e3f6c48092bbe2fcfe0e9c6b33."),
    ] = False
    tis_clip: A[
        float,
        Arg(help="Clipping threshold C for importance sampling ratios to control variance."),
    ] = 2.0
    tis_clip_low: A[
        float,
        Arg(help="Lower bound clipping threshold C for importance sampling ratios to control variance."),
    ] = 0
    custom_tis_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help="Path to the custom TIS/RS function (e.g., examples/infra_features/train_infer_mismatch_helper/mis.py:compute_mis_weights_with_cp).",
        ),
    ] = None
    custom_pg_loss_reducer_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help="Path to a custom reducer function for pg_loss only. When set, pg_loss will use this custom reducer while other metrics (pg_clipfrac, ppo_kl, entropy_loss, etc.) still use the default sum_of_sample_mean. (e.g., examples.experimental.DrGRPO.custom_reducer.get_pg_loss_reducer).",
        ),
    ] = None

    use_routing_replay: A[
        bool,
        Arg(help="The routing replay technique from https://arxiv.org/abs/2507.18071"),
    ] = False
    use_rollout_routing_replay: A[
        bool,
        Arg(
            help=(
                "The rollout routing replay technique from https://arxiv.org/abs/2510.11370 (R3): "
                "replay the rollout's MoE routing in training. MoE-only; the GLM-5 launchers pass it "
                "explicitly."
            )
        ),
    ] = False
    use_rollout_routing_replay_forcing: A[
        bool,
        Arg(
            help=(
                "Requires --use-rollout-routing-replay and --use-session-server (v1 or v2). SGLang reuses the MoE "
                "routes it first computed for a session's tokens whenever it re-prefills them, and refuses a turn "
                "whose routes it no longer holds, which aborts that sample. See docs/advanced/miles-router.md."
            )
        ),
    ] = False
    use_indexer_replay: A[
        bool,
        Arg(help="Replay indexer topk decisions for layers with indexers."),
    ] = False
    use_rollout_indexer_replay: A[
        bool,
        Arg(help="Replay indexer topk from rollout during training."),
    ] = False
    score_untrained_samples: A[
        bool,
        Arg(
            help=(
                "Samples that cannot change the gradient (no loss tokens, or a zero advantage under a pure "
                "policy-gradient loss) are left out of training. With this flag the trainer still scores them, "
                "forward only, so the rollout/* log-prob metrics and rollout/train_rollout_logprob_abs_diff keep "
                "covering every sample but at most dp_size - 1, which cannot give every rank the same count. "
                "Requires a single pipeline stage without --indep-dp and, on torch-native, dynamic shapes."
            )
        ),
    ] = False
    use_opsm: A[
        bool,
        Arg(help="Whether to enable Off-Policy Sequence Masking (OPSM)."),
    ] = False
    opsm_delta: A[
        float,
        Arg(help="The threshold for Off-Policy Sequence Masking (OPSM)."),
    ] = 1e-4


class AlgoRolloutOnlyConfig(BaseConfig):
    grpo_std_normalization: A[
        bool,
        Arg(
            cli_name="--disable-grpo-std-normalization",
            action="store_false",
            help="from Dr.GRPO https://arxiv.org/pdf/2503.20783",
        ),
    ] = True
    rewards_normalization: A[
        bool,
        Arg(
            cli_name="--disable-rewards-normalization",
            action="store_false",
            help="Disable rewards normalization",
        ),
    ] = True
