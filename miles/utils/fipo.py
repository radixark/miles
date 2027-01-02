"""Launch configuration for Future-KL Influenced Policy Optimization (arXiv:2603.19835)."""

import math
from argparse import Namespace
from dataclasses import dataclass

FIPO_DEFAULT_DECAY_RATE = 32.0
FIPO_VALID_KL_MODES = ("k1", "k2", "k3")


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return value


def half_life_to_gamma(decay_rate: float) -> float:
    """Convert a half-life in response tokens to a per-token discount."""
    if _finite("decay_rate", decay_rate) <= 0:
        raise ValueError("decay_rate must be positive")
    return 2.0 ** (-1.0 / float(decay_rate))


FIPO_DEFAULT_GAMMA = half_life_to_gamma(FIPO_DEFAULT_DECAY_RATE)


def validate_fipo_eps_clip_c(eps_clip_c: float | None, *, dual_clip: bool) -> None:
    minimum = 1 if dual_clip else 0
    if eps_clip_c is not None and _finite("--eps-clip-c", eps_clip_c) <= minimum:
        raise ValueError(f"--eps-clip-c must be greater than {minimum} for FIPO")


def validate_fipo_scan(gamma: float, chunk_size: int) -> None:
    if not 0 <= _finite("gamma", gamma) <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")


@dataclass(frozen=True)
class FipoConfig:
    gamma: float = FIPO_DEFAULT_GAMMA
    alpha: float = 1.0
    kl_mode: str = "k1"
    clip_low: float | None = 1.0
    clip_high: float | None = 1.2
    safety_threshold: float | None = 2.0
    safety_min_weight: float = 0.8
    dual_clip_participation_mask: bool = True
    max_future_kl: float = 20.0
    chunk_size: int = 128

    def __post_init__(self) -> None:
        validate_fipo_scan(self.gamma, self.chunk_size)
        if _finite("alpha", self.alpha) < 0:
            raise ValueError("alpha must be non-negative")
        if self.kl_mode not in FIPO_VALID_KL_MODES:
            raise ValueError(f"kl_mode must be one of {FIPO_VALID_KL_MODES}")
        if self.clip_low is not None and _finite("clip_low", self.clip_low) < 0:
            raise ValueError("clip_low must be non-negative")
        if self.clip_high is not None and _finite("clip_high", self.clip_high) <= 0:
            raise ValueError("clip_high must be positive")
        if self.clip_low is not None and self.clip_high is not None and self.clip_low > self.clip_high:
            raise ValueError("clip_low must not exceed clip_high")
        if self.safety_threshold is not None and _finite("safety_threshold", self.safety_threshold) <= 0:
            raise ValueError("safety_threshold must be positive")
        if not 0 <= _finite("safety_min_weight", self.safety_min_weight) <= 1:
            raise ValueError("safety_min_weight must be in [0, 1]")
        if not isinstance(self.dual_clip_participation_mask, bool):
            raise ValueError("dual_clip_participation_mask must be a boolean")
        if _finite("max_future_kl", self.max_future_kl) <= 0:
            raise ValueError("max_future_kl must be positive")

    @classmethod
    def from_args(cls, args: Namespace) -> "FipoConfig":
        if args.advantage_estimator == "gspo":
            raise ValueError("FIPO requires token-level ratios and is incompatible with --advantage-estimator gspo")
        # PPO still applies dual clipping when only the Future-KL participation mask is disabled.
        validate_fipo_eps_clip_c(args.eps_clip_c, dual_clip=True)
        return cls(
            gamma=args.fipo_gamma,
            alpha=args.fipo_alpha,
            kl_mode=args.fipo_kl_mode,
            clip_low=args.fipo_clip_low,
            clip_high=args.fipo_clip_high,
            safety_threshold=args.fipo_safety_threshold,
            safety_min_weight=args.fipo_safety_min_weight,
            dual_clip_participation_mask=args.fipo_dual_clip_participation_mask,
            max_future_kl=args.fipo_max_future_kl,
            chunk_size=args.fipo_chunk_size,
        )


def validate_fipo_args(args: Namespace) -> None:
    if args.loss_type == "fipo_loss":
        FipoConfig.from_args(args)
