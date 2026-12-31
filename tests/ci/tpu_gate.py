"""Compare TPU RL CI metrics against nightly history on the Actions runner, where Neon credentials live."""

import sys

from tests.ci.ci_register import CIRegistry, HWBackend
from tests.ci.ci_utils import build_store_from_env, gate_provenance_from_env, run_gate_hook
from tests.ci.metric_history import register_ci_gate

# Standard GPU RL metrics emitted by TorchTitan TPU (see miles/utils/tracking_utils/ci_history.py).
# perf/actor_train_mfu is omitted because TorchTitan does not emit it.
register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
register_ci_gate(metric_key="rollout/raw_reward")


def run_gate(record: str, suite: str) -> bool:
    if not suite:
        raise ValueError("TPU metric gate requires a non-empty suite name")
    store = build_store_from_env(backend=HWBackend.TPU)
    if store is None:
        return True
    try:
        registry = CIRegistry(
            backend=HWBackend.TPU,
            filename="tests/ci/tpu_gate.py",
            est_time=0,
            suite=suite,
        )
        provenance = gate_provenance_from_env()
        return run_gate_hook(
            registry.filename,
            record,
            store=store,
            registry=registry,
            executing_suite=registry.suite,
            write_baseline=provenance.event_name == "schedule" and provenance.ref == "refs/heads/main",
            provenance=provenance,
        )
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    sys.exit(0 if run_gate(sys.argv[1], sys.argv[2]) else 1)
