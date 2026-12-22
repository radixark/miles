"""Compare pruned TPU metrics on the Actions runner, where the database credential lives."""

import sys

from tests.ci.ci_register import CIRegistry, HWBackend
from tests.ci.ci_utils import build_store_from_env, gate_provenance_from_env, run_gate_hook
from tests.ci.metric_history import register_ci_gate

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")


def run_gate(record: str, model: str) -> bool:
    if not model:
        raise ValueError("A pruned TPU gate needs a model name")
    store = build_store_from_env(backend=HWBackend.TPU)
    if store is None:
        return True
    # The workflow schedules one model per job. PRs share the first two step coordinates with nightly.
    registry = CIRegistry(
        backend=HWBackend.TPU, filename="tests/ci/tpu_gate.py", est_time=0, suite=f"tpu-v7x-pruned-{model}"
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


if __name__ == "__main__":
    sys.exit(0 if run_gate(sys.argv[1], sys.argv[2]) else 1)
