# NOTE: You MUST read tests/e2e/deploy/README.md as source-of-truth and documentations
from tests.ci.ci_register import register_cuda_ci
from tests.e2e.deploy.conftest_deploy.hot_restart.scenario_hot_restart_deterministic import NO_CHECKPOINT, run_ci

register_cuda_ci(
    est_time=1300,
    suite="stage-c-8-gpu-h200",
    labels=["deploy"],
    hardware=["hopper"],
    # Nightly: together they add 45 minutes to the regular Kubernetes shard, which one runner runs serially.
    cadence="nightly",
    num_gpus=8,
    # Kubernetes only: hot restart exists only on the Kubernetes backend.
    cluster_backends=["kubernetes"],
)

if __name__ == "__main__":
    run_ci(NO_CHECKPOINT)
