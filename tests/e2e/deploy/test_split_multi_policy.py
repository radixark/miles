# NOTE: You MUST read tests/e2e/deploy/README.md as source-of-truth and documentations
from tests.ci.ci_register import register_cuda_ci
from tests.e2e.deploy.conftest_deploy.split.scenario_split_multi_policy import run_ci

register_cuda_ci(
    est_time=600,
    suite="stage-c-8-gpu-h200",
    labels=["deploy", "multi-policy", "fully-async"],
    hardware=["hopper"],
    num_gpus=4,
    # Kubernetes only: it installs one miles-run release per deployed component.
    cluster_backends=["kubernetes"],
)

if __name__ == "__main__":
    run_ci()
