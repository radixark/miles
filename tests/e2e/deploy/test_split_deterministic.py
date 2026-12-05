# NOTE: You MUST read tests/e2e/deploy/README.md as source-of-truth and documentations
from tests.ci.ci_register import register_cuda_ci
from tests.e2e.deploy.conftest_deploy.split.scenario_split_deterministic import run_ci

register_cuda_ci(
    est_time=1000,
    suite="stage-c-8-gpu-h200-k8s",
    labels=["deploy"],
    # Only the hopper Kubernetes stage has a cluster: a blackwell dispatch would run it on a Ray stage.
    hardware=["hopper"],
    num_gpus=8,
)

if __name__ == "__main__":
    run_ci()
