# NOTE: You MUST read tests/e2e/deploy/README.md as source-of-truth and documentations
from tests.ci.ci_register import register_cuda_ci
from tests.e2e.deploy.conftest_deploy.split.scenario_split_multi_policy import run_ci

register_cuda_ci(
    est_time=2400,
    suite="stage-c-8-gpu-h200-k8s",
    labels=["deploy", "multi-policy", "fully-async"],
    # Only the hopper Kubernetes stage has a cluster: a blackwell dispatch would run it on a Ray stage.
    hardware=["hopper"],
    nightly=True,
    num_gpus=4,
)

if __name__ == "__main__":
    run_ci()
