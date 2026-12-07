from tests.ci.ci_register import register_cuda_ci
from tests.e2e.short._backend_parity import run_ci

# The same body as test_backend_parity.py, on the Kubernetes stage; /rerun-test takes one stage per file.
register_cuda_ci(
    est_time=1200,
    suite="stage-c-8-gpu-h200-k8s",
    labels=["short", "model-scripts"],
    # Only the hopper Kubernetes stage has a cluster: a blackwell dispatch would run it on a Ray stage.
    hardware=["hopper"],
    # a colocated run on Kubernetes takes whole nodes; see .claude/rules/cluster-backend-parity.md
    num_gpus=8,
)

if __name__ == "__main__":
    run_ci(num_gpus=8)
