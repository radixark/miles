from tests.ci.ci_register import register_cuda_ci
from tests.e2e.short._backend_parity import run_ci

# The same body as test_backend_parity.py, on the Kubernetes stage; /rerun-test takes one stage per file.
register_cuda_ci(
    est_time=1200,
    suite="stage-c-8-gpu-h200-k8s",
    labels=["short", "model-scripts"],
    # Only the hopper Kubernetes stage has a cluster: a blackwell dispatch would run it on a Ray stage.
    hardware=["hopper"],
    num_gpus=8,
)

if __name__ == "__main__":
    # a colocated trainer on Kubernetes holds whole nodes (.claude/rules/cluster-backend-parity.md):
    # Qwen3-4B's tensor x context parallel 2 x 4 takes all eight cards, Qwen3-0.6B's one would not
    run_ci(num_gpus=8, model_name="Qwen3-4B")
