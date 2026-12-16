from tests.ci.ci_register import register_cuda_ci
from tests.e2e.short._backend_parity import run_ci

# The same body as test_backend_parity_k8s.py, on a Ray stage; /rerun-test takes one stage per file.
register_cuda_ci(
    est_time=400,
    suite="stage-c-2-gpu-h200",
    labels=["short", "model-scripts"],
    hardware=["hopper"],
    num_gpus=2,
)

if __name__ == "__main__":
    run_ci(num_gpus=2, model_name="Qwen3-0.6B")
