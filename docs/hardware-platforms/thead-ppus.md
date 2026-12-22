---
title: T-Head PPUs
description: Run Miles on T-Head Zhenwu M890P PPUs with Megatron-LM for training and SGLang for rollouts on a single host.
---
Miles runs on T-Head Zhenwu M890P PPUs through the SAIL SDK. Megatron-LM trains the model
and SGLang serves rollouts. SAIL exposes PPUs through PyTorch’s `cuda` interface, so leave
`MILES_ACCELERATOR` unset.

## Layout

For Qwen2.5-0.5B, the trainer and rollout engine take turns on the same two PPUs.
Qwen3.5-35B-A3B uses eight PPUs on one host. The trainer runs on four and broadcasts
updated weights to an SGLang engine running asynchronously on the other four.

## Image

[`docker/Dockerfile.ppu`](https://github.com/radixark/miles/blob/main/docker/Dockerfile.ppu)
packages the trainer and engine together using a public third-party PyTorch base image
from `pkg.flytiger-eco.com`. Build it from the Miles repository root on an x86-64 Linux
host with Docker Buildx and Python’s `typer` package.

```bash
python3 docker/build.py --variant ppu --image-tag dev --output type=docker  # radixark/miles:dev-ppu
```

On the host, check your device IDs with `ppu-smi` and set `PPUS` in Bash to match your allocation.

```bash
PPUS=0,1  # Qwen2.5. For Qwen3.5, use 0,1,2,3,4,5,6,7
IFS=, read -ra ids <<< "$PPUS"
devices=(--device /dev/alixpu --device /dev/alixpu_ctl --device /dev/alixpu_sep)
for id in "${ids[@]}"; do
  devices+=(--device "/dev/alixpu_ppu$id")
done

docker run --rm -it --init --pull=never "${devices[@]}" \
  --shm-size=128g --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
  -e CUDA_VISIBLE_DEVICES="$PPUS" -e MILES_SCRIPT_GRACEFUL_RAY_STOP=1 \
  -e TORCHINDUCTOR_COMPILE_THREADS=1 \
  -v miles-ppu-models:/root/models -v miles-ppu-data:/root/datasets \
  radixark/miles:dev-ppu /bin/bash
```

## Launch training

Inside the container, check the device count and run the matching recipe. Each script
downloads the model and datasets from Hugging Face and starts the trainer and engine.

```bash
cd /root/miles
export PYTHONPATH="/root/miles:/root/Megatron-LM:${PYTHONPATH:-}"
python3 -c 'import torch; print(torch.cuda.device_count())'  # expect 2 or 8
```

Run GRPO on GSM8K with Qwen2.5-0.5B-Instruct on two PPUs.

```bash
python3 tests/e2e/short/test_qwen2.5_0.5B_gsm8k_short.py
```

For Qwen3.5-35B-A3B on eight PPUs, the script also converts the checkpoint to Megatron
format and enables [Rollout Routing Replay (R3)](https://github.com/radixark/miles/blob/main/docs/advanced/miles-router.md). The trainer
reuses the expert assignments that SGLang recorded during rollout.

```bash
python3 tests/e2e/megatron/test_qwen3_5_35B_A3B/test_nospec_r3_bf16_sgl_dpattn1x4_meg_tp1cp1_fullyasync.py
```

## Next steps

- [Training Backend](https://github.com/radixark/miles/blob/main/docs/user-guide/training-backend.md) — Megatron parallelism, offload, and checkpoints.
- [Docker build](https://github.com/radixark/miles/blob/main/docs/developer/ci/02-docker-build.md) — image variants, tags, and build arguments.
