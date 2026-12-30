---
title: Google TPUs
description: Run Miles on Google Cloud TPU v7x through torch_tpu, with the torchtitan trainer and sglang-torchtpu sharing one host.
---
Miles runs on Google Cloud TPU v7x through [torch_tpu](https://github.com/google-pytorch/torch_tpu).
The torchtitan backend trains and [sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu)
serves rollouts as an external engine. Megatron-LM is not supported on TPU.

## Layout

One v7x 2x2x1 host has 4 chips with 2 TensorCores each, so 8 devices. The trainer runs as 4 ranks
on devices 0-3 and the engine serves on devices 4-7. Both jobs share the host's slice, so weights
move from trainer to engine over ICI (`--update-weight-transfer-mode custom --custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.ici.UpdateWeightIci`) without touching disk.
Several engines may share the slice: they take the slice ranks after the trainer's, in order, and
need not match the trainer's size. For a MoE model, engine EP rank j of every k-device engine loads
the experts that trainer rank i (j = i % k) sends, so `--sglang-ep-size` equals the engine's devices and
k must divide the trainer's expert shard group: all trainer ranks, or under HSDP
(`--dp-replicate-size n`) one replica's dp_shard ranks. When an engine is the whole group, each rank
sends its own experts. When the group is m engines wide (a trainer that needs more FSDP shards than
its engines have devices), each rank first gathers its EP rank's experts from the m shards that hold
them, with one all-to-all per expert tensor. This applies to grouped-expert models such as Qwen3.5-MoE
only, needs the expert count divisible by the group, and does not work with PP; the protocol refuses
the other cases at startup. The trainer's `--expert-model-parallel-size` is 1 or one replica's ranks.

## Several hosts

A slice that spans hosts holds the trainer's ranks on its first hosts and the engines on the rest, 8 devices
per host (`TORCH_TPU_DEVICES_PER_HOST`) in `TORCH_TPU_SLICEBUILDER_ADDRESSES` order. The trainer's ranks must
follow that host order, which is not the nodes' IP order Ray would give them: export
`MILES_RAY_NODE_RANK=<this host's position in the slice>` on every Ray node before `ray start`, and Miles
orders the trainer's placement-group bundles by it. Set it on every node or on none, as one integer per node;
Miles refuses a mix, a duplicate, or a non-integer. A rank that still lands on the wrong host (checked against
`MILES_RAY_NODE_RANK`) or the wrong device fails at the slice join with a message instead of hanging in the slice
builder; without `MILES_RAY_NODE_RANK` only the device can be checked.

## Image

The engine and the trainer share one Python environment, built by `docker/Dockerfile.tpu` on
sglang-torchtpu's release image. CI rebuilds it next to the CUDA image and publishes it as
`radixark/miles:dev-tpu` (and `latest-tpu`). To build it yourself:

```bash
python docker/build.py --variant tpu --image-tag dev    # radixark/miles:dev-tpu
```

To set the environment up by hand instead, see
[`scripts/tpu/README.md`](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md#environment).

## Launch training

The TPU launchers live under `scripts/tpu/`, one per model family: Qwen3-4B, Qwen3-30B-A3B, a 4-layer
GLM-4.7-Flash, and `run_qwen3_5_torchtitan.py` for Qwen3.5 / Qwen3.6 / Qwen3.8, which picks its row with
`--model-name` (`Qwen3.5-2B`, `Qwen3.5-4B`, `Qwen3.5-27B`, `Qwen3.6-35B-A3B` or `Qwen3.8-27B`). Each launcher has a `prepare`, a `sglang` and a `train` command. `prepare` fetches the model and
datasets. Start the engine in its own shell, then start training a minute or two later without waiting for the
engine's `/health`: the engine compiles only after the trainer has joined the slice.

```bash
python3 scripts/tpu/run_qwen3_4b_torchtitan.py prepare
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang               # devices 4-7
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe full  # devices 0-3
```

Pass `--rollout-fp8` to both `sglang` and `train` to serve rollouts in channelwise W8A8 FP8 from the same BF16
checkpoint, and add `--train-fp8` (`--titan-fp8-recipe rowwise_with_gw_hp` or `rowwise`) to run matching rowwise W8A8
FP8 GEMMs in the TorchTitan trainer; see [Low Precision RL](/advanced/low-precision#6-channelwise-w8a8-fp8-on-tpu-v7x).

The larger models train with the AdamW state on the host (`--optimizer-cpu-offload`). The Qwen3-30B-A3B launcher and
the Qwen3.8-27B row also pass `--titan-params-on-device`, which keeps the fp32 weights and gradients in HBM: once per
step the gradients go to the host for the AdamW update and the updated weights come back, instead of every layer's
weights and gradients crossing on every microbatch. That cuts the training phase by about half on Qwen3-30B-A3B and
40% on Qwen3.8-27B. The flag is not supported with a KL reference model; see
[Training Backend](/user-guide/training-backend) for the HBM it needs.

The first step of a cold run compiles the trainer's programs, and sglang has to be restarted with
every training run. The
[README](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md) covers both, along with
the recipes, the compile cache, and per-model trainer settings.

## Next steps

- [`scripts/tpu/README.md`](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md) — the full recipe and operating notes.
- [Docker build](/developer/ci/02-docker-build) — the TPU Dockerfile, variants, and tags.
