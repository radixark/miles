---
paths:
  - "miles/backends/training_utils/weight_update/**"
  - "miles/backends/torchtitan_utils/**"
  - "miles/platforms/tpu*.py"
  - "miles/ray/**"
  - "miles/utils/args/**"
  - "miles/utils/arguments.py"
  - "scripts/tpu/**"
  - "docker/Dockerfile.tpu"
---

# TPU Weight-Sync Ownership

`radixark/miles` owns the generic, hardware-agnostic weight-update lifecycle and custom protocol seams (`--update-weight-transfer-mode custom --custom-weight-transfer-protocol-path ...`). `radixark/tpu-weight-sync` owns all TPU weight-transfer protocols, wire formats, transport-specific CLI flags and validation, and Miles/SGLang TPU adapters.

## What goes in `radixark/tpu-weight-sync`

- **Transport implementations and wire codecs**: `tpu_weight_sync.delta.*`, `tpu_weight_sync.ici.*`, Raiden `tpu-sync`, placement/manifest tracking, checksum/compression codecs, H2D staging, and shared-slice rendezvous logic.
- **Miles protocol adapters**: `tpu_weight_sync.integrations.miles.{ici,raiden,delta}` (`UpdateWeightIci`, `UpdateWeightTpuSync`, `UpdateWeightTpuDelta`), their `add_arguments` / `validate_args` hooks, and TPU-transport-specific CLI flags (such as `--tpu-sync-*`).
- **SGLang TPU plugin code**: `tpu_weight_sync.integrations.sglang.*` registered via the `sglang_tpu.weight_update_handlers`, `sglang_tpu.weight_update_receivers`, and `sglang_tpu.shared_slice_bootstrap` entry points.
- **Transport verification and tuning**: TPU transport unit tests, benchmarks, and transport-specific workarounds.

## What stays in `radixark/miles`

- **Generic protocol interface and registry**: `miles/backends/training_utils/weight_update/{protocol.py,protocol_registry.py,session.py,updater.py}` — `WeightTransferProtocol`, `--update-weight-transfer-mode custom`, `--custom-weight-transfer-protocol-path`, and transport-agnostic lifecycle hooks (`add_arguments`, `validate_args`, `prepare_attempt`, `make_receipt`, `record_candidate_receipt`, `supports_background_sync`, `supports_pd`, `supports_partial_target`, `has_pending_sync`, `wait_pending_sync`).
- **Orchestration and safety contracts**: `train.py`, `train_async.py`, and `miles/ray/{placement_group.py,train/group.py,train_actor.py,rollout/inference_controller.py}` — `PendingWeightUpdate` settle/abort, pause/flush/resume framing, published protocol receipt propagation, FT cell invalidation, and `verify_engine_version`.
- **Generic model/HF weight iteration**: `miles/backends/torchtitan_utils/hf_weight_iterator.py` and `miles/backends/training_utils/weight_update/hf_weight_iterator/`.
- **Generic platform capabilities**: `miles/platforms/tpu.py` — `Platform` hooks only, with no protocol implementations or shared-slice rendezvous logic.
- **Launchers, CI, and image pins**: `scripts/tpu/*.py`, `.github/tpu-ci/`, `.github/workflows/pr-test-tpu.yml`, and `docker/Dockerfile.tpu` — selecting the protocol class path and pinning `TPU_WEIGHT_SYNC_COMMIT`.

## Hard invariants

- Do not import `tpu_weight_sync` inside `miles/` runtime code.
- Do not define `--tpu-sync-*` or other TPU-transport-specific flags in `miles/utils/args/`.
- Do not branch on TPU protocol names inside `miles/`.

## Change workflow

- Land TPU transport changes in `radixark/tpu-weight-sync` first, then bump `TPU_WEIGHT_SYNC_COMMIT` in `docker/Dockerfile.tpu`.
- If `tpu-weight-sync` needs a new framework capability, add a generic, hardware-agnostic seam on `WeightTransferProtocol` or the orchestrator in `miles` first, then implement the TPU side in `radixark/tpu-weight-sync`.
