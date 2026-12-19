# doc-dev: docs/developer/ci/02-docker-build.md
# Build via docker/build.py (single source of truth for variant defaults,
# platforms, tags, and build-arg ordering); callers may append explicit
# build-arg overrides. See docs/developer/ci/02-docker-build.md. Examples:
#       python docker/build.py --variant cu13     --image-tag dev --push   # radixark/miles:dev      (amd64+arm64)
#       python docker/build.py --variant cu13-x86 --image-tag dev --push   # radixark/miles:dev (amd64)
#       python docker/build.py --variant cu13-aarch64 --image-tag dev --push   # radixark/miles:dev (arm64)
#
# A multi-arch build runs the recipe once per platform; it installs the wheels
# release for the current arch picked from TARGETARCH — WHEELS_TAG_X86 on amd64,
# WHEELS_TAG_ARM64 on arm64.

ARG SGLANG_IMAGE_TAG=v1.0.0
FROM lmsysorg/sglang:${SGLANG_IMAGE_TAG} AS sglang

# ======================================== Arguments =============================================

ARG SGLANG_BRANCH=sglang-miles
ARG SGLANG_COMMIT=""

ARG MEGATRON_REPO=radixark/Megatron-LM
ARG MEGATRON_BRANCH=miles-main
# Empty means the branch HEAD at build time; release builds set it to freeze one commit.
ARG MEGATRON_COMMIT=""
ARG TORCHTITAN_REPO=pytorch/torchtitan
ARG TORCHTITAN_COMMIT=45e33cd413b64cb37a7840cfd3c9765d3c639ae1

ARG WHEELS_REPO=radixark/miles-wheels
# Two complete wheels release tags (the wheels repo's own names). The build picks
# one by TARGETARCH and installs it verbatim — no on-the-fly tag assembly here.
ARG TARGETARCH
ARG WHEELS_TAG_X86=cu130-torch214-x86_64
ARG WHEELS_TAG_ARM64=cu130-torch214-aarch64

# ======================================== Setup =============================================

WORKDIR /root/

# ======================================== Apt dependencies =============================================

# ethtool for network diagnostics; wget for older Ray/KubeRay exec readiness probes
RUN apt update && apt install -y nvtop rsync dnsutils ethtool tmux wget

# nccl-tests for diagnostics
RUN git clone https://github.com/NVIDIA/nccl-tests.git /tmp/nccl-tests && \
    cd /tmp/nccl-tests && \
    git checkout ae98985f5599617be94042f4aa3637d10014ce89 && \
    make -j$(nproc) CUDA_HOME=/usr/local/cuda && \
    cp /tmp/nccl-tests/build/*_perf /usr/local/bin/ && \
    rm -rf /tmp/nccl-tests

# ====================================== Collect pre-built wheels ============================================
# Optional: drop pre-built wheels into <miles>/wheels/ to skip the release download below.
# `wheel[s]/` is a glob — silently no-ops when wheels/ is absent (CI's path).
COPY wheel[s]/ /tmp/wheels/

# github_token (docker/build.py's BUILD_GITHUB_TOKEN) authenticates the API lookup; builds without it go anonymous
RUN --mount=type=secret,id=github_token \
    case "${TARGETARCH}" in \
      amd64) WHEELS_TAG="${WHEELS_TAG_X86}" ;; \
      arm64) WHEELS_TAG="${WHEELS_TAG_ARM64}" ;; \
      *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac && \
    echo "Fetching wheels release ${WHEELS_TAG}" && \
    mkdir -p /tmp/wheels && \
    if [ -s /run/secrets/github_token ]; then set -- -H "Authorization: Bearer $(cat /run/secrets/github_token)"; \
    else set --; fi && \
    curl -fsSL "$@" "https://api.github.com/repos/${WHEELS_REPO}/releases/tags/${WHEELS_TAG}" \
    | python3 -c "import sys,json,subprocess,os; w='/tmp/wheels'; \
[subprocess.run(['curl','-fSL','-o',os.path.join(w,a['name']),a['browser_download_url']],check=True) \
 for a in json.load(sys.stdin).get('assets',[]) \
 if a['name'].endswith(('.whl', '.tar.gz')) and not os.path.exists(os.path.join(w,a['name']))]" && \
    ls -lh /tmp/wheels/

# ====================================== Python dependencies ============================================

# flash-attn
RUN pip install /tmp/wheels/flash_attn-*.whl

# flash-attn hopper (FA3): Hopper-only (sm_90a). Coexists with FA2.
# The wheel ships flash_attn_interface top-level (what transformer_engine imports)
# plus a flash_attn_3.flash_attn_interface re-export shim, so there is nothing to
# fetch separately. Do not overwrite the shim with a copy of the full module: it
# re-runs @torch.library.custom_op("flash_attn_3::...") and double-registers.
RUN pip install /tmp/wheels/flash_attn_3-*.whl

# FlashAttention-4 (flash_attn.cute), with its backward: the FSDP backend's --attn-implementation flash_attention_4,
# the Inkling attention ops and the Qwen3.5 vision tower on SM100 import it. The lmsysorg/sglang v0.5.23 base
# installed this version; v1.0.0 instead vendors its own fork inside SGLang, which has no backward. Its dependencies
# (nvidia-cutlass-dsl, quack-kernels, apache-tvm-ffi, torch-c-dlpack-ext) come with the base image.
RUN pip install --no-deps flash-attn-4==4.0.0b37

RUN pip install git+https://github.com/ISEEKYAN/mbridge.git@89eb10887887bc74853f89a4de258c0702932a1c --no-deps

# fla 0.5.2 computes BK = triton.next_power_of_2(K) inside a @triton.jit KDA kernel, which this triton
# rejects at the first GLM-5.3-Flash trainer forward. Fixed upstream by
# https://github.com/fla-org/flash-linear-attention/pull/1108; drop the patch once a release has it.
# fla 0.5.2 computes short-conv row offsets (row * D) in int32, which wraps once T * D >= 2**31: GLM-5.3-Flash KDA
# (D = 3 * 64 * 128 = 24576) reads and writes out of bounds from row 87382 on. Fixed upstream in
# flash-linear-attention 0.6.0; drop the patch with the bump.
COPY docker/patch/fla_kda_hoist_next_power_of_2.patch /tmp/fla_kda_hoist_next_power_of_2.patch
COPY docker/patch/fla_conv_int64_row_offsets.patch /tmp/fla_conv_int64_row_offsets.patch
RUN pip install flash-linear-attention==0.5.2 && \
    FLA_DIR=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("fla").submodule_search_locations[0])') && \
    patch --fuzz=0 -p1 -d "$FLA_DIR" < /tmp/fla_kda_hoist_next_power_of_2.patch && \
    patch --fuzz=0 -p1 -d "$FLA_DIR" < /tmp/fla_conv_int64_row_offsets.patch && \
    rm /tmp/fla_kda_hoist_next_power_of_2.patch /tmp/fla_conv_int64_row_offsets.patch
# required for DeepSeek V4
RUN pip install tilelang==0.1.14 apache-tvm-ffi==0.1.11
# TileLang fp16 256-bit store fix on Blackwell: https://github.com/tile-ai/tilelang/pull/3158. Drop with TileLang > 0.1.14.
COPY docker/patch/tilelang_pack_float16x4.patch /tmp/tilelang_pack_float16x4.patch
RUN TILELANG_DIR=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("tilelang").submodule_search_locations[0])') && \
    patch --fuzz=0 -p1 -d "$TILELANG_DIR" < /tmp/tilelang_pack_float16x4.patch && \
    rm /tmp/tilelang_pack_float16x4.patch
# TileKernels target-import fix: https://github.com/deepseek-ai/TileKernels/pull/25.
COPY docker/patch/tile_kernels_target.patch /tmp/tile_kernels_target.patch
RUN pip install --no-deps tile_kernels==1.0.0 && \
    TILE_KERNELS_DIR=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("tile_kernels").submodule_search_locations[0])') && \
    patch --fuzz=0 -p1 -d "$TILE_KERNELS_DIR" < /tmp/tile_kernels_target.patch && \
    rm /tmp/tile_kernels_target.patch
# FlashQLA backend for Qwen GDN linear-attention layers (requires SM90+, CUDA 12.8+, PyTorch 2.8+; built on tilelang above)
# Its dependency pins would downgrade TileLang and TVM-FFI; use the versions above.
RUN pip install -v --no-deps --no-build-isolation "git+https://github.com/QwenLM/FlashQLA.git@7c7dfe16416ad21b1d03258189fc8d3b8460ae06"
# DeepSelect: the top-k the DeepSeek-V4.1 indexer selects with. It ships sm100a/sm103a only, and
# the V4.1 plugin falls back to torch.topk on anything older. Its setup.py probes for a GPU with
# lspci, which a build host does not have, hence pciutils and the explicit target. Its setup.py
# also stamps the wall clock into the version, so metadata and wheel builds that straddle a
# second boundary disagree and pip rejects the wheel; pin the stamp for a deterministic version.
# Retry the two network reads once without repeating the build or changing either revision.
RUN retry_once() { "$@" || { sleep 10 && "$@"; }; } && \
    apt-get update && apt-get install -y --no-install-recommends pciutils && rm -rf /var/lib/apt/lists/* && \
    git init -q /tmp/DeepSelect && cd /tmp/DeepSelect && \
    git remote add origin https://github.com/deepseek-ai/DeepSelect.git && \
    retry_once git fetch --depth 1 origin 0f03b68748b304863fdf0181a11458d04ae533a9 && \
    git checkout -q 0f03b68748b304863fdf0181a11458d04ae533a9 && \
    retry_once git submodule update --init --depth 1 csrc/3rdparty/cutlass && \
    sed -i 's/^datetime_rev = .*/datetime_rev = "0"/' setup.py && \
    DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA MAX_JOBS=${MAX_JOBS:-32} pip install --no-build-isolation . && \
    rm -rf /tmp/DeepSelect
# Prefer the prebuilt wheel; fall back to a source build while the current
# arch's wheels release doesn't carry it yet (QEMU-emulated arm64 source
# builds are the expensive path this avoids).
RUN if ls /tmp/wheels/fast_hadamard_transform-*.whl 2>/dev/null | grep -q .; then \
      pip install /tmp/wheels/fast_hadamard_transform-*.whl; \
    else \
      pip install "git+https://github.com/Dao-AILab/fast-hadamard-transform.git@e7706faf8d1c3b9f241e36860640ad1dac644ede" --no-build-isolation; \
    fi

# required by Megatron's cuDNN DSA backend (--dsv4-impl megatron).
# cudnn-frontend >= 1.28 ships the compact indexer forward + Top-K wrapper
# (cudnn.DSA.indexer_forward_top_k_wrapper with `deterministic`) that upstream
# Megatron #5992 requires on SM100; 1.26.0 has no compact wrapper and fails
# TransformerConfig validation once that change is in miles-main. A floor, not a
# pin: the base image may already ship a newer one.
RUN pip install --no-deps "nvidia-cudnn-frontend>=1.28"

# Two FlashMLA builds, both packaged as `flash_mla`. SGLang pins sgl-flash-mla for decode
# APIs the nv_dev build lacks; Megatron's CSA forward and miles' DSA kernel need nv_dev
# (`indexer_topk`, SM90 and 576-dim sparse prefill). sglang-miles imports `sgl_flash_mla`
# first, so move the base image's package there and install nv_dev as `flash_mla`.
RUN FLASH_MLA_DIR=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("flash_mla").submodule_search_locations[0])') && \
    SGL_FLASH_MLA_DIR="$(dirname "$FLASH_MLA_DIR")/sgl_flash_mla" && \
    mv "$FLASH_MLA_DIR" "$SGL_FLASH_MLA_DIR" && \
    rm -rf "$SGL_FLASH_MLA_DIR/__pycache__" && \
    sed -i 's/\bfrom flash_mla\b/from sgl_flash_mla/' "$SGL_FLASH_MLA_DIR"/*.py && \
    if grep -nE '^\s*(from|import) flash_mla\b' "$SGL_FLASH_MLA_DIR"/*.py; then \
      echo "sgl_flash_mla still imports flash_mla; extend the rename above" >&2; exit 1; \
    fi && \
    pip install /tmp/wheels/flash_mla-*.whl

# Mamba kernels for nemotron_h hybrid (mamba+attention) models.
RUN if ls /tmp/wheels/causal_conv1d-*.whl 2>/dev/null | grep -q . && \
       ls /tmp/wheels/mamba_ssm-*.whl 2>/dev/null | grep -q .; then \
      pip install /tmp/wheels/causal_conv1d-*.whl /tmp/wheels/mamba_ssm-*.whl; \
    else \
      pip install causal-conv1d==1.6.1 mamba-ssm==2.3.1 --no-build-isolation; \
    fi

# transformer_engine: the +miles triplet built from radixark/TransformerEngine
# miles-main, NVIDIA's release commit plus the fixes Miles carries
# (.github/workflows/build-wheels.yml).
# --no-deps pins the three TE dists to exactly the wheels above, so pip cannot
# pull a conflicting core dist. That also drops transformer_engine_torch's own
# runtime deps, which still have to be installed: transformer_engine.pytorch
# imports onnxscript unconditionally (module/_common -> export -> onnx_extensions).
RUN --mount=type=bind,source=docker/verify_transformer_engine.py,target=/tmp/verify_transformer_engine.py \
    set -- \
      /tmp/wheels/transformer_engine-2.17.0+miles-py3-none-any.whl \
      /tmp/wheels/transformer_engine_cu13-2.17.0+miles-py3-none-manylinux_2_28_*.whl \
      /tmp/wheels/transformer_engine_torch-2.17.0+miles-cp312-cp312-linux_*.whl; \
    if [ "$#" -ne 3 ] || [ ! -f "$1" ] || [ ! -f "$2" ] || [ ! -f "$3" ]; then \
      echo "expected exactly one TransformerEngine 2.17.0+miles wheel for each component (transformer_engine_cu13)" >&2; exit 1; \
    fi && \
    pip uninstall -y transformer-engine transformer-engine-cu13 transformer-engine-torch && \
    pip install --force-reinstall --no-deps "$@" && \
    pip install einops onnx onnxscript pydantic nvdlfw-inspect && \
    python3 /tmp/verify_transformer_engine.py "transformer_engine_cu13"

# apex
RUN pip install /tmp/wheels/apex-*.whl

RUN git clone https://github.com/${MEGATRON_REPO}.git --recursive -b ${MEGATRON_BRANCH} Megatron-LM && \
    cd Megatron-LM && \
    if [ -n "${MEGATRON_COMMIT}" ]; then git checkout -f ${MEGATRON_COMMIT} && git submodule update --init --recursive; fi && \
    pip install -e .

# Muon optimizer support: megatron/core/optimizer/muon.py requires this for Newton-Schulz
# orthogonalization; not on PyPI (only a dependency-confusion stub), so install from the
# git source Megatron-LM itself pins in pyproject.toml.
RUN pip install "git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.3.0"

# torch_memory_saver's source build needs TMS_CUDA_MAJOR; take it from torch.
RUN TMS_CUDA_MAJOR=$(python3 -c "import torch; print(torch.version.cuda.split('.')[0])") \
    pip install git+https://github.com/fzyzcjy/torch_memory_saver.git@118b09b3bc7b0cf386745db1eac2601d4aa7e681 --no-cache-dir --force-reinstall
RUN pip install "nvidia-modelopt[torch]>=0.37.0" --no-build-isolation
RUN pip install git+https://github.com/radixark/Megatron-Bridge.git@a0c6d6e09b0bd4d208c2d936608319d5ab456d87 --no-deps --no-build-isolation
RUN pip install megatron-energon --no-deps
RUN --mount=type=bind,source=docker/install-msc.sh,target=/tmp/install-msc.sh \
    bash /tmp/install-msc.sh

# torchtitan backend: pinned to the v0.4.0 release commit because torchtitan tracks
# torch nightly and its model/adapter layouts move; --no-deps keeps its torch and
# datasets pins from touching the versions sglang links against. Its own python
# deps are pinned explicitly to the versions its requirements.txt names.
RUN git clone https://github.com/${TORCHTITAN_REPO}.git torchtitan && \
    cd torchtitan && git checkout -f ${TORCHTITAN_COMMIT} && \
    pip install --no-deps -e .
RUN pip install "spmd_types==0.3.1" "torch_remat==0.2.2" "torch_checkpointing==0.1.1" "grain==0.2.18" && \
    pip install --no-deps "attn-gym==0.0.17"

COPY requirements.txt /tmp/requirements.txt
RUN rm -rf /usr/lib/python3/dist-packages/jwt /usr/lib/python3/dist-packages/PyJWT* && pip install -r /tmp/requirements.txt
RUN --mount=type=bind,source=docker/install_checkpoint_upload.py,target=/tmp/install_checkpoint_upload.py \
    --mount=type=bind,source=setup.py,target=/tmp/setup.py \
    python3 /tmp/install_checkpoint_upload.py /tmp/setup.py

# CUDA 13 nvCOMP C library required by packages/miles-gpu-delta (installed here so PR images carry it before merge).
RUN pip install --no-deps "nvidia-libnvcomp-cu13==6.0.0.12"

# The apt copy shadows the pip one in ldconfig and the loader interleaves the two,
# so transformer_engine gets a mixed set of libcudnn sub-libraries. The packages are
# held, hence --allow-change-held-packages.
RUN apt-get remove -y --purge --allow-change-held-packages \
    libcudnn9-cuda-13 libcudnn9-dev-cuda-13 libcudnn9-headers-cuda-13 \
  && rm -rf /var/lib/apt/lists/*


RUN rm -rf /root/.cache/pip /root/flash-attention

# ====================================== Install sglang-miles ============================================

# Install sglang from sglang-miles branch
# The base image ships the Rust extension modules prebuilt (SGLANG_RUST_BUILD_MODE=never);
# re-installing must not rebuild them, which needs the torch link path only the upstream
# build stage has.
# radix_transfer_plugins, the output store package SGLang imports, sits beside python/ in the
# same checkout; editable installs keep both at that checkout's commit. The build host has no
# libcuda.so.1, which mooncake.store loads, so the check imports all of it but the Mooncake backend.
RUN cd /sgl-workspace/sglang && \
    git fetch origin ${SGLANG_BRANCH} && \
    if [ -n "${SGLANG_COMMIT}" ]; then \
      git checkout -f ${SGLANG_COMMIT}; \
    else \
      git checkout -f FETCH_HEAD; \
    fi && \
    SGLANG_BUILD_RUST_EXTS=none pip install -e "python[all]" --no-deps && \
    pip install -e radix_transfer_plugins --no-deps && \
    python3 -c "import radix_transfer_plugins.stashes.token_output"

COPY docker/install-kube-tools.sh /tmp/install-kube-tools.sh
RUN bash /tmp/install-kube-tools.sh "${TARGETARCH}" && rm -f /tmp/install-kube-tools.sh

# ====================================== Install main package ============================================

ARG MILES_COMMIT=main
# the dashboard and gpu-delta plugins are installed only when MILES_COMMIT already has them
RUN git clone https://github.com/radixark/miles.git /root/miles && \
    cd /root/miles && \
    git checkout ${MILES_COMMIT} && \
    pip install -e . --no-deps && \
    if [ -d packages/miles-dashboard ]; then pip install -e packages/miles-dashboard --no-deps; fi && \
    if [ -d packages/miles-gpu-delta ]; then pip install -e packages/miles-gpu-delta --no-deps; fi

# int4 fake-quant extension (source: miles/kernels/quant/int4_fake)
RUN pip install /tmp/wheels/fake_int4_quant_cuda-*.whl

# ====================================== Install sgl-model-gateway ============================================
#   SGL_ROUTER_USE_WHEELS=0:
#     Build from source  https://github.com/radixark/sgl-router-for-miles
#   SGL_ROUTER_USE_WHEELS=1 (default):
#     Install the pre-built sgl-model-gateway wheel

ARG SGL_ROUTER_USE_WHEELS=1
ARG SGL_ROUTER_REPO=https://github.com/radixark/sgl-router-for-miles.git
ARG SGL_ROUTER_BRANCH=main

RUN --mount=type=cache,target=/root/.cache/pip \
    set -eux; \
    if [ "${SGL_ROUTER_USE_WHEELS}" = "1" ]; then \
      pip install --force-reinstall --no-deps /tmp/wheels/sglang_router-*.whl && \
      tar xzf /tmp/wheels/sgl-model-gateway-linux-*.tar.gz -C /usr/local/bin/ && \
      chmod +x /usr/local/bin/sgl-model-gateway; \
    elif [ "${SGL_ROUTER_USE_WHEELS}" = "0" ]; then \
      git clone --branch "${SGL_ROUTER_BRANCH}" --depth 1 "${SGL_ROUTER_REPO}" /build/sgl-model-gateway && \
      curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs | sh -s -- -y && \
      export PATH="/root/.cargo/bin:${PATH}" && \
      python3 -m pip install maturin && \
      cd /build/sgl-model-gateway/bindings/python && \
      ulimit -n 65536 && \
      maturin build --release --features vendored-openssl --out /build/gateway_wheels && \
      cd /build/sgl-model-gateway && \
      cargo build --release --bin sgl-model-gateway --features vendored-openssl && \
      cp target/release/sgl-model-gateway /usr/local/bin/sgl-model-gateway && \
      chmod +x /usr/local/bin/sgl-model-gateway && \
      pip install --force-reinstall --no-deps /build/gateway_wheels/sglang_router-*.whl && \
      rm -rf /root/.cargo /root/.rustup /build/sgl-model-gateway /build/gateway_wheels; \
    fi

# ==================== Patch what image scanners flag ====================
# Third-party image reviews (Trivy, JFrog Xray) block HIGH/CRITICAL findings. This step fixes the
# ones it can without moving a pinned dependency; findings in SGLang's pins or Ray's vendored files
# are left to those projects.
#   - linux-libc-dev, apt: the base image predates Ubuntu's security updates for them.
#   - /root/.cargo/registry and /root/.cargo/git: crate sources cached by the base image's Rust
#     builds. Nothing in the image reads them, and their Cargo.lock files pin the flagged crates.
#   - nltk, oauthlib: unpinned transitive dependencies of the SGLang base.
RUN apt-get update && \
    apt-get install -y --only-upgrade linux-libc-dev apt libapt-pkg6.0t64 && \
    rm -rf /var/lib/apt/lists/* /root/.cargo/registry /root/.cargo/git && \
    pip install --no-cache-dir "nltk>=3.10.4" "oauthlib>=4.0.1"

# ==================== Reconcile apache-tvm-ffi with sglang's pin ====================
# sglang v0.5.16 bumped nvidia-cutlass-dsl 4.5.2 -> 4.6.0 while leaving its
# apache-tvm-ffi pin at 0.1.11. cutlass-dsl 4.6.0's tvm_ffi provider calls
#   tvm_ffi.utils.kwargs_wrapper.make_kwargs_wrapper(..., map_dataclass_to_tuple=...)
# and that parameter only exists in apache-tvm-ffi >= 0.1.10. An earlier install in
# this file drags in an older apache-tvm-ffi, so flashinfer's CuTe rmsnorm path dies
# during CUDA-graph capture with
#   TypeError: make_kwargs_wrapper() got an unexpected keyword argument 'map_dataclass_to_tuple'
# Restore sglang's own pin after every other install, and fail the build loudly if it
# does not take effect rather than shipping an image that only breaks under CI.
RUN pip install --force-reinstall --no-deps "apache-tvm-ffi==0.1.11" && \
    python3 -c "import inspect; from tvm_ffi.utils import kwargs_wrapper as k; \
p = inspect.signature(k.make_kwargs_wrapper).parameters; \
assert 'map_dataclass_to_tuple' in p, \
  'apache-tvm-ffi resolves to a build too old for nvidia-cutlass-dsl 4.6.0: %s' % list(p)"

RUN rm -rf /tmp/wheels

# ==================== Image smoke check ====================
# The image must import its OpenTelemetry SDK as built: the dev images of 2026-12-04/05 shipped
# opentelemetry-api 1.46 with sdk 1.45, which fails Ray's dashboard and with it `ray start`, and nothing caught it.
RUN python3 -c "import opentelemetry.sdk.metrics, opentelemetry.sdk.trace, \
    miles.utils.checkpoint_service.upload.s3_store, miles.utils.checkpoint_service.upload.gcs_store"

# The cu130 sglang base ships its baked Rust toolchain outside the default PATH.
ENV PATH="/root/.cargo/bin:${PATH}"
