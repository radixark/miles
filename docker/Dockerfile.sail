# doc-dev: docs/developer/ci/02-docker-build.md
# Miles-for-SAIL image (build context: repository root). Build via
# docker/build.py:
#       python docker/build.py --variant sail --image-tag dev --push   # radixark/miles:dev-sail (amd64)
#
# Built on the upstream sglang-miles checkout with SAIL patches for dual GEMM
# and activation math, on the SAIL base image and its matching platform packages.

ARG SAIL_BASE_IMAGE=pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.1-2.13.0-ubuntu24.04-cuda13.0-py312-20261103
FROM ${SAIL_BASE_IMAGE}

# ======================================== Arguments =============================================

# Source selection mirrors the upstream main Dockerfile: empty commit args track
# the branch HEAD at build time; release builds pass --build-arg to freeze one
# commit (the M890-verified SGLANG_COMMIT / MEGATRON_COMMIT).
ARG SGLANG_REPO=sgl-project/sglang
ARG SGLANG_BRANCH=sglang-miles
ARG SGLANG_COMMIT=""
ARG MEGATRON_REPO=radixark/Megatron-LM
ARG MEGATRON_BRANCH=miles-main
ARG MEGATRON_COMMIT=""
ARG TORCHTITAN_REPO=pytorch/torchtitan
ARG TORCHTITAN_COMMIT=45e33cd413b64cb37a7840cfd3c9765d3c639ae1
ARG SAIL_PIP_INDEX=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple
# Match the miles-ext-kernels submodule pinned by the Miles release lock.
ARG MILES_EXT_KERNELS_COMMIT=34da9a8da93b5fe9c7b67d25582bbaf6ddb3653a
ARG TARGETARCH

# ======================================== Setup =============================================

WORKDIR /root/

ENV GIT_HTTP_LOW_SPEED_LIMIT=1024 GIT_HTTP_LOW_SPEED_TIME=60
RUN git config --global http.version HTTP/1.1
COPY docker/sail_patch/sglang_*.patch /tmp/sglang-patches/

# ======================================== Apt dependencies =============================================

# megatron model_scripts prepare_cmd shells out to rsync even for same-path
# no-op syncs; the base image does not ship it.
RUN apt-get update && apt-get install -y --no-install-recommends rsync && \
    rm -rf /var/lib/apt/lists/*

# ====================================== Install sglang-miles and Megatron-LM ============================

# Same source as upstream main: sgl-project/sglang sglang-miles.
# radix_transfer_plugins ships with it. This commit already carries the initial
# in-tree SAIL platform (upstream PR #43826: platforms/sail.py, is_sail,
# sailify). Pins before SGLang #48942 lack the shared activation header.
# Skip the backport if both changes from SGLang #47588 are already present.
RUN set -eu; \
    git init /sgl-workspace/sglang; \
    cd /sgl-workspace/sglang; \
    git remote add origin "https://github.com/${SGLANG_REPO}.git"; \
    git fetch --depth 1 origin "${SGLANG_BRANCH}"; \
    git checkout --detach FETCH_HEAD; \
    if [ -n "${SGLANG_COMMIT}" ]; then \
      git fetch --depth 1 origin "${SGLANG_COMMIT}"; \
      git checkout --detach "${SGLANG_COMMIT}"; \
      test "$(git rev-parse HEAD)" = "${SGLANG_COMMIT}"; \
    fi; \
    git apply --check /tmp/sglang-patches/sglang_dual_gemm_sail_guard.patch; \
    git apply /tmp/sglang-patches/sglang_dual_gemm_sail_guard.patch; \
    if [ -f python/sglang/kernels/jit/include/sgl_kernel/activation.cuh ]; then \
      patch=/tmp/sglang-patches/sglang_activation_sail_math.patch; \
      if git apply --reverse --check "$patch" 2>/dev/null; then \
        echo "SGLang already has the SAIL activation math fix"; \
      else \
        git apply --check "$patch"; \
        git apply "$patch"; \
      fi; \
    fi

RUN set -eu; \
    git clone --branch "${MEGATRON_BRANCH}" --single-branch --depth 1 \
        "https://github.com/${MEGATRON_REPO}.git" /root/Megatron-LM; \
    cd /root/Megatron-LM; \
    if [ -n "${MEGATRON_COMMIT}" ]; then \
      git fetch --depth 1 origin "${MEGATRON_COMMIT}"; \
      git checkout --detach "${MEGATRON_COMMIT}"; \
      test "$(git rev-parse HEAD)" = "${MEGATRON_COMMIT}"; \
    fi; \
    git submodule update --init --recursive

# The platform sdist builds against system setuptools; packaging must be new
# enough for canonicalize_version(strip_trailing_zero=...) before installing it.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    pip install --index-url https://pypi.org/simple 'packaging>=24.2' pybind11 'setuptools-scm>=8.0'

RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    mkdir -p /tmp/sail-wheels && \
    pip install --no-deps --index-url "$SAIL_PIP_INDEX" \
        'sglang_kernel==0.4.10+v0.1.0.ppu2.2.1' && \
    python3 -c 'from importlib.metadata import version; assert version("sglang-kernel") == "0.4.10+v0.1.0.ppu2.2.1"'

RUN SGLANG_BUILD_RUST_EXTS=none pip install --no-build-isolation --no-deps -e /sgl-workspace/sglang/python && \
    pip install --no-build-isolation --no-deps -e /sgl-workspace/sglang/radix_transfer_plugins && \
    pip install --no-build-isolation --no-deps -e /root/Megatron-LM && \
    python3 -c 'from importlib.metadata import version; assert version("torch").startswith("2.13.0+") and ".ppu" in version("torch"), version("torch")'

# ====================================== Python dependencies ============================================

# OpenTelemetry is pinned to the verified versions: the
# index now resolves 1.46.x, which drops sdk._logs.LoggingHandler and breaks
# the torchft-nightly 2026.4.3 import guard below. The pins go into the
# shared constraints file so the later torchft install cannot re-upgrade them.
COPY requirements.txt /tmp/miles-upstream-requirements.txt
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    set -eu; \
    python3 -c 'from importlib.metadata import version; print(*(f"{package}=={version(package)}" for package in ("torch", "torchvision")), sep="\n")' > /tmp/sail-runtime-constraints.txt && \
    printf 'opentelemetry-sdk==1.45.2\nopentelemetry-api==1.45.2\nopentelemetry-semantic-conventions==0.66b2\n' >> /tmp/sail-runtime-constraints.txt && \
    grep -Ev '^(ring_flash_attn|sglang-router|torchft-nightly)([[:space:];>=<]|$)' /tmp/miles-upstream-requirements.txt > /tmp/miles-python-requirements.txt && \
    pip install --index-url "$SAIL_PIP_INDEX" --constraint /tmp/sail-runtime-constraints.txt \
        -r /tmp/miles-python-requirements.txt 'datasets>=3.6,<4.8' 'numpy<1.28' \
        'pyarrow==25.0.1' \
        'onnx==1.23.2' \
        'blobfile==3.0.0' 'openai==2.8.0' 'python-dateutil<3' 'tokenizers==0.23.2' \
        'soundfile==0.13.1' 'six>=1.17.0' 'compressed-tensors==0.18.0' \
        opentelemetry-sdk opentelemetry-api opentelemetry-semantic-conventions \
        anthropic build easydict einops fastapi gguf interegular msgspec partial-json-parser \
        pyzmq sentencepiece setproctitle tabulate tiktoken uvloop watchfiles && \
    python3 -c 'import einops, fastapi, msgspec, orjson, setproctitle, zmq; import radix_transfer_plugins.stashes.token_output'

# Install the release-pinned FT wheel for the independent-DP training path.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    grep '^torchft-nightly==' /tmp/miles-upstream-requirements.txt > /tmp/torchft-requirement.txt && \
    pip install --index-url https://pypi.org/simple --constraint /tmp/sail-runtime-constraints.txt -r /tmp/torchft-requirement.txt && \
    python3 -c 'from torchft.process_group import ProcessGroupGloo, ProcessGroupNCCL; from torchft.checkpointing.pg_transport import PGTransport'

# ====================================== Install sgl-model-gateway ============================================

# cu130-torch214-x86_64 is a rolling release: assets are re-uploaded in place
# under unchanged version strings, so a content digest cannot be pinned
# durably. The version-pinned filenames plus the HTTPS GitHub download are
# the integrity boundary for these two artifacts.

RUN set -eu; \
    release_url=https://github.com/radixark/miles-wheels/releases/download/cu130-torch214-x86_64; \
    router_wheel=sglang_router-0.3.2-cp38-abi3-manylinux_2_39_x86_64.whl; \
    gateway_tarball=sgl-model-gateway-linux-x86_64.tar.gz; \
    mkdir -p /tmp/miles-release-wheels; \
    cd /tmp/miles-release-wheels; \
    for asset in "$router_wheel" "$gateway_tarball"; do \
        curl -fSL --http1.1 --retry 3 --speed-limit 4096 --speed-time 60 -o "$asset" "$release_url/$asset"; \
    done; \
    pip install --force-reinstall --no-deps "./$router_wheel"; \
    tar -xzf "$gateway_tarball" -C /usr/local/bin/; \
    chmod +x /usr/local/bin/sgl-model-gateway; \
    sgl-model-gateway --version

# ====================================== SAIL runtime libraries ==========================================
# SAIL platform packages interleaved with the upstream runtime deps. Their build
# order is load-bearing (sglang_kernel before the editable install above, the
# shared constraints file before every constrained install, the SDK envsetup
# before each source build, tvm-ffi reconciled right after its dependents), so
# they keep their verified relative positions rather than being hoisted.

# FlashInfer and Sailify JIT runtime for SAIL.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip set -eu; \
    pip install --no-deps --index-url "$SAIL_PIP_INDEX" --constraint /tmp/sail-runtime-constraints.txt \
        'flashinfer_python==0.6.18+v0.2.0.ppu2.2.0' 'sailify==1.0.0+ppu2.2.1'; \
    pip install --no-deps --index-url https://pypi.org/simple 'apache-tvm-ffi==0.1.11' nvidia-ml-py; \
    python3 -c 'from importlib.metadata import version; from inspect import signature; from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper; assert version("flashinfer-python") == "0.6.18+v0.2.0.ppu2.2.0"; assert "map_dataclass_to_tuple" in signature(make_kwargs_wrapper).parameters'

# Build torch_memory_saver from the upstream Git revision.
RUN git init -q /tmp/torch_memory_saver && \
    git -C /tmp/torch_memory_saver remote add origin https://github.com/fzyzcjy/torch_memory_saver.git && \
    git -C /tmp/torch_memory_saver fetch --depth 1 origin 118b09b3bc7b0cf386745db1eac2601d4aa7e681 && \
    git -C /tmp/torch_memory_saver checkout --detach 118b09b3bc7b0cf386745db1eac2601d4aa7e681 && \
    TMS_CUDA_MAJOR=$(python3 -c 'import torch; print(torch.version.cuda.split(".")[0])') \
    pip install --no-deps --no-build-isolation --no-cache-dir \
        /tmp/torch_memory_saver && \
    python3 -c 'from pathlib import Path; from torch_memory_saver.utils import get_binary_path_from_package; assert Path(get_binary_path_from_package("torch_memory_saver_hook_mode_preload")).is_file()'

# Install the original training bridges from Git.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    git init -q /tmp/mbridge && \
    git -C /tmp/mbridge remote add origin https://github.com/ISEEKYAN/mbridge.git && \
    git -C /tmp/mbridge fetch --depth 1 origin 89eb10887887bc74853f89a4de258c0702932a1c && \
    git -C /tmp/mbridge checkout --detach 89eb10887887bc74853f89a4de258c0702932a1c && \
    pip install --no-deps --index-url https://pypi.org/simple /tmp/mbridge
RUN pip install --no-deps --no-build-isolation \
    git+https://github.com/radixark/Megatron-Bridge.git@a0c6d6e09b0bd4d208c2d936608319d5ab456d87

# TorchTitan is installed for parity with upstream, but the torchtitan backend
# requires torch>=2.14 (miles/backends/torchtitan_utils/arguments.py) while the
# SAIL base image ships torch 2.13.0. The validated training backend on this
# image is Megatron; TorchTitan is not runnable here until a compatible SAIL
# torch is available.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    pip install --index-url "$SAIL_PIP_INDEX" --constraint /tmp/sail-runtime-constraints.txt \
        git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.3.0
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    git clone "https://github.com/${TORCHTITAN_REPO}.git" /root/torchtitan && \
    git -C /root/torchtitan checkout --detach "${TORCHTITAN_COMMIT}" && \
    pip install --index-url https://pypi.org/simple --no-deps -e /root/torchtitan && \
    pip install --index-url "$SAIL_PIP_INDEX" --constraint /tmp/sail-runtime-constraints.txt \
        'spmd_types==0.3.1' 'torch_remat==0.2.2' 'torch_checkpointing==0.1.1' 'grain==0.2.18' && \
    pip install --no-deps --index-url https://pypi.org/simple 'attn-gym==0.0.17'

# The index re-published these sdists (and the modelopt wheel below) after
# the release was cut; version strings are unchanged and the digests were
# re-verified against the current artifacts.
RUN bash -e -o pipefail -c 'source "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh" ppu; \
    set -u; cd /tmp/sail-wheels; mkdir -p /tmp/sail-built-wheels; \
    for spec in \
        "cuda-bindings cuda_bindings 13.0.0+v0.1.0.ppu2.2.0 234b2a6337c119c70bd8d9f9f5a3e25208dc79311b9a43c091e00d0493dc1774" \
        "cuda-python cuda_python 13.0.0+v0.1.0.ppu2.2.0 0156360a75ca7fbba608f8c22e9164ad2a56b3cc3c5827fead4a1c944825db4b" \
        "deep-ep deep_ep 2.2.1+v0.1.0.ppu2.2.0 da480a5bade4d79a85f3c53969389fb2edaf881f311aee26d7a5fb896a03b51e"; do \
        read -r project package version digest <<< "$spec"; \
        file="$package-$version.tar.gz"; \
        curl -fsSL -o "$file" "${SAIL_PIP_INDEX%/simple}/$project/$version/$file"; \
        printf "%s  %s\n" "$digest" "$file" | sha256sum -c -; \
        MAX_JOBS=8 python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
            --wheel-dir /tmp/sail-built-wheels "./$file"; \
    done; \
    python3 -m pip install --no-index --no-deps /tmp/sail-built-wheels/*.whl'

RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip set -eu; \
    pip install --no-deps --index-url "${SAIL_PIP_INDEX}" 'transformer_engine==2.18.0+v0.2.0.ppu2.2.0'; \
    python3 -c 'from importlib.metadata import version; assert version("transformer-engine") == "2.18.0+v0.2.0.ppu2.2.0"'

# Additional SGLang and TE runtime dependencies.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    pip install --index-url "${SAIL_PIP_INDEX}" --constraint /tmp/sail-runtime-constraints.txt \
        IPython 'numba==0.65.1' 'tml-renderers==0.1.0' nvdlfw-inspect

# Qwen rollout uses the SAIL GEMM tuner and linear-attention kernels.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    bash -e -o pipefail -c 'source "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh" ppu; \
        MAX_JOBS=8 python3 -m pip install --no-build-isolation \
            --index-url "$SAIL_PIP_INDEX" --constraint /tmp/sail-runtime-constraints.txt \
            "deep-gemm==1.1.0+v1.1.0.ppu2.2.1" "pla==1.0.0+v0.1.0.ppu2.2.0" \
            "flash-linear-attention==0.5.2+v0.1.0.ppu2.2.1" "xgrammar==0.2.7"'

# SGLang's quantization registry imports ACExt even for BF16 models.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    bash -e -o pipefail -c 'source "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh" ppu; \
        MAX_JOBS=8 python3 -m pip install --no-build-isolation \
            --index-url "$SAIL_PIP_INDEX" --constraint /tmp/sail-runtime-constraints.txt \
            "acext==1.1.0+v0.2.0.ppu2.2.0"; \
        pip install tilelang==0.1.12+v0.2.0.ppu2.2.1 -i "$SAIL_PIP_INDEX"; \
        python3 -m pip install --no-deps --index-url "$SAIL_PIP_INDEX" "tile_kernels==1.0.0"'

# TileLang 0.1.12 supports TVM-FFI 0.1.10–0.1.11. The SAIL FlashInfer JIT
# needs make_kwargs_wrapper(map_dataclass_to_tuple=...) from 0.1.11.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    pip install --no-deps --index-url "$SAIL_PIP_INDEX" 'apache-tvm-ffi==0.1.11' && \
    python3 -c 'from inspect import signature; from tvm_ffi.utils.kwargs_wrapper import make_kwargs_wrapper; assert "map_dataclass_to_tuple" in signature(make_kwargs_wrapper).parameters'

# cuda-bindings is installed without dependencies above.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    pip install --index-url "$SAIL_PIP_INDEX" "cuda-pathfinder==1.9.1"

# ====================================== Install main package ============================================

COPY . /root/miles
# The dashboard plugin is installed only when the source tree carries it.
RUN pip install --no-build-isolation --no-deps -e /root/miles && \
    if [ -d /root/miles/packages/miles-dashboard ]; then \
        pip install --no-build-isolation --no-deps -e /root/miles/packages/miles-dashboard; \
    fi

# CI resolver, recipe tokenizer, Tinker gateway client, and the
# Workplace example's argument parser.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    python3 -m pip install --index-url "$SAIL_PIP_INDEX" 'uv==0.13.9' 'deepseek-recipe==0.2.0' 'tinker==0.36.0' 'typed-argument-parser==1.12.0' && \
    uv --version && \
    python3 -c 'from tinker.types.topk_logprobs import MASK_LOGPROB; from tap import Tap'

RUN git init -q /opt/miles-ext-kernels && \
    git -C /opt/miles-ext-kernels remote add origin https://github.com/radixark/miles-ext-kernels.git && \
    git -C /opt/miles-ext-kernels fetch --depth 1 origin "${MILES_EXT_KERNELS_COMMIT}" && \
    git -C /opt/miles-ext-kernels checkout --detach FETCH_HEAD && \
    test "$(git -C /opt/miles-ext-kernels rev-parse HEAD)" = "${MILES_EXT_KERNELS_COMMIT}"
ENV PYTHONPATH=/opt/miles-ext-kernels:$PYTHONPATH
RUN python3 -c 'import miles_ext_kernels; assert callable(miles_ext_kernels.add_arguments)'

# ====================================== SAIL platform modifications =====================================

# SAIL attention, transfer, and training kernels for the release runtime.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    python3 -m pip install --no-build-isolation --index-url "$SAIL_PIP_INDEX" \
        --constraint /tmp/sail-runtime-constraints.txt \
        'flash-attn==2.8.2+v0.2.0.ppu2.2.1' 'flash-attn-3==3.0.0+v1.0.0.ppu2.2.1' \
        'flash-mla==2.1.0+v1.1.0.ppu2.2.1' 'apex==24.4.1+v0.1.0.ppu2.2.0' \
        'causal-conv1d==1.7.0+v0.1.0.ppu2.2.0' 'mamba-ssm==2.3.1+v0.1.0.ppu2.2.0' \
        'fast-hadamard-transform==1.1.0.post2+v0.1.0.ppu2.2.0'

# The 2026-11-30 modelopt re-upload ships a ce wheel while its sdist still declares
# edition oe, so the thin installer's strategy match fails; install the wheel directly.
RUN --mount=type=cache,id=miles-sail-pip,target=/root/.cache/pip \
    set -eu; \
    modelopt_wheel=nvidia_modelopt-0.47.0+cu130torch2.13.0ubuntu2404ce-cp312-cp312-linux_x86_64.whl; \
    curl -fsSL -o "/tmp/$modelopt_wheel" "${SAIL_PIP_INDEX%/api/pypi/pypi_index/simple}/pypi_generic/nvidia_modelopt/0.47.0%2Bv0.1.0.ppu2.2.1/$modelopt_wheel"; \
    printf '%s  %s\n' 2cf55b0d7223298b3ff8a0803bbf5abe4ffcf19069f75ec8be72cc290f203603 "/tmp/$modelopt_wheel" | sha256sum -c -; \
    python3 -m pip install --index-url "$SAIL_PIP_INDEX" \
        --constraint /tmp/sail-runtime-constraints.txt "/tmp/$modelopt_wheel"; \
    python3 -c 'from importlib.metadata import version; assert version("nvidia-modelopt") == "0.47.0+v0.1.0.ppu2.2.1"; import modelopt.torch.quantization'

# The platform sdist emits a wheel named mooncake-transfer-engine in its metadata.
# Rebuild the index artifact on each uncached layer to avoid pip rejecting its cached wheel.
RUN python3 -m pip install --no-cache-dir --no-build-isolation --index-url "$SAIL_PIP_INDEX" \
    --constraint /tmp/sail-runtime-constraints.txt 'mooncake==0.3.12.post1+v0.1.0.ppu2.2.0'

# Apply the KDA fix shipped in the source tree.
RUN fla_dir=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("fla").submodule_search_locations[0])') && \
    patch --fuzz=0 -p1 -d "$fla_dir" < /root/miles/docker/patch/fla_kda_hoist_next_power_of_2.patch

# Build the in-tree INT4 kernel against the installed platform torch and SDK.
RUN bash -e -c 'source "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh" ppu; \
    TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 python3 -m pip install --no-build-isolation --no-deps \
        /root/miles/miles/kernels/quant/int4_fake'

# Let hggcGraphLaunch tolerate the CUDA-graph memory remap, so EAGLE/MTP
# graph replay works after colocate weight updates; without it the first
# EAGLE draft-extend graph replay after update_weights + memory resume
# segfaults.
ENV HGGC_DEVICE_GRAPH=2

# The SAIL FlashInfer build carries a platform version string below the upstream
# minimum-version assertion, so use the official version-check skip flag. The
# build-time guard above only checks the package version and the tvm_ffi API
# signature, not kernel execution.
ENV SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1

# The verifiers E2E resolves its own requirements in a fresh system-site-packages venv.
# Keep the optional wheels available there without replacing serving-stack packages.
RUN python3 -m pip install --dry-run --report /tmp/verifiers-deps.json \
        --index-url https://pypi.org/simple --constraint /tmp/sail-runtime-constraints.txt \
        -r /root/miles/examples/experimental/verifiers/requirements.txt && \
    python3 -c 'import json; print(*(p["download_info"]["url"] for p in json.load(open("/tmp/verifiers-deps.json"))["install"]), sep="\n")' > /tmp/verifiers-wheels.txt && \
    python3 -m pip wheel --no-deps --wheel-dir /opt/miles-verifiers-wheels -r /tmp/verifiers-wheels.txt
ENV PIP_FIND_LINKS=/opt/miles-verifiers-wheels

# ====================================== Cluster tools ===================================================

COPY docker/install-kube-tools.sh /tmp/install-kube-tools.sh
RUN bash /tmp/install-kube-tools.sh "${TARGETARCH}" && rm -f /tmp/install-kube-tools.sh

# ==================== Image smoke check ====================
# The image must import its OpenTelemetry SDK as built: a mismatched api/sdk
# pair fails Ray's dashboard and with it `ray start`.
RUN python3 -c "import opentelemetry.sdk.metrics, opentelemetry.sdk.trace"

WORKDIR /root/miles