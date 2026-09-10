# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# IndicConformer ASR server.
#
# The model lives in the vLLM tree, so this builds vLLM from the working copy
# rather than pulling a release image: `IndicConformerModelState` depends on
# `vllm.v1.worker.gpu.model_states`, which released images predate.
#
# Build from the repository root:
#   docker build -f examples/speech_to_text/indic_conformer/Dockerfile -t indic-conformer .

# The `devel` base, not `runtime`: vLLM's kernel providers compile at runtime,
# not at build time. Triton JIT-compiles its CUDA driver shim with a C compiler
# and FlashInfer builds its sampling kernels with nvcc on first use, so a
# runtime-only image dies during engine startup.
#
# CUDA 13 to match the precompiled wheel this image installs, which is built
# against torch cu130. That wheel carries sm_120, so the server runs on
# Blackwell (RTX 5090, RTX 6000 Pro) as well as the older arches.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1

# gcc/g++ are not optional: Triton JIT-compiles its CUDA driver shim and its
# kernels at runtime, so a compiler must be present in the serving image even
# though nothing is built from source here.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates libsndfile1 gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# uv brings its own Python, so the base image needs no system interpreter.
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:/opt/venv/bin:${PATH}" \
    VIRTUAL_ENV=/opt/venv
RUN uv venv --python 3.12 /opt/venv

WORKDIR /workspace/vllm
COPY . .

# This change is pure Python, so precompiled kernels are used and nothing is
# built from CUDA source.
#
# Pin the wheel rather than letting setup.py resolve one. Left unset it asks
# GitHub for whatever upstream main points at *now* and demands a wheel for
# that commit, so the build breaks whenever upstream moves ahead of the
# published wheels — unrelated to anything in this tree. Pass the wheel built
# from this branch's own upstream base instead:
#   --build-arg VLLM_PRECOMPILED_WHEEL_LOCATION=https://wheels.vllm.ai/<base sha>/<variant>/vllm-<version>-cp38-abi3-manylinux_2_28_x86_64.whl
ARG VLLM_PRECOMPILED_WHEEL_LOCATION=""
RUN --mount=type=cache,target=/root/.cache/uv \
    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_LOCATION="${VLLM_PRECOMPILED_WHEEL_LOCATION}" \
    uv pip install -e . --torch-backend=auto \
    && uv pip install soundfile librosa

# The model keeps per-request transcripts on a ModelState, which only the V2
# model runner constructs.
ENV VLLM_USE_V2_MODEL_RUNNER=1

# `--speculative-config method=transcript` below replays the already-decided
# transcript in batches instead of one token per engine step. It is not a
# prediction, so every token is accepted; see README.md.

# `--max-num-batched-tokens` is the encoder batching lever, not a decode knob:
# the scheduler caps encoder admission at `max_num_encoder_input_tokens`, which
# defaults to this value. Left at the default the speculator's draft slots pin
# it to 2048, which at ~135 encoder frames per utterance admits at most ~15
# audio items per step, so the encoder runs mostly one utterance at a time and
# the GPU idles. Raising it to 16384 is worth ~35% throughput at 32-way
# concurrency; 32768 measured no better.

EXPOSE 8000

# Mount the converted checkpoint at /model (see README.md).
ENTRYPOINT ["vllm", "serve", "/model", \
            "--served-model-name", "indicconformer", \
            "--host", "0.0.0.0", \
            "--port", "8000", \
            "--dtype", "bfloat16", \
            "--max-model-len", "1024", \
            "--max-num-seqs", "32", \
            "--max-num-batched-tokens", "16384", \
            "--speculative-config", \
            "{\"method\": \"transcript\", \"num_speculative_tokens\": 128}"]
