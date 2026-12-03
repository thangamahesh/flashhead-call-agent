# FlashHead Lite + SageAttention + GFPGAN + live call agent, fully pre-installed.
# A pod started from this image skips the 30-45 min setup: everything lives in /opt/flashhead.
#
# Built by .github/workflows/build-image.yml -> ghcr.io/<owner>/flashhead-call-agent:latest (no GPU needed)
FROM runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404

# GPUs to compile CUDA kernels for: 8.9 = RTX 4090 / L40S / 6000 Ada, 12.0 = RTX 5090 / PRO 6000.
ARG TORCH_CUDA_ARCH_LIST="8.9;12.0"
# The free GitHub runner has 4 CPUs / 16 GB RAM: SageAttention's nvcc builds must run one at a time
# (MAX_JOBS=4 compiled 4 extensions x 4 files x 8 nvcc threads in parallel and starved the runner).
ARG MAX_JOBS=1

ENV WS=/opt/flashhead \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    FLASH_ATTN_CUDA_ARCHS="80;120" \
    MAX_JOBS=${MAX_JOBS} \
    EXT_PARALLEL=1 \
    NVCC_APPEND_FLAGS="--threads=2" \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HUB_DISABLE_PROGRESS_BARS=1

COPY flashhead.sh /opt/flashhead/flashhead.sh
# venv, FlashHead repo, Lite weights, wav2vec2, GFPGAN, FlashAttention, SageAttention,
# Whisper large-v3-turbo, Kokoro + voice -- all baked in.
RUN FLASHHEAD_BUILD=1 bash /opt/flashhead/flashhead.sh build

# Small, frequently edited files last so changing them doesn't redo the big layer.
COPY call_agent/ /opt/flashhead/call_agent/
COPY pod-start.sh /opt/flashhead/pod-start.sh

EXPOSE 7860 8888 22
# Starts the call agent if ANTHROPIC_API_KEY is set, then RunPod's usual Jupyter + SSH.
CMD ["bash", "/opt/flashhead/pod-start.sh"]
