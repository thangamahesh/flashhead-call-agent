#!/usr/bin/env bash
# SoulX-FlashHead (Lite) + SageAttention + GFPGAN -- setup and run in one script.
# Target: 1x RTX 4090 pod, image runpod/pytorch with CUDA 12.8 *devel*, volume mounted at /workspace.
#
#   bash flashhead.sh                       # setup if needed, then start the live call AGENT (default) on :7860
#   bash flashhead.sh agent                 # mic -> Whisper -> Claude -> Kokoro TTS -> FlashHead Lite + GFPGAN -> browser
#                                           #   needs ANTHROPIC_API_KEY (RunPod secret/env) and call_agent/ next to this script
#   bash flashhead.sh call                  # upstream Gradio streaming demo (upload audio, GFPGAN inline)
#   bash flashhead.sh file face.png a.wav [name]   # offline: Lite video -> GFPGAN video in /workspace/outputs
#   bash flashhead.sh setup                 # setup only
#   bash flashhead.sh build                 # docker build: setup + agent deps + model prefetch, no GPU needed
#
# Env knobs:
#   GFPGAN_WEIGHT=0.5   0 = untouched face, 1 = full GFPGAN (0.3-0.6 keeps lips natural)
#   GFPGAN=0            turn GFPGAN off (to compare speed/quality in the call demo)
#   GFPGAN_FP16=1       fp16 GFPGAN (auto-falls back to fp32 if it overflows)
#   GFPGAN_BATCH=16     frames per GFPGAN forward pass
#   PORT=7860
#   Agent: CLAUDE_MODEL=claude-opus-5-5 CLAUDE_EFFORT=low AVATAR_IMAGE=face.png TTS_VOICE=af_heart
#          WHISPER_MODEL=large-v3-turbo END_SILENCE_MS=600 AGENT_PROMPT="..."
set -euo pipefail

WS=${WS:-/workspace}                  # the Docker image bakes everything into WS=/opt/flashhead
REPO=$WS/SoulX-FlashHead
VENV=$WS/venv-flashhead
OUT_DIR=$WS/outputs
GFPGAN_MODEL=$REPO/models/gfpgan/GFPGANv1.4.pth
DONE_MARK=$WS/.flashhead_setup_done
AGENT_MARK=$WS/.flashhead_agent_done
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AGENT_DIR=${AGENT_DIR:-$SCRIPT_DIR/call_agent}
export HF_HOME=$WS/hf_cache
mkdir -p "$WS"                        # pods without a volume have no /workspace
# Build CUDA kernels only for this GPU (8.9 = RTX 4090, 12.0 = RTX 5090); faster SageAttention build.
GPU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)   # no GPU at docker build
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-${GPU_ARCH:-8.9}}"
BUILD=${FLASHHEAD_BUILD:-0}           # 1 = building a Docker image (no GPU present)
export MAX_JOBS=${MAX_JOBS:-8}
export GFPGAN_WEIGHT=${GFPGAN_WEIGHT:-0.5}
export GFPGAN=${GFPGAN:-1}
export GFPGAN_MODEL
PORT=${PORT:-7860}

# --------------------------------------------------------------------------- setup
setup() {
  echo "==> System packages"
  apt-get update -y
  apt-get install -y --no-install-recommends git git-lfs ffmpeg wget libgl1 libglib2.0-0 \
    python3.10 python3.10-venv python3.10-dev || \
  apt-get install -y --no-install-recommends git git-lfs ffmpeg wget libgl1 libglib2.0-0
  [ "$BUILD" = 1 ] && echo "image build: no GPU, compiling for TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" || nvidia-smi
  nvcc --version || { echo "nvcc not found: use a *devel* CUDA 12.x image (SageAttention compiles CUDA kernels)"; exit 1; }

  echo "==> Python venv (README uses Python 3.10)"
  local PY; PY=$(command -v python3.10 || command -v python3)
  [ -d "$VENV" ] || "$PY" -m venv "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  pip install -U pip wheel setuptools ninja packaging

  echo "==> Clone SoulX-FlashHead"
  [ -d "$REPO" ] || git clone https://github.com/Soul-AILab/SoulX-FlashHead.git "$REPO"
  cd "$REPO"

  echo "==> PyTorch 2.7.1 + cu128 (pinned by the FlashHead README)"
  pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  # requirements.txt pins nvidia-nccl-cu12==2.27.3, which pip can't resolve against torch 2.7.1 (needs 2.26.2).
  # Install everything else first, then put the repo's NCCL pin on top without re-resolving torch.
  grep -v '^nvidia-nccl-cu12' requirements.txt > /tmp/fh-req.txt
  pip install -r /tmp/fh-req.txt
  NCCL_PIN=$(grep '^nvidia-nccl-cu12' requirements.txt || true)
  [ -n "$NCCL_PIN" ] && pip install --no-deps "$NCCL_PIN"
  pip install gradio==5.50.0

  echo "==> FlashAttention 2.8.0.post2"
  python -c "import flash_attn" 2>/dev/null && echo "already installed" ||     pip install flash_attn==2.8.0.post2 --no-build-isolation

  echo "==> SageAttention 2.2.0"
  if python -c "import sageattention" 2>/dev/null; then
    echo "already installed"
  elif ! pip install sageattention==2.2.0 --no-build-isolation; then
    echo "PyPI build failed -> building SageAttention from source"
    rm -rf /tmp/SageAttention
    git clone https://github.com/thu-ml/SageAttention.git /tmp/SageAttention
    (cd /tmp/SageAttention && pip install . --no-build-isolation)
  fi

  echo "==> GFPGAN"
  pip install basicsr facexlib gfpgan
  # basicsr imports torchvision.transforms.functional_tensor, removed in torchvision>=0.17.
  local DEG
  DEG=$(python -c 'import importlib.util,os;s=importlib.util.find_spec("basicsr");print(os.path.join(os.path.dirname(s.origin),"data","degradations.py"))')
  sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/' "$DEG"
  # Re-pin torch in case gfpgan/basicsr pulled a different build.
  pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

  echo "==> Weights (Lite only: Model_Lite + VAE_LTX; skips Model_Pro and VAE_Wan)"
  # RunPod images set HF_HUB_ENABLE_HF_TRANSFER=1, which fails unless hf_transfer is installed.
  pip install "huggingface_hub[cli]" hf_transfer
  huggingface-cli download Soul-AILab/SoulX-FlashHead-1_3B --local-dir models/SoulX-FlashHead-1_3B \
    --include "Model_Lite/*" "VAE_LTX/*" "config.json" "model_index.json"
  huggingface-cli download facebook/wav2vec2-base-960h --local-dir models/wav2vec2-base-960h
  mkdir -p models/gfpgan
  [ -f "$GFPGAN_MODEL" ] || wget -q -O "$GFPGAN_MODEL" \
    https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth

  write_helpers
  if [ "$BUILD" = 1 ]; then
    echo "==> Pre-downloading the face detector weights (CPU, no GPU at build time)"
    (cd "$REPO" && python -c "import torch; from facexlib.utils.face_restoration_helper import FaceRestoreHelper as F; F(1, face_size=512, det_model='retinaface_resnet50', use_parse=False, device=torch.device('cpu'))")
    python -c "import torch, flash_attn, sageattention, gfpgan; print('imports OK: torch', torch.__version__, 'flash_attn', flash_attn.__version__)"       || echo "WARNING: import check failed without a GPU; it is re-checked on the pod"
  else
    echo "==> Pre-loading GFPGAN + face detector (downloads detector weights once)"
    (cd "$REPO" && python -c "import gfpgan_stage as g; g.load(); print('GFPGAN stage ready, fp16 =', g._s['fp16'])")

    echo "==> Sanity check"
    python - <<'EOF'
import torch, flash_attn, sageattention, gfpgan
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("flash_attn", flash_attn.__version__, "| sageattention OK | gfpgan OK")
EOF
  fi
  touch "$DONE_MARK"
  echo "==> Setup complete"
}

# --------------------------------------------------------------------------- helpers written onto the pod
write_helpers() {
  cd "$REPO"

  # Streaming-tuned GFPGAN stage (not the default GFPGANer batch path):
  #   - face detected ONCE per chunk (not every frame); the alignment is reused for all frames of the chunk
  #   - crop + paste-back done on the GPU with grid_sample (no per-frame CPU warps / blends)
  #   - all frames of a chunk go through the GFPGAN net in one fp16 batch
  #   - randomize_noise=False -> no frame-to-frame flicker
  #   - blends restored/original face by GFPGAN_WEIGHT with a feathered face mask
  cat > gfpgan_stage.py <<'EOF'
import os, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

_s = {}
FACE = 512

def enabled():
    return os.environ.get("GFPGAN", "1") != "0"

def _face_mask(n=FACE):
    m = np.zeros((n, n), np.float32)
    cv2.ellipse(m, (n // 2, int(n * 0.53)), (int(n * 0.40), int(n * 0.47)), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), n * 0.04)

def load():
    if _s:
        return _s
    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    dev = torch.device("cuda")
    net = GFPGANv1Clean(out_size=FACE, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                        fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
                        narrow=1, sft_half=True)
    ck = torch.load(os.environ["GFPGAN_MODEL"], map_location="cpu")
    net.load_state_dict(ck["params_ema"] if "params_ema" in ck else ck["params"], strict=True)
    net.eval().to(dev)
    fp16 = os.environ.get("GFPGAN_FP16", "1") == "1"
    if fp16:
        net.half()
    helper = FaceRestoreHelper(1, face_size=FACE, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                               save_ext="png", use_parse=False, device=dev,
                               model_rootpath=os.path.join(os.path.dirname(os.environ["GFPGAN_MODEL"]), "facexlib"))
    _s.update(net=net, helper=helper, dev=dev, fp16=fp16,
              mask=torch.from_numpy(_face_mask()).to(dev)[None, None])
    return _s

def _detect(frame_bgr):
    h = _s["helper"]
    h.clean_all()
    h.read_image(frame_bgr)
    if h.get_face_landmarks_5(only_center_face=True, eye_dist_threshold=5) == 0:
        return None
    h.align_warp_face()
    return h.affine_matrices[0].astype(np.float32)          # 2x3: frame -> aligned face

def _grid(M, out_h, out_w, in_h, in_w, n):
    """Sampling grid: output pixel (x,y) -> input pixel M @ [x,y,1], normalized for grid_sample."""
    dev = _s["dev"]
    ys, xs = torch.meshgrid(torch.arange(out_h, device=dev, dtype=torch.float32),
                            torch.arange(out_w, device=dev, dtype=torch.float32), indexing="ij")
    m = torch.as_tensor(M, device=dev)
    sx = m[0, 0] * xs + m[0, 1] * ys + m[0, 2]
    sy = m[1, 0] * xs + m[1, 1] * ys + m[1, 2]
    g = torch.stack([(2 * sx + 1) / in_w - 1, (2 * sy + 1) / in_h - 1], -1)[None]
    return g.expand(n, -1, -1, -1).contiguous()

@torch.no_grad()
def _net(batch):
    s = _s
    x = batch.half() if s["fp16"] else batch
    out = s["net"](x, return_rgb=False, randomize_noise=False)[0].float()
    if s["fp16"] and not torch.isfinite(out).all():          # fp16 overflow -> fall back to fp32 for good
        s["net"].float(); s["fp16"] = False
        out = s["net"](batch, return_rgb=False, randomize_noise=False)[0]
    return out

@torch.no_grad()
def enhance_frames(frames_rgb):
    """frames_rgb: [T,H,W,3] RGB 0..255. Returns (uint8 RGB [T,H,W,3], seconds spent)."""
    frames = np.asarray(frames_rgb).astype(np.uint8)
    if not enabled():
        return frames, 0.0
    load()
    t0 = time.time()
    A = _detect(np.ascontiguousarray(frames[0][..., ::-1]))  # one detection per chunk
    if A is None:
        return frames, time.time() - t0
    T, H, W, _ = frames.shape
    w = float(os.environ.get("GFPGAN_WEIGHT", "0.5"))
    bs = int(os.environ.get("GFPGAN_BATCH", "16"))

    x = torch.from_numpy(frames).to(_s["dev"]).permute(0, 3, 1, 2).float() / 255.0
    crops = F.grid_sample(x, _grid(cv2.invertAffineTransform(A), FACE, FACE, H, W, T),
                          mode="bilinear", padding_mode="border", align_corners=False)
    inp = (crops - 0.5) / 0.5
    rest = torch.cat([_net(inp[i:i + bs]) for i in range(0, T, bs)]).clamp(-1, 1) * 0.5 + 0.5
    rest = w * rest + (1 - w) * crops

    pg = _grid(A, H, W, FACE, FACE, T)
    pasted = F.grid_sample(rest, pg, mode="bilinear", padding_mode="zeros", align_corners=False)
    m = F.grid_sample(_s["mask"], pg[:1], mode="bilinear", padding_mode="zeros", align_corners=False)
    y = m * pasted + (1 - m) * x
    out = (y * 255).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return out, time.time() - t0
EOF

  # Real-time call demo = upstream streaming app with GFPGAN applied to every chunk before it is streamed.
  # GFPGAN runs in the consumer thread, so it overlaps with FlashHead generating the next chunk.
  python - <<'EOF'
src = open("gradio_app_streaming.py", encoding="utf-8").read()

anchor = "        chunk_frames = torch.from_numpy(chunk_frames_np)\n"
assert anchor in src, "upstream gradio_app_streaming.py changed: GFPGAN hook anchor not found"
hook = (
    "        _chunk_s = len(chunk_frames_np) / tgt_fps\n"
    "        chunk_frames_np, _gf_s = gfpgan_stage.enhance_frames(chunk_frames_np)\n"
    "        logger.info(f\"GFPGAN chunk-{chunk_idx}: {_gf_s:.2f}s for {_chunk_s:.2f}s of video \"\n"
    "                    f\"({'REAL-TIME OK' if _gf_s < _chunk_s else 'TOO SLOW for real-time'})\")\n"
)
src = src.replace(anchor, hook + anchor, 1)

src = src.replace("from loguru import logger\n", "from loguru import logger\nimport gfpgan_stage\n", 1)

launch = "    app.launch()"
assert launch in src, "upstream launch() changed"
src = src.replace(launch, "    app.queue().launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))", 1)

open("gradio_app_call.py", "w", encoding="utf-8").write(src)
print("wrote gradio_app_call.py")
EOF
}

# --------------------------------------------------------------------------- run modes
activate() {
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  cd "$REPO"
  [ -f gradio_app_call.py ] && [ -f gfpgan_stage.py ] || write_helpers
}

run_call() {
  activate
  echo "==> Real-time call demo (Lite, GFPGAN=${GFPGAN}, weight ${GFPGAN_WEIGHT}) on port $PORT"
  echo "    RunPod: open https://<POD_ID>-${PORT}.proxy.runpod.net"
  echo "    Watch the log: each chunk prints 'REAL-TIME OK' or 'TOO SLOW for real-time'."
  python gradio_app_call.py
}

setup_agent() {
  echo "==> Installing call-agent deps (Whisper STT, Kokoro TTS, VAD, Claude SDK, FastAPI)"
  apt-get update -y && apt-get install -y --no-install-recommends espeak-ng
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  pip install fastapi "uvicorn[standard]" faster-whisper kokoro soundfile webrtcvad-wheels anthropic scipy       nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
  # Re-pin torch in case kokoro pulled a different build.
  pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
  touch "$AGENT_MARK"
}

prefetch_agent_models() {
  echo "==> Pre-downloading Whisper (${WHISPER_MODEL:-large-v3-turbo}) and Kokoro (${TTS_VOICE:-af_heart})"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  # A failed pre-download only costs a few minutes on the first call; don't fail the image build for it.
  python - <<'EOF' || echo "WARNING: agent model pre-download failed; they download on first start"
import os
from faster_whisper import WhisperModel
WhisperModel(os.environ.get("WHISPER_MODEL", "large-v3-turbo"), device="cpu", compute_type="int8")
from kokoro import KPipeline
p = KPipeline(lang_code=os.environ.get("TTS_LANG", "a"), repo_id="hexgrad/Kokoro-82M", device="cpu")
p.load_voice(os.environ.get("TTS_VOICE", "af_heart"))
list(p("Hello, the avatar is ready.", voice=os.environ.get("TTS_VOICE", "af_heart")))      # also pulls the spaCy/G2P data on first use
print("agent models cached")
EOF
}

build_image() {
  setup
  setup_agent
  prefetch_agent_models
  pip cache purge || true
  rm -rf /var/lib/apt/lists/* /tmp/SageAttention /tmp/fh-req.txt
}

run_agent() {
  [ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "ANTHROPIC_API_KEY is not set (add it as a RunPod secret / pod env var)"; exit 1; }
  [ -f "$AGENT_DIR/server.py" ] || { echo "missing $AGENT_DIR/server.py -- copy call_agent/ next to flashhead.sh"; exit 1; }
  [ -f "$AGENT_MARK" ] || setup_agent
  activate
  # faster-whisper (CTranslate2) loads cuBLAS/cuDNN from the pip wheels
  LD_LIBRARY_PATH=$(python - <<'EOF'
import os, nvidia.cublas, nvidia.cudnn
print(":".join(os.path.join(os.path.dirname(m.__file__), "lib") for m in (nvidia.cublas, nvidia.cudnn)))
EOF
):${LD_LIBRARY_PATH:-}
  export LD_LIBRARY_PATH FLASHHEAD_REPO=$REPO
  echo "==> Live call agent (Lite + GFPGAN=${GFPGAN}, Claude ${CLAUDE_MODEL:-claude-opus-5-5}) on port $PORT"
  echo "    RunPod: open https://<POD_ID>-${PORT}.proxy.runpod.net  -> Start call (use headphones)"
  echo "    Log shows per-chunk timing; 'NOT real-time' warnings mean the GPU can't keep up."
  cd "$AGENT_DIR"
  exec uvicorn server:app --host 0.0.0.0 --port "$PORT" --ws-max-size 16777216
}

run_file() {
  [ $# -ge 2 ] || { echo "usage: $0 file <face.png> <audio.wav> [name]"; exit 1; }
  local IMG AUDIO NAME RAW FINAL t0 t1 t2
  IMG=$(realpath "$1"); AUDIO=$(realpath "$2"); NAME=${3:-res_$(date +%Y%m%d_%H%M%S)}
  activate
  mkdir -p "$OUT_DIR"
  RAW=$OUT_DIR/$NAME.mp4
  FINAL=$OUT_DIR/${NAME}_gfpgan.mp4

  echo "==> [1/2] FlashHead Lite"
  t0=$(date +%s)
  python generate_video.py \
    --ckpt_dir models/SoulX-FlashHead-1_3B --wav2vec_dir models/wav2vec2-base-960h \
    --model_type lite --cond_image "$IMG" --audio_path "$AUDIO" \
    --audio_encode_mode stream --save_file "$RAW"
  t1=$(date +%s)
  [ -f "$RAW" ] || { echo "FlashHead produced no video at $RAW"; exit 1; }

  echo "==> [2/2] GFPGAN (weight $GFPGAN_WEIGHT)"
  RAW="$RAW" FINAL="$FINAL" python - <<'EOF'
import os, subprocess, tempfile, cv2, numpy as np
import gfpgan_stage
raw, final = os.environ["RAW"], os.environ["FINAL"]
cap = cv2.VideoCapture(raw)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
with tempfile.TemporaryDirectory() as tmp:
    silent = os.path.join(tmp, "silent.mp4")
    out = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    step = max(1, int(round(fps)))   # ~1 s chunks, same as streaming
    done = False
    while not done:
        buf = []
        while len(buf) < step:
            ok, bgr = cap.read()
            if not ok:
                done = True
                break
            buf.append(bgr[..., ::-1])
        if buf:
            rgb, _ = gfpgan_stage.enhance_frames(np.stack(buf))
            for f in rgb:
                out.write(np.ascontiguousarray(f[..., ::-1]))
    cap.release(); out.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", raw,
                    "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", final], check=True)
EOF
  t2=$(date +%s)
  echo
  echo "FlashHead: $((t1 - t0))s -> $RAW"
  echo "GFPGAN:    $((t2 - t1))s -> $FINAL"
}

# --------------------------------------------------------------------------- main
MODE=${1:-agent}
[ $# -gt 0 ] && shift
if [ "$MODE" = "build" ]; then
  build_image; exit 0
fi
if [ "$MODE" = "setup" ] || [ ! -f "$DONE_MARK" ]; then
  setup
  [ "$MODE" = "setup" ] && exit 0
fi

case "$MODE" in
  agent) run_agent ;;
  agent-setup) setup_agent; prefetch_agent_models ;;   # agent deps + Whisper/Kokoro weights, no API key needed
  call) run_call ;;
  file) run_file "$@" ;;
  *) echo "unknown mode '$MODE' (use: agent | agent-setup | call | file | setup | build)"; exit 1 ;;
esac
