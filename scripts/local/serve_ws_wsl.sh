#!/bin/bash
# WSL2에서 nobody-stream WebSocket 음성 서버 기동.
# 전제: serve_vllm_wsl.sh로 vLLM이 :8000에 떠 있을 것.
set -euo pipefail

# 워크트리에서 실험 구성을 띄울 때를 위해 덮어쓸 수 있게 둔다.
# 예) REPO=<워크트리 경로> COSY_VENV=~/venvs/cosy-vllm bash scripts/local/serve_ws_wsl.sh
REPO=${REPO:-/mnt/c/Users/zoey/dev/nobody-stream}
COSY=~/CosyVoice
# load_vllm 구성은 vllm 이 설치된 별도 venv 로 띄운다 (scripts/local/setup_cosy_vllm.sh)
COSY_VENV=${COSY_VENV:-$HOME/venvs/cosy}

export PYTHONPATH="$REPO/src:$COSY:$COSY/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"

# ctranslate2(faster-whisper)의 GPU 실행에는 CUDA 12 런타임이 필요하다.
# pip로 받은 nvidia-* 휠은 site-packages 안에 있어 기본 로더 경로에 없다.
SITE=$("$COSY_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$HOME/models/Fun-CosyVoice3-0.5B}"
export COSYVOICE_PROMPT_WAV="${COSYVOICE_PROMPT_WAV:-$REPO/fixtures/prompt_ko.wav}"
export COSYVOICE_PROMPT_TEXT="${COSYVOICE_PROMPT_TEXT:-$(cat "$REPO/fixtures/prompt_ko.txt")}"

cd "$REPO"
exec "$COSY_VENV/bin/python" -m nobody_stream.serving.app \
    --config configs/cascade.local.yaml \
    --port "${PORT:-8080}" \
    "$@"
