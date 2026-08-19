#!/bin/bash
# WSL2에서 nobody-stream WebSocket 음성 서버 기동.
#
# REPO / COSY_VENV / CONFIG 를 env 로 바꿀 수 있다. 후보 실험은 워크트리마다 다른 코드와
# venv 를 쓰지만 fixture 는 항상 메인 레포 것을 쓴다 - 헌장의 "동일 fixture" 규약이
# 실수로 깨지지 않도록 FIXTURE_REPO 를 코드 경로와 분리해 뒀다.
set -euo pipefail

REPO="${REPO:-/mnt/c/Users/zoey/dev/nobody-stream}"
FIXTURE_REPO="${FIXTURE_REPO:-/mnt/c/Users/zoey/dev/nobody-stream}"
COSY_VENV="${COSY_VENV:-$HOME/venvs/cosy}"
CONFIG="${CONFIG:-configs/cascade.local.yaml}"
COSY="${COSY:-$HOME/CosyVoice}"

export PYTHONPATH="$REPO/src:$COSY:$COSY/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"

# ctranslate2(faster-whisper)의 GPU 실행에는 CUDA 12 런타임이 필요하다.
# pip로 받은 nvidia-* 휠은 site-packages 안에 있어 기본 로더 경로에 없다.
SITE=$("$COSY_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$HOME/models/Fun-CosyVoice3-0.5B}"
export COSYVOICE_PROMPT_WAV="${COSYVOICE_PROMPT_WAV:-$FIXTURE_REPO/fixtures/prompt_ko.wav}"
export COSYVOICE_PROMPT_TEXT="${COSYVOICE_PROMPT_TEXT:-$(cat "$FIXTURE_REPO/fixtures/prompt_ko.txt")}"

cd "$REPO"
exec "$COSY_VENV/bin/python" -m nobody_stream.serving.app \
    --config "$CONFIG" \
    --port "${PORT:-8080}" \
    "$@"
