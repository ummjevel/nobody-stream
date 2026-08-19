#!/bin/bash
# WSL2에서 cascade 단일 턴 벤치마크 실행.
# 전제: serve_vllm_wsl.sh 로 vLLM이 :8000에 떠 있고,
#       ~/venvs/cosy 에 faster-whisper/openai가 추가 설치되어 있음.
#
# nobody-stream은 requires-python>=3.11이라 py3.10(cosy) venv에 설치하는 대신
# PYTHONPATH로 src를 직접 잡는다 (로컬 검증 한정 우회).
set -euo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream
COSY=~/CosyVoice

export PYTHONPATH="$REPO/src:$COSY:$COSY/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
export COSYVOICE_MODEL_DIR="${COSYVOICE_MODEL_DIR:-$HOME/models/Fun-CosyVoice3-0.5B}"
export COSYVOICE_PROMPT_WAV="${COSYVOICE_PROMPT_WAV:-$REPO/fixtures/prompt_ko.wav}"
export COSYVOICE_PROMPT_TEXT="${COSYVOICE_PROMPT_TEXT:-$(cat "$REPO/fixtures/prompt_ko.txt")}"

cd "$REPO"
exec ~/venvs/cosy/bin/python benchmarks/run_turn_bench.py \
    --config configs/cascade.local.yaml \
    --input fixtures/hello_ko.wav \
    --output out/turn_out.wav \
    "$@"
