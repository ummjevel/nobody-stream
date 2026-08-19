#!/bin/bash
# WSL2에서 Qwen3-8B vLLM 서버 기동 (RTX 5090).
# TTS(CosyVoice ~3GB)와 GPU를 나눠 쓰므로 memory utilization을 낮게 잡는다.
set -euo pipefail

MODEL="${LLM_MODEL:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
# 같은 GPU에 CosyVoice(~3GB)와 whisper(~2GB)가 함께 올라간다.
# 0.75로 잡으면 whisper를 GPU로 돌릴 때 VRAM이 모자란다 (32GB 카드 기준).
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.62}"

# WSL2에서는 pin memory가 기본 꺼져 있어 UVA 버퍼 생성이 실패한다
# ("RuntimeError: UVA is not available"). 커널 4.19.121+면 켜도 안전.
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
# flashinfer 샘플러는 JIT에 nvcc가 필요한데 이 박스엔 CUDA toolkit이 없다
# (sudo 불가). 네이티브 torch 샘플러로 대체.
export VLLM_USE_FLASHINFER_SAMPLER=0

exec ~/venvs/vllm/bin/vllm serve "$MODEL" \
    --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len 8192
