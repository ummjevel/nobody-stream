#!/bin/bash
# Qwen3-Omni vLLM-Omni 서버를 장시간 띄워두는 잡 (인터랙티브 실험/벤치마크용).
# 스모크 테스트까지 한 번에 돌리려면 qwen3_omni_smoke.sbatch 사용.
#
#   sbatch scripts/slurm/qwen3_omni_serve.sbatch
#   # 접속: http://<node>:8091/v1  (노드명은 squeue로 확인)
#
#SBATCH --job-name=qwen3-omni-serve
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

MODEL="${QWEN_OMNI_MODEL:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
PORT="${PORT:-8091}"
VENV="${VENV:-$HOME/venvs/vllm-omni}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
# Phase 3 동시성(TP=2)으로 돌릴 때: --gres=gpu:2 로 재제출하고 TP=2 지정
TP="${TP:-1}"

mkdir -p logs
source "$VENV/bin/activate"

echo "== node: $(hostname), port: $PORT, model: $MODEL, tp: $TP"

exec vllm serve "$MODEL" --omni --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --tensor-parallel-size "$TP"
