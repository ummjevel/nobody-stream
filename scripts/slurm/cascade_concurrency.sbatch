#!/bin/bash
# Phase 3: cascade 스택을 H100에 올리고 1/10/50 동시 세션을 측정한다.
# WebSocket 서버 + vLLM을 한 잡 안에서 띄우고 벤치까지 돌린 뒤 정리한다.
#
#   sbatch scripts/slurm/cascade_concurrency.sbatch
#
# 로컬(5090) 실측에서 TTS가 병목으로 나왔으므로, 여기서 확인할 것은
# "H100에서도 tts_ttfa가 세션 수에 정비례하는가"이다.
#
#SBATCH --job-name=cascade-concurrency
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

LLM_MODEL="${LLM_MODEL:-Qwen/Qwen3-8B}"
VLLM_PORT="${VLLM_PORT:-8000}"
WS_PORT="${WS_PORT:-8080}"
SESSIONS="${SESSIONS:-1 10 50}"
FIXTURE="${FIXTURE:-fixtures/vad_ko.wav}"
VENV="${VENV:-$HOME/venvs/stream}"   # scripts/slurm/README.md 참고
CONFIG="${CONFIG:-configs/cascade.yaml}"

mkdir -p logs results
source "$VENV/bin/activate"

echo "== node: $(hostname), gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

cleanup() {
    [ -n "${WS_PID:-}" ] && kill "$WS_PID" 2>/dev/null || true
    [ -n "${VLLM_PID:-}" ] && kill "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

wait_for() {
    local url=$1 name=$2 pid=$3
    for _ in $(seq 1 180); do
        curl -sf "$url" > /dev/null && echo "== $name up" && return 0
        kill -0 "$pid" 2>/dev/null || { echo "== $name died"; return 1; }
        sleep 10
    done
    echo "== $name timeout"
    return 1
}

vllm serve "$LLM_MODEL" --port "$VLLM_PORT" --max-model-len 8192 \
    > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
wait_for "http://localhost:${VLLM_PORT}/health" vLLM "$VLLM_PID" \
    || { tail -30 "logs/vllm-${SLURM_JOB_ID}.log"; exit 1; }

VLLM_BASE_URL="http://localhost:${VLLM_PORT}/v1" \
    python -m nobody_stream.serving.app --config "$CONFIG" --port "$WS_PORT" \
    > "logs/ws-${SLURM_JOB_ID}.log" 2>&1 &
WS_PID=$!
wait_for "http://localhost:${WS_PORT}/health" WS "$WS_PID" \
    || { tail -30 "logs/ws-${SLURM_JOB_ID}.log"; exit 1; }

echo "== concurrency benchmark: sessions $SESSIONS"
PYTHONPATH="benchmarks:${PYTHONPATH:-}" python benchmarks/run_concurrency_bench.py \
    --sessions $SESSIONS \
    --input "$FIXTURE" \
    --url "ws://localhost:${WS_PORT}/ws" \
    --output "results/concurrency-${SLURM_JOB_ID}.json"

python scripts/local/show_concurrency.py "results/concurrency-${SLURM_JOB_ID}.json"
echo "== done; results/concurrency-${SLURM_JOB_ID}.json"
