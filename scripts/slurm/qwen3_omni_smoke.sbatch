#!/bin/bash
# Qwen3-Omni 한국어 E2E 스모크 테스트 (self-contained):
# vLLM-Omni 서버 기동 → health 대기 → benchmarks/e2e_smoke.py 실행 → 서버 종료.
#
#   cd nobody-stream
#   sbatch scripts/slurm/qwen3_omni_smoke.sbatch
#
# 클러스터에 맞게 조정: --partition / --account 추가, VENV / HF_HOME 경로.
# FP8로 돌리려면: QWEN_OMNI_MODEL=Qwen/Qwen3-Omni-30B-A3B-Instruct-FP8 sbatch ...
#
#SBATCH --job-name=qwen3-omni-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

MODEL="${QWEN_OMNI_MODEL:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
PORT="${PORT:-8091}"
VENV="${VENV:-$HOME/venvs/vllm-omni}"          # scripts/slurm/README.md 참고
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
AUDIO_FIXTURE="${AUDIO_FIXTURE:-}"             # 지정 시 오디오 입력(S2S) 테스트도 수행

mkdir -p logs results
source "$VENV/bin/activate"

echo "== node: $(hostname), gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "== model: $MODEL"

vllm serve "$MODEL" --omni --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    > "logs/vllm-omni-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# 모델 로드는 수 분 걸린다 (BF16 ~70GB 웨이트). 최대 30분 대기.
echo "== waiting for server (max 30min)..."
for i in $(seq 1 180); do
    if curl -sf "http://localhost:${PORT}/health" > /dev/null; then
        echo "== server up after $((i * 10))s"
        break
    fi
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
        echo "== server process died; last log lines:"
        tail -n 50 "logs/vllm-omni-${SLURM_JOB_ID}.log"
        exit 1
    fi
    if [ "$i" -eq 180 ]; then
        echo "== timeout waiting for server"
        exit 1
    fi
    sleep 10
done

echo "== smoke test: text in -> text+audio out (Korean)"
python benchmarks/e2e_smoke.py \
    --base-url "http://localhost:${PORT}/v1" \
    --model "$MODEL" \
    --output "results/e2e_smoke-${SLURM_JOB_ID}.wav" \
    | tee "results/e2e_smoke-${SLURM_JOB_ID}.json"

if [ -n "$AUDIO_FIXTURE" ]; then
    echo "== smoke test: audio in -> text+audio out (S2S)"
    python benchmarks/e2e_smoke.py \
        --base-url "http://localhost:${PORT}/v1" \
        --model "$MODEL" \
        --audio "$AUDIO_FIXTURE" \
        --output "results/e2e_smoke_s2s-${SLURM_JOB_ID}.wav" \
        | tee "results/e2e_smoke_s2s-${SLURM_JOB_ID}.json"

    # cascade와 같은 지표로 비교하기 위한 본 벤치마크 (QwenOmniPipeline 경유)
    echo "== turn benchmark via VoicePipeline (comparable to cascade)"
    VLLM_OMNI_BASE_URL="http://localhost:${PORT}/v1" QWEN_OMNI_MODEL="$MODEL" \
        python benchmarks/run_turn_bench.py \
            --config configs/e2e.yaml \
            --input "$AUDIO_FIXTURE" \
            --output "results/e2e_turn-${SLURM_JOB_ID}.wav" \
        | tee "results/e2e_turn-${SLURM_JOB_ID}.json"
fi

echo "== done; results in results/, server log in logs/vllm-omni-${SLURM_JOB_ID}.log"
