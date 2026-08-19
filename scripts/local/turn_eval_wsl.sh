#!/bin/bash
# 턴 종료 정책 A/B 평가 (docs/experiments.md 후보 C).
#
#   bash scripts/local/turn_eval_wsl.sh                  # 두 정책 모두
#   bash scripts/local/turn_eval_wsl.sh --verify-features # log-mel이 upstream과 같은지만 확인
#
# CPU 전용이다. RTX 5090에는 라이브 서버가 올라가 있으므로 이 스크립트는 GPU를
# 절대 잡지 않는다 (Silero VAD는 CPU 텐서, onnxruntime은 CPUExecutionProvider).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${PYTHON:-~/venvs/stream/bin/python}
MODEL=${SMART_TURN_ONNX:-~/models/smart-turn/smart-turn-v3.2-cpu.onnx}
cd "$REPO"

# GPU를 물리적으로 못 잡게 막는다. torch(silero)가 실수로 cuda를 초기화하면
# 라이브 서버의 31GB 옆에서 컨텍스트를 하나 더 여는 셈이 된다.
export CUDA_VISIBLE_DEVICES=""

if [ "${1:-}" = "--verify-features" ]; then
    # 런타임에는 transformers를 넣지 않으므로, 임시 격리 환경에서만 대조한다.
    # ~/venvs/stream 은 건드리지 않는다.
    echo "== log-mel vs transformers.WhisperFeatureExtractor"
    UV_TORCH_BACKEND=cpu PYTHONPATH=src ~/.local/bin/uv run --quiet --isolated --python 3.12 \
        --with numpy --with transformers --with torch \
        python scripts/local/_verify_features.py
    exit 0
fi

if [ ! -f "${MODEL/#\~/$HOME}" ]; then
    echo "smart-turn ONNX가 없습니다: $MODEL"
    echo "  mkdir -p ~/models/smart-turn && cd ~/models/smart-turn && \\"
    echo "    curl -sLO https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
    exit 1
fi
if [ ! -f fixtures/turn/manifest.json ]; then
    echo "판정 세트가 없습니다. 먼저: bash scripts/local/make_fixtures_wsl.sh turn"
    exit 1
fi

# 실시간 재생 속도로 돌리므로 fixture 총 길이(~2분)만큼 걸린다. 정책당 1회.
PYTHONPATH=src $PY benchmarks/run_turn_policy_eval.py \
    --fixtures fixtures/turn \
    --model "$MODEL" \
    --threshold "${TURN_THRESHOLD:-0.5}" \
    --grace-ms "${TURN_GRACE_MS:-2000}" \
    --min-silence-ms "${VAD_MIN_SILENCE_MS:-500}" \
    --out "${OUT:-out/turn_policy_eval.json}" \
    "$@"

echo
echo "== 채택 임계값 (docs/experiments.md 후보 C)"
echo "   false-interrupt rate: 침묵 정책 대비 50% 이상 감소"
echo "   endpoint latency    : 증가 +100ms 이내"
echo "   비용 게이트         : CPU 추론 p95 <= 50ms"
