#!/usr/bin/env bash
# 스택을 올리고 동시 연결만 걸어 몇 개가 붙는지 본다 (오디오는 안 보냄).
#
# 동시성 벤치에서 16/24 세션 중 정확히 10개만 성공하고 나머지가 전부
# ConnectionRefused 로 떨어지는 현상을, 파이프라인 부하와 분리해 확인하기 위한 것.
# 연결만으로도 10에서 막히면 서버 수용 문제고, 다 붙으면 파이프라인 쪽 문제다.
set -uo pipefail

MAIN=/mnt/c/Users/zoey/dev/nobody-stream
N="${N:-24}"
HOLD="${HOLD:-5}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
export REPO="${REPO:-$MAIN}"
export COSY_VENV="${COSY_VENV:-$HOME/venvs/cosy}"
export CONFIG="${CONFIG:-configs/cascade.local.yaml}"
export FIXTURE_REPO="$MAIN"

cd "$MAIN"
bash scripts/local/stop_stack_wsl.sh

nohup bash ~/serve_vllm.sh > ~/vllm_probe.log 2>&1 &
for _ in $(seq 1 120); do curl -sf http://localhost:8000/health > /dev/null && break; sleep 5; done
curl -sf http://localhost:8000/health > /dev/null || { echo "vLLM 기동 실패"; tail -20 ~/vllm_probe.log; exit 1; }
echo "vLLM READY"

nohup bash ~/serve_ws.sh > ~/ws_probe.log 2>&1 &
for _ in $(seq 1 240); do curl -sf http://localhost:8080/health > /dev/null && break; sleep 5; done
curl -sf http://localhost:8080/health > /dev/null || { echo "WS 기동 실패"; tail -30 ~/ws_probe.log; exit 1; }
echo "WS READY"

"$HOME/venvs/cosy/bin/python" connect_probe.py ws://localhost:8080/ws "$N" "$HOLD"
