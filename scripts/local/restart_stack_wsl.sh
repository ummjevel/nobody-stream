#!/bin/bash
# 로컬 스택(vLLM + WebSocket 서버) 재기동 후 두 헬스체크를 기다린다.
# pkill을 쓰면 이 스크립트를 호출한 셸까지 죽는 경우가 있어 PID 파일로 관리한다.
set -uo pipefail

REPO=/mnt/c/Users/zoey/dev/nobody-stream

stop() {
    for name in vllm_serve ws_server; do
        if [ -f ~/.$name.pid ] && kill -0 "$(cat ~/.$name.pid)" 2>/dev/null; then
            kill "$(cat ~/.$name.pid)" 2>/dev/null || true
        fi
    done
    # 남은 프로세스 정리 (자기 자신은 제외되도록 정확한 커맨드로 매칭)
    pgrep -f 'venvs/vllm/bin/vllm serve' | xargs -r kill 2>/dev/null || true
    pgrep -f 'nobody_stream.serving.app' | xargs -r kill 2>/dev/null || true
    sleep 5
}

wait_for() {
    local url=$1 name=$2 pid=$3 tries=${4:-120}
    for _ in $(seq 1 "$tries"); do
        curl -sf "$url" > /dev/null && echo "$name READY" && return 0
        kill -0 "$pid" 2>/dev/null || { echo "$name DIED"; return 1; }
        sleep 5
    done
    echo "$name TIMEOUT"
    return 1
}

stop
cd "$REPO"

nohup bash ~/serve_vllm.sh > ~/vllm_serve.log 2>&1 &
echo $! > ~/.vllm_serve.pid
sleep 2
VLLM_PID=$(pgrep -f 'venvs/vllm/bin/vllm serve' | head -1)
wait_for http://localhost:8000/health vLLM "${VLLM_PID:-$$}" || { tail -15 ~/vllm_serve.log; exit 1; }

nohup bash ~/serve_ws.sh > ~/ws_server.log 2>&1 &
echo $! > ~/.ws_server.pid
sleep 2
WS_PID=$(pgrep -f 'nobody_stream.serving.app' | head -1)
wait_for http://localhost:8080/health WS "${WS_PID:-$$}" || { tail -15 ~/ws_server.log; exit 1; }

nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "STACK_READY"
