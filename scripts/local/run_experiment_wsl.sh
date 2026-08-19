#!/usr/bin/env bash
# 후보 구성 하나를 격리 측정한다: 스택 정지 -> 지정 예산으로 재기동 -> 반복 벤치.
#
# 왜 스크립트 파일이어야 하나: 정지 단계에서 `pgrep -f 'vllm serve'` 를 쓰는데,
# 이걸 `wsl -- bash -lc '...'` 로 인라인 실행하면 그 명령줄 자체에 패턴 문자열이
# 들어가 있어 셸이 자기 자신을 매칭해 죽는다. 파일로 두면 cmdline 이 `bash <path>` 라
# 자기 매칭이 일어나지 않는다.
#
# 사용:
#   LABEL=baseline-eq GPU_MEM_UTIL=0.55 bash run_experiment_wsl.sh
#   LABEL=exp-a GPU_MEM_UTIL=0.55 REPO=<워크트리> COSY_VENV=~/venvs/cosy-vllm \
#     CONFIG=configs/exp-a-vllm.local.yaml bash run_experiment_wsl.sh
set -uo pipefail

MAIN=/mnt/c/Users/zoey/dev/nobody-stream
LABEL="${LABEL:?LABEL 필요}"
REPEATS="${REPEATS:-3}"
SESSIONS="${SESSIONS:-1 2 4}"
REPO="${REPO:-$MAIN}"
COSY_VENV="${COSY_VENV:-$HOME/venvs/cosy}"
CONFIG="${CONFIG:-configs/cascade.local.yaml}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.62}"
# fixture 는 항상 메인 레포 것. 코드가 어느 워크트리든 입력은 동일해야 비교가 성립한다.
export FIXTURE_REPO="$MAIN"
export REPO COSY_VENV CONFIG

stop_stack() {
    pgrep -f 'venvs/[a-z-]*/bin/python -m nobody_stream.serving.app' | xargs -r kill 2>/dev/null
    pgrep -f 'venvs/vllm/bin/vllm serve' | xargs -r kill 2>/dev/null
    sleep 8
}

wait_health() {
    local url=$1 name=$2 tries=$3
    for _ in $(seq 1 "$tries"); do
        curl -sf "$url" > /dev/null && { echo "[$LABEL] $name READY"; return 0; }
        sleep 5
    done
    echo "[$LABEL] $name TIMEOUT"
    return 1
}

echo "[$LABEL] 구성: repo=$REPO venv=$COSY_VENV config=$CONFIG gpu_mem_util=$GPU_MEM_UTIL"
stop_stack

nohup bash ~/serve_vllm.sh > ~/vllm_$LABEL.log 2>&1 &
wait_health http://localhost:8000/health vLLM 120 || { tail -20 ~/vllm_$LABEL.log; exit 1; }

nohup bash ~/serve_ws.sh > ~/ws_$LABEL.log 2>&1 &
wait_health http://localhost:8080/health WS 240 || { tail -30 ~/ws_$LABEL.log; exit 1; }

nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

# 벤치 클라이언트는 항상 메인 레포에서 돌린다(하네스 코드를 후보마다 바꾸지 않기 위해).
# 회차별 재기동은 이 스크립트가 이미 했으므로 RESTART=0.
cd "$MAIN"
export PYTHONPATH="$MAIN/src"
mkdir -p results
for k in $(seq 1 "$REPEATS"); do
    echo "[$LABEL] run $k/$REPEATS"
    "$HOME/venvs/cosy/bin/python" benchmarks/run_concurrency_bench.py \
        --sessions $SESSIONS --warmup 1 --output "results/${LABEL}-run${k}.json" 2>&1 | tail -3
    if [ "$k" -lt "$REPEATS" ]; then
        stop_stack
        nohup bash ~/serve_vllm.sh > ~/vllm_$LABEL.log 2>&1 &
        wait_health http://localhost:8000/health vLLM 120 || exit 1
        nohup bash ~/serve_ws.sh > ~/ws_$LABEL.log 2>&1 &
        wait_health http://localhost:8080/health WS 240 || exit 1
    fi
done

echo "===== $LABEL 요약 ====="
"$HOME/venvs/cosy/bin/python" scripts/local/summarize_runs.py "$LABEL"
