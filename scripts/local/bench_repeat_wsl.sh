#!/usr/bin/env bash
# 동일 구성을 N회 반복 측정해 results/<label>-runK.json 으로 남긴다.
#
# 헌장(docs/experiments.md)이 요구하는 "구성당 3회 반복 후 p50"을 위한 스크립트다.
# 1세션 구성은 한 번 돌면 표본이 1개뿐이라 p50이 그 값 자체가 되어버린다.
# 반복 회차를 따로 파일로 남겨야 회차 간 편차를 볼 수 있고, 편차가 20%를 넘으면
# 원인을 찾기 전까지 판정하지 않는다는 규약을 지킬 수 있다.
#
# 회차마다 스택을 재기동한다(RESTART=0으로 끌 수 있다). 4일 10시간 떠 있던 스택에서
# 5회 반복을 돌렸더니 tts_ttfa 편차가 68%까지 벌어졌고, 같은 구성의 4세션 수치가
# 며칠 전 21.14s에서 46.27s로 두 배 넘게 나빠져 있었다. 오래 뜬 프로세스의 상태
# 드리프트가 후보 간 차이보다 크면 어떤 비교도 성립하지 않는다.
set -euo pipefail

REPO="${REPO:-/mnt/c/Users/zoey/dev/nobody-stream}"
VENV="${VENV:-$HOME/venvs/cosy}"
LABEL="${1:?usage: bench_repeat_wsl.sh <label> [repeats] [sessions...]}"
REPEATS="${2:-3}"
shift 2 2>/dev/null || shift 1 2>/dev/null || true
SESSIONS="${*:-1 2 4}"

cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p results

RESTART="${RESTART:-1}"

for k in $(seq 1 "$REPEATS"); do
  out="results/${LABEL}-run${k}.json"
  echo "===== ${LABEL} run ${k}/${REPEATS} -> ${out} ====="
  if [ "$RESTART" = "1" ]; then
    bash "$REPO/scripts/local/restart_stack_wsl.sh" | tail -2 || {
      echo "스택 재기동 실패 - 이 회차는 건너뛴다"; continue; }
  fi
  "$VENV/bin/python" benchmarks/run_concurrency_bench.py \
    --sessions $SESSIONS --warmup 1 --output "$out" 2>&1 | tail -3
done

echo "===== ${LABEL} 요약 ====="
"$VENV/bin/python" scripts/local/summarize_runs.py "$LABEL"
