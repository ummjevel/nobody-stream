#!/usr/bin/env bash
# 로컬 스택(vLLM + WS 서버) 정지 후 GPU 메모리가 실제로 회수될 때까지 대기.
#
# 반드시 스크립트 파일로 실행할 것. `wsl -- bash -lc '... pgrep -f "vllm serve" ...'`
# 처럼 인라인으로 돌리면 그 명령줄 자체에 패턴이 들어 있어 셸이 자기 자신을 죽인다(exit 15).
#
# 부모만 죽이면 안 된다: vLLM V1 은 EngineCore 를 별도 프로세스로 띄우고, 그 자식이
# GPU 메모리를 계속 물고 있는다. 이걸 남긴 채 다음 구성을 올리면 vLLM 이 초기화 중
# 메모리 프로파일링을 하다가 "free memory 가 15.9GiB -> 29.3GiB 로 늘었다"며
# AssertionError 로 죽는다 - 실제로 24세션 측정이 이렇게 통째로 날아갔다.
set -uo pipefail

# 이 카드는 Windows 데스크톱도 그리고 있어 아무것도 안 띄워도 2~2.5GB가 상주한다.
# 임계값을 2000으로 잡았더니 회수가 끝났는데도 실패로 판정해 TRT 빌드가 날아갔다.
IDLE_MIB="${IDLE_MIB:-4000}"
TRIES="${TRIES:-40}"

kill_all() {
    local sig=$1
    pgrep -f 'venvs/[a-z-]*/bin/python -m nobody_stream.serving.app' | xargs -r kill "$sig" 2>/dev/null
    pgrep -f 'venvs/vllm/bin/vllm serve' | xargs -r kill "$sig" 2>/dev/null
    # vLLM V1 의 엔진/워커 자식들. 부모가 사라져도 남는다.
    pgrep -f 'VLLM::EngineCore' | xargs -r kill "$sig" 2>/dev/null
    pgrep -f 'from multiprocessing.resource_tracker import main' | xargs -r kill "$sig" 2>/dev/null
}

kill_all -TERM
sleep 5

for i in $(seq 1 "$TRIES"); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -lt "$IDLE_MIB" ] && { echo "stopped; gpu=${used}MiB (${i}회 확인)"; exit 0; }
    # 절반쯤 기다렸는데도 안 빠지면 강제 종료
    [ "$i" -eq $((TRIES / 2)) ] && { echo "gpu=${used}MiB - SIGKILL"; kill_all -KILL; }
    sleep 3
done

echo "경고: GPU 메모리가 ${used}MiB 로 남아 있다. 다음 구성 기동이 실패할 수 있다."
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
exit 1
