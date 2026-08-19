#!/bin/bash
# ASR 백엔드 A/B (faster-whisper vs Nemotron 3.5 ASR streaming) — 품질(CER) 게이트용.
#
# docs/experiments.md 후보 B의 **선결 게이트**를 판정한다:
#   "fixture 전체에서 한국어 CER이 faster-whisper 대비 +2%p 이내"
# 이걸 통과해야 latency 측정(benchmarks/run_concurrency_bench.py)으로 넘어간다.
#
# 두 백엔드가 서로 다른 venv에 산다 (transformers 5.x와 CosyVoice 스택은 공존 불가):
#   faster-whisper : ~/venvs/stream (CPU) / ~/venvs/cosy (GPU, CUDA12 런타임 필요)
#   nemotron       : ~/venvs/nemo   (setup_nemotron_wsl.sh)
# 그래서 전사는 프로세스를 나눠 돌리고 JSON으로 모아 비교한다.
#
# 사용법:
#   DEVICE=cpu  bash scripts/local/asr_ab_wsl.sh      # GPU 안 씀 (기본값)
#   DEVICE=cuda bash scripts/local/asr_ab_wsl.sh      # GPU 단독일 때만!
#   LOOKAHEAD=6 DEVICE=cuda bash scripts/local/asr_ab_wsl.sh   # att_context_size [56,6]
#
# 주의: DEVICE=cuda는 GPU를 점유한다. 다른 실험/서버가 올라가 있으면 latency가
# 오염되는 정도가 아니라 OOM으로 죽는다. 헌장대로 GPU 측정은 항상 직렬이다.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"

DEVICE=${DEVICE:-cpu}
LOOKAHEAD=${LOOKAHEAD:-3}      # [56,N]: 0=80ms 3=320ms 6=560ms 13=1.12s
OUTDIR=${OUTDIR:-results}
WHISPER_VENV=${WHISPER_VENV:-$HOME/venvs/stream}
NEMO_VENV=${NEMO_VENV:-$HOME/venvs/nemo}

if [ ! -x "$NEMO_VENV/bin/python" ]; then
    echo "ERROR: $NEMO_VENV 없음 — 먼저 bash scripts/local/setup_nemotron_wsl.sh" >&2
    exit 1
fi
if ! ls fixtures/*.wav >/dev/null 2>&1; then
    echo "ERROR: fixtures/*.wav 없음 (gitignore) — 먼저 bash scripts/local/make_fixtures_wsl.sh" >&2
    exit 1
fi

if [ "$DEVICE" = "cpu" ]; then
    WHISPER_COMPUTE=int8
    NEMO_COMPUTE=float32     # CPU에서 fp16은 느리거나 미지원
else
    WHISPER_COMPUTE=float16
    NEMO_COMPUTE=bfloat16
fi

mkdir -p "$OUTDIR"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

# ctranslate2(faster-whisper)의 GPU 실행에는 CUDA 12 런타임이 필요하다 (serve_ws_wsl.sh와 동일)
if [ "$DEVICE" = "cuda" ]; then
    SITE=$("$WHISPER_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "== A: faster-whisper ($DEVICE/$WHISPER_COMPUTE)"
"$WHISPER_VENV/bin/python" scripts/local/asr_ab.py transcribe \
    --backend faster-whisper --device "$DEVICE" --compute-type "$WHISPER_COMPUTE" \
    --out "$OUTDIR/asr_ab_whisper.json"

# nemotron은 CUDA 13 torch라 위 LD_LIBRARY_PATH를 물려주면 안 된다
echo "== B: nemotron (att_context_size [56,$LOOKAHEAD], $DEVICE/$NEMO_COMPUTE)"
env -u LD_LIBRARY_PATH "$NEMO_VENV/bin/python" scripts/local/asr_ab.py transcribe \
    --backend nemotron --device "$DEVICE" --compute-type "$NEMO_COMPUTE" \
    --lookahead "$LOOKAHEAD" \
    --out "$OUTDIR/asr_ab_nemotron.json"

echo
"$WHISPER_VENV/bin/python" scripts/local/asr_ab.py report \
    --baseline "$OUTDIR/asr_ab_whisper.json" \
    --candidate "$OUTDIR/asr_ab_nemotron.json"
