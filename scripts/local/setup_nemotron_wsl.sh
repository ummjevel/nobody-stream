#!/bin/bash
# WSL2에서 Nemotron 3.5 ASR streaming 0.6B 추론용 venv 구성 (실험 후보 B).
#
# ~/venvs/cosy 를 건드리지 않고 ~/venvs/nemo 를 새로 만든다. cosy 에서는 라이브
# 서버가 돌고 있고, 이쪽은 transformers>=5.13 을 요구해서 섞으면 서로 깨진다.
#
# NeMo(nemo_toolkit[asr]) 대신 HF transformers 경로를 쓰는 이유:
# - 모델 카드가 안내하는 NeMo 설치는 git+https://github.com/NVIDIA/NeMo.git@main
#   이라 커밋이 흔들린다. 벤치마크 재현성이 생명인 실험에는 부적합.
# - transformers 경로는 AutoModelForRNNT/AutoProcessor 로 릴리스 버전에 고정된다.
# - 어댑터(nobody_stream/asr/nemotron_asr.py)가 쓰는 스트리밍 API가 이쪽이다.
#
# torch 핀 없음: RTX 5090(sm_120)은 최신 PyPI 휠이라야 커널이 들어 있다.
set -euo pipefail

UV=~/.local/bin/uv
VENV=~/venvs/nemo

# 모델 카드 명시 요구사항. sudo 불가 환경이면 이미 깔려 있는지만 확인하고 넘어간다.
for lib in libsndfile ffmpeg; do
    case "$lib" in
        libsndfile) ldconfig -p | grep -q libsndfile || echo "WARN: libsndfile1 없음 (apt-get install -y libsndfile1)";;
        ffmpeg) command -v ffmpeg >/dev/null || echo "WARN: ffmpeg 없음 (apt-get install -y ffmpeg)";;
    esac
done

$UV venv "$VENV" --python 3.12 --clear

# transformers>=5.13.0: AutoModelForRNNT 와 Nemotron3_5AsrProcessor 가 들어온 버전.
# librosa: NemotronAsrStreamingFeatureExtractor 의 하드 의존성. transformers 가
#   자동으로 끌고 오지 않아서, 없으면 AutoProcessor.from_pretrained 이 ImportError 로
#   죽는다 (2026-08-19 실측). 모델 카드에는 안 적혀 있다.
# accelerate: from_pretrained(device_map=...) 경로에 필요.
# soundfile: A/B 스크립트가 fixture WAV 를 읽는 데 사용.
$UV pip install --python "$VENV/bin/python" \
    torch \
    'transformers>=5.13.0' \
    librosa \
    accelerate \
    numpy \
    soundfile

# 레포를 editable 로 넣지 않고 PYTHONPATH=src 로 쓴다 (다른 스크립트들과 동일 관례).
"$VENV/bin/python" - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__)

# 모델 로드 없이 심볼 존재만 확인 — 여기서 ImportError 가 나면 transformers 버전 문제다.
from transformers import AutoModelForRNNT, AutoProcessor, TextIteratorStreamer  # noqa: F401
print("AutoModelForRNNT / AutoProcessor / TextIteratorStreamer OK")
PY

echo "== nemo venv ready: $VENV"
echo "   모델 가중치(safetensors 2.55GB)는 첫 실행 시 ~/.cache/huggingface 로 받는다."
echo "   다음: bash scripts/local/asr_ab_wsl.sh"
