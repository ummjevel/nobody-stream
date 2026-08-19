#!/bin/bash
# WSL2에서 CosyVoice 3 추론용 venv 구성 (RTX 5090 = Blackwell 대응).
#
# 공식 requirements를 그대로 쓰지 않는 이유:
# - torch==2.3.1+cu121 고정은 sm_120(RTX 5090)을 지원하지 않음 → 최신 PyPI torch 사용
# - deepspeed/tensorrt/gradio 등은 학습·데모용이라 추론에 불필요
# - openai-whisper sdist는 uv 빌드 격리와 충돌 → setuptools 선설치 후 별도 설치
# - onnxruntime-gpu 1.18(azure feed)은 cuda11 계열이라 제외, CPU EP로 충분
#   (campplus 화자 임베딩 등 소형 모델에만 쓰임)
set -euo pipefail

UV=~/.local/bin/uv
COSY=~/CosyVoice
VENV=~/venvs/cosy

$UV venv "$VENV" --python 3.10 --clear

# gdown/matplotlib은 학습용처럼 보이지만 Matcha-TTS가 import 시점에 요구하므로 유지
grep -vE '^(--extra-index-url|deepspeed|tensorrt|gradio|tensorboard|openai-whisper|torch|torchaudio|onnxruntime)' \
    "$COSY/requirements.txt" > /tmp/cosy-reqs.txt
echo "onnxruntime==1.18.0" >> /tmp/cosy-reqs.txt

# torchcodec: torchaudio 2.9+의 오디오 로딩 백엔드 (시스템 ffmpeg 필요)
$UV pip install --python "$VENV/bin/python" -r /tmp/cosy-reqs.txt torch torchaudio torchcodec

# setuptools 81+는 pkg_resources 제거 → whisper sdist 빌드에 구버전 필요
$UV pip install --python "$VENV/bin/python" 'setuptools<81'
# --no-deps 필수: whisper의 triton<3 핀이 torch를 2.3.1(cu121, sm_120 미지원)로
# 다운그레이드시킨다. 런타임 의존성은 이미 위에서 충족(numba/numpy는 librosa가 설치).
$UV pip install --python "$VENV/bin/python" --no-deps --no-build-isolation openai-whisper==20231117
$UV pip install --python "$VENV/bin/python" tiktoken more-itertools

"$VENV/bin/python" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
EOF
echo "== cosy venv ready"
