#!/bin/bash
# CosyVoice3 `load_vllm` 용 venv 구성 (docs/experiments.md 후보 A).
#
# load_vllm 은 speech token 을 내는 내부 LLM(Qwen 0.5B)을 vLLM 엔진으로 바꾼다.
# 같은 프로세스 안에서 도는 in-process 엔진이라, vllm 이 **CosyVoice 를 돌리는 그 venv 안에**
# 있어야 한다. 그래서 별도 서버 venv(~/venvs/vllm, Qwen3-8B 용)로는 대체할 수 없다.
#
# !! 왜 ~/venvs/cosy 에 직접 설치하지 않나 !!
#   ~/venvs/cosy 는 지금 WebSocket 서버가 물고 있는 라이브 환경이다. vllm 은 torch/
#   transformers/numpy 를 자기 핀으로 끌어내리므로, 거기에 설치하면
#   (1) 돌고 있는 서버가 import 중간에 깨지고
#   (2) sm_120(RTX 5090) 을 지원하지 않는 torch 로 다운그레이드될 수 있다.
#       ~/venvs/cosy 의 torch 2.13.0+cu130 은 setup_cosy_wsl.sh 가 공식 requirements 의
#       torch==2.3.1+cu121 핀을 일부러 걷어내고 맞춰 놓은 것이다.
#   그래서 upstream README 의 "conda create --clone" 권고와 같은 방식으로
#   **새 venv(~/venvs/cosy-vllm)** 를 만든다. 이 스크립트는 ~/venvs/cosy 를 읽지도 쓰지도 않는다.
#
# 사용:
#   bash scripts/local/setup_cosy_vllm.sh --dry-run   # 무엇을 설치할지만 출력
#   bash scripts/local/setup_cosy_vllm.sh             # 실제 구성 (서버 내린 뒤 권장)
set -euo pipefail

UV=${UV:-~/.local/bin/uv}
COSY=${COSY:-$HOME/CosyVoice}
VENV=${COSY_VLLM_VENV:-$HOME/venvs/cosy-vllm}
# upstream README 기준 조합. vllm>=0.11.0(V1 engine) + transformers 4.57.1 + numpy 1.26.4.
# 0.10.x 는 upstream 이 "미검증"으로 명시했고, <0.9.0 은 CosyVoice 추론 자체가 안 된다.
VLLM_VERSION=${VLLM_VERSION:-0.11.0}
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-4.57.1}
NUMPY_VERSION=${NUMPY_VERSION:-1.26.4}

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

log() { echo "[setup_cosy_vllm] $*"; }
run() {
    if [ "$DRY" = "1" ]; then echo "  (dry-run) $*"; else eval "$@"; fi
}

log "대상 venv : $VENV   (라이브 ~/venvs/cosy 는 건드리지 않는다)"
log "vllm      : $VLLM_VERSION / transformers $TRANSFORMERS_VERSION / numpy $NUMPY_VERSION"

if [ "$DRY" != "1" ] && pgrep -fa "$VENV/bin/python" >/dev/null 2>&1; then
    echo "[setup_cosy_vllm][FAIL] $VENV 로 실행 중인 프로세스가 있다. 내리고 다시 실행할 것." >&2
    exit 1
fi

# 1) CosyVoice 기본 의존성 — setup_cosy_wsl.sh 와 동일한 필터를 쓴다.
#    (torch 핀 제거: sm_120 미지원 / tensorrt·gradio 등 학습·데모용 제외)
#    여기서는 torch 를 설치하지 않는다. vllm 이 자기 버전을 끌고 오게 두고,
#    그 torch 가 sm_120 을 지원하는지 마지막에 검증한다.
log "1) CosyVoice 의존성 (torch 제외)"
run "$UV venv '$VENV' --python 3.10"
run "grep -vE '^(--extra-index-url|deepspeed|tensorrt|gradio|tensorboard|openai-whisper|torch|torchaudio|onnxruntime|transformers|numpy)' '$COSY/requirements.txt' > /tmp/cosy-vllm-reqs.txt"
run "echo 'onnxruntime==1.18.0' >> /tmp/cosy-vllm-reqs.txt"
run "$UV pip install --python '$VENV/bin/python' -r /tmp/cosy-vllm-reqs.txt"

# 2) vllm — torch/torchaudio 를 함께 끌고 온다. 순서가 중요하다:
#    먼저 vllm 을 넣어 torch 를 확정한 뒤, torchcodec 처럼 torch 에 맞물린 것을 얹는다.
log "2) vllm + 호환 핀"
run "$UV pip install --python '$VENV/bin/python' 'vllm==$VLLM_VERSION' 'transformers==$TRANSFORMERS_VERSION' 'numpy==$NUMPY_VERSION'"
# torchaudio 2.9+ 는 torchcodec 백엔드를 요구한다(시스템 ffmpeg 필요). CosyVoice frontend 가
# load_wav 에서 쓰므로 없으면 prompt_wav 로딩에서 죽는다.
run "$UV pip install --python '$VENV/bin/python' torchaudio torchcodec"
# pkg_resources: setuptools 81+ 에서 제거됨 (CosyVoice 의존 일부가 아직 쓴다)
run "$UV pip install --python '$VENV/bin/python' 'setuptools<81'"

# 3) load_trt 와 함께 재려면 TensorRT 런타임도 이 venv 에 있어야 한다.
if [ "${WITH_TRT:-0}" = "1" ]; then
    log "3) tensorrt 런타임 (WITH_TRT=1)"
    run "$UV pip install --python '$VENV/bin/python' 'tensorrt-cu12==${TRT_VERSION:-10.13.3.9}' 'tensorrt-cu12-bindings==${TRT_VERSION:-10.13.3.9}' 'tensorrt-cu12-libs==${TRT_VERSION:-10.13.3.9}'"
else
    log "3) tensorrt 생략 (load_trt 도 같이 재려면 WITH_TRT=1)"
fi

if [ "$DRY" = "1" ]; then
    log "dry-run 종료 — 아무것도 설치하지 않았다."
    exit 0
fi

# 4) 검증: sm_120 지원 여부와 vllm import. 여기서 걸리면 후보 A 의 vLLM 경로는 탈락이다.
log "4) 검증"
"$VENV/bin/python" - <<'PY'
import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    print("device", torch.cuda.get_device_name(0), "capability", cap)
    archs = torch.cuda.get_arch_list()
    print("arch_list", archs)
    if "sm_{}{}".format(*cap) not in archs:
        raise SystemExit("이 torch 휠은 sm_{}{} 를 지원하지 않는다 — vLLM 경로 탈락".format(*cap))
import vllm
print("vllm", vllm.__version__)
PY

cat <<EOF

== 다음 단계
1) 최초 1회, CosyVoice 가 {model_dir}/vllm 으로 가중치를 export 한다(모델 로드 시점, 1회성).
   이 export 가 벤치마크 첫 세션에 섞이지 않도록 **버리는 로드를 먼저** 한 번 돌릴 것.
2) 어댑터가 vLLM ModelRegistry 에 CosyVoice2ForCausalLM 을 등록한다
   (upstream load_vllm() 은 등록하지 않는다 — src/nobody_stream/tts/cosyvoice3.py 참고).
3) configs/cascade.local.yaml 에서 load_vllm: true 로 두고,
   WS 서버를 이 venv 로 띄운다:  COSY_VENV=$VENV bash scripts/local/serve_ws_wsl.sh
   (serve_ws_wsl.sh 가 ~/venvs/cosy 를 하드코딩하고 있으면 그 줄을 바꿔야 한다)
4) GPU 예산 주의: upstream load_vllm() 은 gpu_memory_utilization=0.2 를 하드코딩한다.
   5090 32.6GB 에 Qwen3-8B(0.62) + whisper 가 이미 올라가 있으면 OOM 이 난다.
   vLLM 서버 쪽 --gpu-memory-utilization 을 먼저 낮출 것.
EOF
