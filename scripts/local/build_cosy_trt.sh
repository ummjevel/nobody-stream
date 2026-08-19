#!/bin/bash
# CosyVoice3 flow-matching decoder(DiT estimator)의 TensorRT 엔진을 미리 빌드한다.
# docs/experiments.md 후보 A(`load_trt`)의 선행 작업.
#
# 왜 미리 빌드하나:
#   upstream `CosyVoiceModel.load_trt()` 는 .plan 이 없으면 **모델 로드 도중에**
#   onnx→trt 변환을 시작한다(수 분~수십 분). 서버 기동 중에 그게 돌면 첫 세션의
#   tts_ttfa 가 통째로 오염되고, 실패해도 서버 로그 한복판에 묻힌다.
#   그래서 빌드를 분리해 성공/실패를 먼저 확정한다.
#
# 왜 cosyvoice 를 import 하지 않나:
#   변환에 필요한 건 onnx 파일과 입력 shape 프로파일뿐이다. 아래 build_trt() 는
#   `cosyvoice/utils/file_utils.py:convert_onnx_to_trt` + `cli/model.py:get_trt_kwargs`
#   를 그대로 옮긴 것이라 torch/CosyVoice 의존성 없이 tensorrt 만 있으면 돈다.
#   덕분에 서빙용 ~/venvs/cosy 를 건드리지 않고 별도 venv 에서 빌드할 수 있다.
#
# !! 주의 !!
#   - 이 스크립트는 **GPU 를 쓴다**(TensorRT 빌더가 커널을 실측해 고른다, workspace 4GB).
#     벤치마크 측정 중이거나 WS/vLLM 서버가 떠 있는 동안 돌리면 안 된다.
#   - 만들어진 .plan 은 TensorRT 버전 + GPU 아키텍처에 묶인다. 추론 쪽 venv 에 같은
#     버전의 tensorrt 가 없으면 로드되지 않는다 (`--install-runtime` 참고).
#   - RTX 5090 은 sm_120(Blackwell) 이다. DiT 그래프가 sm_120 에서 빌드에 실패하는 것이
#     이 후보의 알려진 리스크이므로, 실패하면 로그를 그대로 실험 기록에 남긴다.
set -euo pipefail

UV=${UV:-~/.local/bin/uv}
MODEL_DIR=${COSYVOICE_MODEL_DIR:-$HOME/models/Fun-CosyVoice3-0.5B}
# requirements.txt 의 핀과 동일하게 유지할 것. 버전이 바뀌면 .plan 을 다시 빌드해야 한다.
TRT_VERSION=${TRT_VERSION:-10.13.3.9}
BUILD_VENV=${BUILD_VENV:-$HOME/venvs/cosy-trt}

FP16=0
FORCE=0
INSTALL_RUNTIME=""
while [ $# -gt 0 ]; do
    case "$1" in
        # fp16 은 빌드 정밀도와 플랜 파일명을 동시에 바꾼다. upstream 은 CosyVoice3(DiT)
        # fp16 TRT 엔진에 성능 문제가 있다고 경고하고 공식 예제도 fp16=False 를 쓴다.
        # 반드시 config 의 tts.fp16 과 같은 값으로 빌드할 것 — 아니면 로드 시점에
        # 없는 파일명을 찾아 서버가 다시 빌드를 시작한다.
        --fp16) FP16=1; shift ;;
        --force) FORCE=1; shift ;;
        # 추론용 venv 에 같은 버전 tensorrt 를 설치한다 (예: --install-runtime ~/venvs/cosy).
        # 라이브 서버가 그 venv 를 쓰고 있으면 절대 실행하지 말 것.
        --install-runtime) INSTALL_RUNTIME="$2"; shift 2 ;;
        *) echo "usage: $0 [--fp16] [--force] [--install-runtime <venv>]" >&2; exit 2 ;;
    esac
done

if [ "$FP16" = "1" ]; then PREC=fp16; else PREC=fp32; fi
ONNX="$MODEL_DIR/flow.decoder.estimator.fp32.onnx"
PLAN="$MODEL_DIR/flow.decoder.estimator.$PREC.mygpu.plan"

log() { echo "[build_cosy_trt] $*"; }
fail() { echo "[build_cosy_trt][FAIL] $*" >&2; exit 1; }

# --- 라이브 프로세스 가드 -----------------------------------------------------
# 서빙 venv 로 뜬 파이썬이 있으면 GPU 가 이미 점유 중이라는 뜻이다.
if pgrep -fa "venvs/(cosy|vllm|stream)/bin/python" >/dev/null 2>&1; then
    pgrep -fa "venvs/(cosy|vllm|stream)/bin/python" >&2 || true
    if [ "${ALLOW_LIVE:-0}" != "1" ]; then
        fail "실행 중인 서버 프로세스가 있다. TRT 빌드는 GPU 를 크게 쓰므로 먼저 내릴 것.
       (정말 알고 돌리는 거라면 ALLOW_LIVE=1)"
    fi
    log "경고: 서버가 떠 있는데 ALLOW_LIVE=1 로 강행한다. 이 시점 측정치는 버릴 것."
fi

# --- 입력 확인 ---------------------------------------------------------------
[ -d "$MODEL_DIR" ] || fail "모델 디렉터리 없음: $MODEL_DIR (COSYVOICE_MODEL_DIR 확인)"
if [ ! -s "$ONNX" ]; then
    fail "onnx 없음: $ONNX
       Fun-CosyVoice3-0.5B 스냅샷에 동봉되어 있어야 한다. 없으면 GPU 를 쓰는
       export 를 먼저 돌려야 한다(모델 전체를 로드하므로 측정 중에는 금지):
         PYTHONPATH=~/CosyVoice:~/CosyVoice/third_party/Matcha-TTS \
           ~/venvs/cosy/bin/python ~/CosyVoice/cosyvoice/bin/export_onnx.py --model_dir $MODEL_DIR"
fi

# --- 멱등성 ------------------------------------------------------------------
if [ -s "$PLAN" ] && [ "$FORCE" != "1" ]; then
    log "이미 존재: $PLAN ($(stat -c %s "$PLAN") bytes) — 건너뜀 (--force 로 재빌드)"
else
    # 빌더 venv: 서빙 venv 를 오염시키지 않기 위해 분리한다.
    if [ ! -x "$BUILD_VENV/bin/python" ]; then
        log "빌더 venv 생성: $BUILD_VENV"
        eval "$UV" venv "$BUILD_VENV" --python 3.10
    fi
    if ! "$BUILD_VENV/bin/python" -c "import tensorrt" >/dev/null 2>&1; then
        log "tensorrt $TRT_VERSION 설치 (빌더 venv 전용)"
        eval "$UV" pip install --python "$BUILD_VENV/bin/python" \
            "tensorrt-cu12==$TRT_VERSION" \
            "tensorrt-cu12-bindings==$TRT_VERSION" \
            "tensorrt-cu12-libs==$TRT_VERSION" \
            || fail "tensorrt 설치 실패 — sm_120 지원 휠이 없으면 이 후보는 여기서 탈락이다"
    fi

    log "빌드 시작: $ONNX -> $PLAN (precision=$PREC)"
    log "  수 분~수십 분 걸린다. 중간에 죽으면 부분 파일이 남으므로 실패 시 지운다."
    TMP_PLAN="$PLAN.tmp.$$"
    if ! "$BUILD_VENV/bin/python" - "$ONNX" "$TMP_PLAN" "$FP16" <<'PY'
import sys

import tensorrt as trt

onnx_path, plan_path, fp16 = sys.argv[1], sys.argv[2], sys.argv[3] == "1"

# cosyvoice/cli/model.py:CosyVoiceModel.get_trt_kwargs 와 동일해야 한다.
# (min, opt, max) x (x, mask, mu, cond) — DiT estimator 의 동적 축은 seq_len 뿐이다.
INPUT_NAMES = ["x", "mask", "mu", "cond"]
MIN_SHAPE = [(2, 80, 4), (2, 1, 4), (2, 80, 4), (2, 80, 4)]
OPT_SHAPE = [(2, 80, 500), (2, 1, 500), (2, 80, 500), (2, 80, 500)]
MAX_SHAPE = [(2, 80, 3000), (2, 1, 3000), (2, 80, 3000), (2, 80, 3000)]

logger = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 32)  # 4GB
if fp16:
    config.set_flag(trt.BuilderFlag.FP16)

with open(onnx_path, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print("onnx parse error:", parser.get_error(i), file=sys.stderr)
        sys.exit("failed to parse onnx")

profile = builder.create_optimization_profile()
for name, lo, opt, hi in zip(INPUT_NAMES, MIN_SHAPE, OPT_SHAPE, MAX_SHAPE):
    profile.set_shape(name, lo, opt, hi)
config.add_optimization_profile(profile)

# upstream 은 입출력 텐서 dtype 까지 정밀도에 맞춰 바꾼다. 여기서 어긋나면
# 런타임에서 바인딩 dtype 불일치로 조용히 이상한 오디오가 나온다.
dtype = trt.DataType.HALF if fp16 else trt.DataType.FLOAT
for i in range(network.num_inputs):
    network.get_input(i).dtype = dtype
for i in range(network.num_outputs):
    network.get_output(i).dtype = dtype

engine_bytes = builder.build_serialized_network(network, config)
if engine_bytes is None:
    sys.exit("build_serialized_network returned None (sm_120 미지원이면 여기서 난다)")
with open(plan_path, "wb") as f:
    # TensorRT 10.x 의 build_serialized_network 는 bytes 가 아니라 IHostMemory 를
    # 돌려준다. 그대로 len()/write() 하면 TypeError 가 나는데, 엔진 빌드는 이미
    # 성공한 뒤라 "sm_120 미지원"으로 오독하기 쉽다 (실제로 한 번 그렇게 기록될 뻔했다).
    buf = bytes(memoryview(engine_bytes))
    f.write(buf)
print("serialized engine bytes:", len(buf))
PY
    then
        rm -f "$TMP_PLAN"
        fail "TensorRT 엔진 빌드 실패 (precision=$PREC).
       sm_120(Blackwell) 에서 DiT 그래프가 안 되는 경우가 여기에 해당한다.
       위 로그를 docs/experiments.md 후보 A 의 '탈락 시' 항목에 그대로 기록하고,
       load_vllm 단독 구성으로만 측정할 것."
    fi
    mv "$TMP_PLAN" "$PLAN"
    log "빌드 성공: $PLAN ($(stat -c %s "$PLAN") bytes)"
fi

# --- 추론 venv 에 런타임 설치 (선택) -------------------------------------------
if [ -n "$INSTALL_RUNTIME" ]; then
    [ -x "$INSTALL_RUNTIME/bin/python" ] || fail "venv 아님: $INSTALL_RUNTIME"
    if pgrep -fa "$INSTALL_RUNTIME/bin/python" >/dev/null 2>&1; then
        fail "$INSTALL_RUNTIME 로 실행 중인 프로세스가 있다. 서버를 내린 뒤 다시 실행할 것."
    fi
    log "tensorrt $TRT_VERSION 을 $INSTALL_RUNTIME 에 설치한다"
    # tensorrt-cu12 는 torch 를 의존하지 않으므로 sm_120 용 torch 핀은 유지된다.
    eval "$UV" pip install --python "$INSTALL_RUNTIME/bin/python" \
        "tensorrt-cu12==$TRT_VERSION" \
        "tensorrt-cu12-bindings==$TRT_VERSION" \
        "tensorrt-cu12-libs==$TRT_VERSION"
fi

cat <<EOF

== 다음 단계
1) config 의 tts.fp16 을 이 빌드와 같은 값($([ "$FP16" = 1 ] && echo true || echo false))으로 맞춘다.
   다르면 서버가 없는 파일명을 찾아 로드 중에 다시 빌드한다.
2) 추론 venv 에 tensorrt 가 있어야 한다:
   $0 --install-runtime ~/venvs/cosy   # 서버를 내린 상태에서만
3) configs/cascade.local.yaml 에서 load_trt: true (+ trt_concurrent 조정) 후 서버 재기동.
EOF
