# Local scripts — WSL2 + RTX 5090 cascade 검증 환경

2026-08-14 세팅 완료. 전체 cascade(faster-whisper → vLLM Qwen3-8B → CosyVoice 3)가
이 박스의 WSL2 Ubuntu에서 end-to-end로 동작 확인됨.

## 환경 구성 (완료된 상태)

| 항목 | 위치 | 비고 |
|---|---|---|
| vLLM venv | `~/venvs/vllm` (WSL) | **uv 관리 py3.12** — 시스템 파이썬은 dev 헤더가 없어 inductor 컴파일 실패 |
| GPU 배분 | vLLM 0.62 + CosyVoice + whisper | 셋을 합쳐 약 29GB/32.6GB. vLLM을 0.75로 두면 whisper가 GPU에 못 올라간다 |
| CosyVoice venv | `~/venvs/cosy` (WSL) | py3.10, `setup_cosy_wsl.sh`로 재구성 가능 |
| nobody-stream venv | `~/venvs/stream` (WSL) | py3.12, `-e` 설치 (ASR/LLM 스모크용) |
| CosyVoice 레포 | `~/CosyVoice` (WSL) | `--recursive` 클론 (Matcha-TTS 서브모듈 포함) |
| CosyVoice 3 모델 | `~/models/Fun-CosyVoice3-0.5B` (WSL) | |
| Qwen3-8B | `~/.cache/huggingface` (WSL) | |
| 한국어 fixture | `fixtures/` (repo) | edge-tts 합성 (마이크 없이 생성) |

## 실행 순서

```bash
# 1. vLLM 서버 (WSL 터미널 1) — 모델 로드 수 분
bash scripts/local/serve_vllm_wsl.sh

# 2. 단독 스모크 (선택)
bash scripts/local/asr_smoke_wsl.sh   # whisper CPU int8 스트리밍 전사
bash scripts/local/llm_smoke_wsl.sh   # vLLM 한국어 스트리밍 + TTFT
bash scripts/local/tts_smoke_wsl.sh   # CosyVoice3 문장 스트리밍 합성 → out/tts_smoke.wav
bash scripts/local/vad_smoke_wsl.sh   # Silero VAD speech start/end (GPU 불필요)

# 3. 전체 cascade 단일 턴 벤치마크
bash scripts/local/run_cascade_wsl.sh   # → out/turn_out.wav + metrics JSON

# 4. Phase 2 세션 + barge-in (실컴포넌트)
bash scripts/local/session_smoke_wsl.sh # → out/session_out.wav + 히스토리 출력

# 5. WebSocket 서버 + 동시성 벤치 (터미널 2개)
bash scripts/local/serve_ws_wsl.sh                                    # 터미널 1
PYTHONPATH=src:benchmarks ~/venvs/cosy/bin/python \
    benchmarks/run_concurrency_bench.py --sessions 1 2 4 \
    --input fixtures/vad_ko.wav --url ws://localhost:8080/ws          # 터미널 2
```

로컬(5090)에서는 whisper가 CPU라 4세션 정도가 상한이다. 1/10/50은 H100에서.

## 후보 A — CosyVoice 가속 스위치 (docs/experiments.md)

`configs/cascade.local.yaml` 의 `tts.load_vllm` / `tts.load_trt` / `tts.trt_concurrent`.
baseline 은 셋 다 off 로 측정했으므로 커밋된 기본값은 off 를 유지한다.

```bash
# TRT: 엔진을 미리 빌드한다. 서버를 내린 상태에서만 (GPU를 크게 쓴다)
bash scripts/local/build_cosy_trt.sh                    # fp32 플랜 (upstream 권장)
bash scripts/local/build_cosy_trt.sh --install-runtime ~/venvs/cosy
# vLLM: ~/venvs/cosy 를 건드리지 않고 별도 venv 를 만든다
bash scripts/local/setup_cosy_vllm.sh --dry-run
bash scripts/local/setup_cosy_vllm.sh
COSY_VENV=~/venvs/cosy-vllm bash scripts/local/serve_ws_wsl.sh
```

주의점:
- 플랜 파일명이 `tts.fp16` 값에 묶인다(`flow.decoder.estimator.{fp16|fp32}.mygpu.plan`).
  빌드와 config 가 어긋나면 **서버 기동 중에** onnx→trt 재빌드가 시작돼 첫 측정이 오염된다.
- upstream 은 CosyVoice3(DiT)의 fp16 TRT 엔진 성능 문제를 경고한다. 공식 예제는
  `load_trt=True, fp16=False` 조합이다.
- `load_vllm` 은 첫 로드에서 `{model_dir}/vllm` 으로 가중치를 export 하고(1회성),
  vLLM 엔진이 `gpu_memory_utilization=0.2` 를 하드코딩으로 추가 선점한다.

`session_smoke_wsl.sh`는 "발화 → (답변 중) 끼어들기" fixture를 만들어 돌린다.
기대 결과: `turns=2 barge_ins=1`, 그리고 잘린 턴의 assistant 메시지가 실제
재생된 문장까지만 남는 것.

Windows에서 실행할 때는 `wsl -d Ubuntu -- bash -lc "tr -d '\r' < /mnt/c/.../script.sh > ~/s.sh && bash ~/s.sh"`
패턴 사용 (CRLF 제거 필수).

## 로컬 실측 기준값 (2026-08-14, warmup 후 / 세션 1개)

| 지표 | 값 | 해석 |
|---|---|---|
| asr_final | 0.26s | whisper GPU float16 |
| llm_ttft | 0.04s | vLLM, 세션이 늘어도 평평 |
| tts_ttfa | 4.85s | CosyVoice — e2e를 지배하는 구간 |
| e2e_response | 5.15s | 목표선 800ms와의 격차는 전부 TTS |

세션 수별 스케일링과 병목 분석은 `docs/roadmap.md`의 Phase 3 절 참고.
이 환경은 5090 한 장에 세 모델을 욱여넣은 구성이라 절대 수치보다 **세션 수에
따른 변화**를 보는 데 쓴다. H100 실측이 기준.

결과 표로 보기: `python scripts/local/show_concurrency.py results/concurrency_local.json`

## 트러블슈팅 로그 (해결된 것들)

- **vLLM "UVA is not available"**: WSL2 pin memory 기본 비활성 →
  `VLLM_WSL2_ENABLE_PIN_MEMORY=1` (serve 스크립트에 포함, 커널 4.19.121+ 필요)
- **vLLM nvcc 없음 (flashinfer JIT)**: sudo 불가라 CUDA toolkit 설치 불가 →
  `VLLM_USE_FLASHINFER_SAMPLER=0` (serve 스크립트에 포함)
- **vLLM inductor gcc 실패**: 시스템 py3.12에 Python.h 없음 → venv를
  `uv venv --managed-python`으로 생성 (헤더 동봉)
- **CosyVoice torch 2.3.1(cu121) 고정**: RTX 5090(sm_120) 미지원 → torch 핀 제거
  후 최신 PyPI torch. openai-whisper가 `triton<3` 핀으로 torch를 되돌리므로
  **`--no-deps`로 설치** (setup_cosy_wsl.sh에 반영)
- **`pkg_resources` 없음**: setuptools 81+에서 제거 → `setuptools<81` 고정
- **torchaudio 로딩 실패**: torchaudio 2.9+는 torchcodec 필요 (시스템 ffmpeg 필요)
- **CosyVoice3 행(hang)**: prompt_text에 `<|endofprompt|>` 마커 필수. 없으면 내부
  스레드가 죽고 tts()가 영원히 대기 → 어댑터가 자동 보정 + chunk timeout 방어
- **wetext 정규화 assert**: LLM이 낸 이모지 등에서 빈 입력 크래시 → 어댑터에서
  발화 불가 문자 제거 + `text_frontend=False` (한국어에 zh/en 정규화 불필요)
- **Qwen3 `<think>` 태그가 TTS로 읽힘**: `VLLMClient(enable_thinking=False)` 기본값으로
  `chat_template_kwargs`에서 차단
- **LLM이 마크다운 번호 목록을 출력**: TTS가 그대로 읽으려 든다 →
  `CascadePipeline` 기본 시스템 프롬프트에 "음성으로 읽히니 마크다운·목록 금지" 명시
- **whisper GPU 실행 실패 (`libcublas.so.12 not found`)**: ctranslate2는 CUDA 12
  런타임이 필요한데 torch는 cu13을 들고 온다 → `uv pip install nvidia-cublas-cu12
  nvidia-cudnn-cu12` 후 `LD_LIBRARY_PATH`에 site-packages의 nvidia 경로 추가
  (`serve_ws_wsl.sh`에 반영). **GPU 0.45s vs CPU int8 4.42s로 10배 차이**라
  초기에 CPU로 두었던 판단은 틀렸다.
- **동시 전사가 직렬화**: `WhisperModel(num_workers=1)` 기본값 탓. 4동시가 단일의
  3.95배 → `num_workers=4`로 2.12배. config에 `asr.num_workers`로 노출.
- **(미해결, 무해)** 스트림 종료 후 httpcore "generator didn't stop after athrow()"
  노이즈 — 측정/결과에 영향 없음

## 세션 스모크 실측 결과 (2026-08-14)

```
turns=2 barge_ins=1 chunks=15
user     : 안녕하세요. 요즘 밤에 잠들기가 어려운데 좋은 방법이 있을까요?
assistant: 잠들기 어려울 때는 다음과 같은 방법을 시도해보세요:   ← 재생된 문장까지만
user     : 아니요, 그것 말고 다른 방법은 없을까요?
assistant: 물론이죠. 아래 방법도 시도해보세요: ...
```
