# 다음에 할 일

바로 이어서 실행할 수 있도록 명령까지 적는다.
배경은 `docs/experiments.md`(결과·판정)와 `docs/measurement-lessons.md`(하네스 교훈)에 있다.

## 현재 상태 요약

- **채택**: CosyVoice `load_vllm` + `load_trt`(ctx=1). main에 병합됐고 **기본값은 off**다.
- 측정된 권장 구성: `configs/exp-a-trt1.local.yaml`
- RTF < 1 유지 최대 동시 세션: **약 10** (기준선은 단일 세션도 1.25로 실시간 미달이었다)
- 24세션은 어떤 구성으로도 불가능 (RTF 2.38)

### 환경 (WSL2 Ubuntu, RTX 5090 32GB)

| venv | 용도 |
|---|---|
| `~/venvs/vllm` | Qwen3-8B 서빙 (`~/serve_vllm.sh`) |
| `~/venvs/cosy` | 기준선 스택 (가속 없음) |
| `~/venvs/cosy-vllm` | **채택 구성**. CosyVoice + vLLM + TensorRT 런타임 + 서빙 의존성 |
| `~/venvs/stream` | 테스트/린트 (`pytest`, `ruff`) |
| `~/venvs/nemo` | 후보 B (Nemotron ASR). transformers 5.x라 다른 venv와 공존 불가 |

- 모델: `~/models/Fun-CosyVoice3-0.5B` (+ `vllm/` export, `flow.decoder.estimator.fp32.mygpu.plan` 1.33GB)
- 남은 실험 브랜치: `exp/b-nemotron-asr`, `exp/c-smart-turn`, `exp/d-local-agreement`

### 자주 쓰는 명령

```bash
# 구성 하나를 격리 측정 (스택 재기동 포함, 회차별 결과 + 편차 판정)
LABEL=<라벨> GPU_MEM_UTIL=0.55 REPEATS=3 SESSIONS="4 8 16" \
  REPO=<워크트리> COSY_VENV=~/venvs/cosy-vllm CONFIG=<config> \
  bash scripts/local/run_experiment_wsl.sh

bash scripts/local/stop_stack_wsl.sh          # GPU 회수까지 확인하고 반환
python scripts/local/summarize_runs.py <라벨>  # 회차 간 편차 + 판정 보류 표시
```

**측정은 항상 GPU 단독 직렬.** 워크트리는 코드 격리용이고, 동시에 재면 서로 GPU를 뺏어
latency가 오염된다 — 그게 정확히 우리가 재려는 값이다.

---

## 우선순위 1 — 판정을 막고 있는 것

### 1.1 CosyVoice speech token 샘플링 시드 고정

**왜 먼저인가**: RTF의 분모가 오디오 길이인데, 같은 문장에도 합성 길이가 흔들린다
(구성 간 13.2~20.8s). LLM 텍스트는 `temperature: 0.0` + seed로 고정했지만 CosyVoice의
speech token 샘플링은 시드가 안 걸려 있다. **RTF를 1 근처에서 판정하려면 필수다** —
10세션 1.05 / 11세션 0.94처럼 뒤집히는 구간이 실제로 나왔다.

- `~/CosyVoice/cosyvoice/utils/common.py`의 `set_all_random_seed` 계열을 어댑터에서
  호출할 수 있는지 확인 → `CosyVoice3TTS`에 `seed` 옵션 추가 → config 노출
- 검증: 같은 문장을 3회 합성해 오디오 길이가 동일한지

### 1.2 GPU 메모리 샘플링이 전부 `None`

`metrics/resources.py`가 의존성 없이도 안 깨지도록 설계된 탓에 **조용히 아무것도 기록하지
않고 있었다.** TRT 메모리 경합을 의심했을 때 정작 근거 데이터가 없었다.

- `pynvml`/`nvidia-ml-py` 유무를 확인하고, 없으면 `nvidia-smi` 폴링으로 폴백
- 둘 다 안 되면 **경고를 남길 것.** 조용한 `None`이 가장 나쁘다
- 검증: 측정 결과 JSON의 `resources.gpu_mem_gb.p50`이 채워지는지

### 1.3 `asr_final` 편차

12세션 이상에서 회차 간 편차가 20~136%까지 벌어진다. ASR은 이번 변경과 무관한
컴포넌트라 별도 원인이 있다. 고동시성 판정을 막고 있다.

- 의심: `num_workers: 4`와 세션 수의 상호작용, whisper 모델의 큐 대기
- `partial_interval_s: 999`라 발화당 전사가 1회뿐인데도 흔들린다는 점에서 큐잉 쪽이 유력

---

## 우선순위 2 — 미완인 후보

### 2.1 후보 B (Nemotron ASR) 속도 측정

**품질 게이트는 통과했다** (코퍼스 CER 5.39% → **0.00%**, 게이트 +2%p 대비 -5.39%p).
남은 건 `asr_final` 측정이다. 통과 임계값: 4세션 p50 `asr_final` ≤ **0.65s**,
또는 기준선 ±10% 이내이면서 ASR GPU 점유 2GB 이상 감소.

```bash
git worktree list                      # exp/b-nemotron-asr 워크트리 확인
# configs에 asr.backend: nemotron 블록을 켠 config를 만들고
LABEL=exp-b-nemotron REPO=<b-워크트리> COSY_VENV=~/venvs/nemo CONFIG=<config> \
  REPEATS=3 SESSIONS="1 2 4" bash scripts/local/run_experiment_wsl.sh
```

주의: **`~/venvs/nemo`에는 CosyVoice/서빙 의존성이 없을 가능성이 높다.** 후보 A에서
`~/venvs/cosy-vllm`에 `faster_whisper` → `whisper` → 버전 충돌로 세 번 연달아 터졌다.
`uv pip freeze --python ~/venvs/cosy` 목록에서 버전 핀을 떼고 미러링하는 방식으로 해결했다.

`load_s`도 확인할 것 — CER 게이트에서 whisper 5.2s 대비 **222.8s**였다. 가중치 다운로드가
섞였을 수 있으나, 캐시된 상태에서도 그렇다면 서버 기동 시간에 직접 영향을 준다.

### 2.2 후보 D는 조건부

헌장상 B가 게이트를 통과했으므로 측정하지 않는다. 다만 **B가 속도에서 탈락하면** D를 켠다.
그때는 `partial_interval_s`를 낮춰 partial을 켠 구성에서 재야 한다 —
현재 `999`에서는 발화당 전사가 1회뿐이라 LocalAgreement가 줄일 중복 디코딩이 없다.

---

## 우선순위 3 — 채택 구성을 남들도 쓸 수 있게

### 3.1 `setup_cosy_vllm.sh` 재현성 부채

지금 `~/venvs/cosy-vllm`은 **내가 수동으로 때운 상태**라 다른 사람이 재현할 수 없다.
스크립트가 CosyVoice + vLLM만 구성하고 파이프라인 나머지를 빠뜨린다.

- `faster-whisper openai fastapi uvicorn websockets silero-vad soundfile` 추가
- CosyVoice 의존성(`whisper`, `hyperpyyaml`, `matcha` 계열)은 버전 핀 없이 이름만 설치
  (핀을 그대로 쓰면 `lightning==2.2.4`가 새 torch와 충돌)
- torch/nvidia/vllm/transformers/numpy는 **제외**할 것 (vLLM의 핀을 깨면 sm_120이 깨진다)

### 3.2 가속을 기본값으로 올릴지 결정

지금은 기본 off다. 켜려면 `~/venvs/cosy-vllm`과 미리 빌드한 TRT plan이 있어야 해서,
기본값으로 켜면 그 환경이 없는 사람은 서버가 아예 뜨지 않는다. **3.1을 끝낸 뒤에 판단한다.**
참고로 `tests/test_cosyvoice3_options.py`가 "배포 config는 스위치가 꺼져 있어야 한다"를
강제하고 있으므로, 승격하려면 그 테스트도 함께 바꿔야 한다.

---

## 우선순위 4 — H100 (평일)

**A의 결과가 원래 계획을 바꿨다.** 지난 라운드에 잡았던 "TTS batching 실험"은
불필요해졌다 — 하려던 게 vLLM 배칭이었고 그게 이미 켜졌다. H100 시간은 다음에 쓴다.

1. **Qwen3-Omni E2E 트랙** — 여기서만 가능하다. `sbatch scripts/slurm/qwen3_omni_smoke.sbatch`
2. **더 높은 동시성 구간** — 5090에서 한계가 약 10세션이니, 10/50 세션은 H100에서 본다.
   `scripts/slurm/cascade_concurrency.sbatch`에 이 구성을 반영할 것
   (`load_vllm`/`load_trt`/`trt_concurrent: 1` + TRT plan 빌드 단계)
3. **TRT plan은 GPU별로 다시 빌드해야 한다** — 파일명이 `.mygpu.plan`인 이유다.
   H100에서 `scripts/local/build_cosy_trt.sh`를 먼저 돌릴 것

## 우선순위 5 — 다음 라운드 후보

- **C의 게이트 재설정** — CPU 추론 50ms는 홍보 수치를 보고 잡은 것이고 upstream은
  "대부분 100ms 이하"라고 말한다. 게이트를 현실적으로 다시 잡으면 Smart Turn v3는
  재평가 대상이다. 단 **판정 세트도 다시 만들어야 한다** — edge-tts는 미완결 발화도
  종결 억양으로 합성하는데 이 모델은 파형을 듣기 때문에, 지금 fixture는 모델에
  불리하게 편향돼 있다(upstream의 한국어 정확도는 96.96%).
- **TRT `trt_concurrent` 스윕** — 1에서 이미 큰 이득을 봤다. 2가 더 나은 구간이 있는지
  (컨텍스트당 활성화 3.72GB이므로 메모리와의 트레이드오프)
- **`load_trt`를 fp16으로** — upstream이 성능 문제를 경고하지만 실측한 적은 없다
