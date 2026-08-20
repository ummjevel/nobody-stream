# Roadmap

첫 목표는 "서비스 하나 완성"이 아니라 **S2S serving playground**.
다음달 실제 업무 모델이 무엇이든 빠르게 적응할 수 있는 기반을 만든다.

## 선정 스택 (2026-08-14 확정, 한국어 기준)

| 트랙 | 구성 | config |
|---|---|---|
| Cascade | Silero VAD → faster-whisper large-v3-turbo → vLLM + Qwen3-8B → CosyVoice 3 (Fun-CosyVoice3-0.5B) | `configs/cascade.yaml` |
| E2E | Qwen3-Omni-30B-A3B-Instruct (vLLM-Omni; 단일 세션 BF16, 동시성은 FP8) | `configs/e2e.yaml` |

- E2E 선정 근거: 한국어 음성 출력 + 오픈 웨이트 + Apache-2.0 + 스트리밍 + 서빙 스택, 5개 조건의 교집합이 Qwen3-Omni 하나뿐.
- GPU 배치: H100 2장이면 Phase 1~2는 트랙별 1장(동시 A/B 벤치마크), Phase 3 동시성 실험만 TP=2 재배치. 1장이면 트랙 번갈아 측정.
- GPU 없을 때 한국어 E2E 기준선: gpt-realtime API (동일 `VoicePipeline` 래핑).

## Phase 1 — Streaming cascade (단일 세션)

```
Whisper / Faster-Whisper
   ↓ streaming
LLM (vLLM)
   ↓ streaming
TTS
```

- [x] `asr/`: faster-whisper 기반 chunked streaming ASR (partial + final)
- [x] `llm/`: vLLM OpenAI-compatible streaming client
- [x] `tts/`: CosyVoice 3 streaming TTS (Fun-CosyVoice3-0.5B)
- [x] `CascadePipeline`으로 파일 입력 → 오디오 출력 E2E 동작
- [x] `TurnMetrics`로 llm_ttft / tts_ttfa / e2e_response 측정 출력

2026-08-14 로컬(WSL2+RTX 5090)에서 한국어 전체 파이프라인 검증 완료
(`scripts/local/README.md`). latency 실측은 H100에서 (`scripts/slurm/`).

## Phase 2 — Conversational

- [x] `vad/`: Silero VAD → speech start/end 이벤트
- [x] barge-in: 사용자 발화 감지 시 진행 중인 LLM/TTS task cancel
- [x] cancel / truncate: 히스토리에 실제 재생된 부분까지만 반영
- [x] audio queue: 출력 오디오 버퍼링/재생 위치 추적
- [x] session state: `serving/VoiceSession` 턴 상태 머신
- [x] WebSocket 서버: `serving/app.py` 실시간 엔드포인트
      (WebRTC 대신 WebSocket인 이유는 `docs/architecture.md` 전송 계층 절 참고)
- [x] E2E S2S 어댑터 1종 (`s2s/`) — Qwen3-Omni (vLLM-Omni), 같은 벤치마크로 cascade와 비교
- [ ] E2E 어댑터 실서버 검증 (H100, `scripts/slurm/qwen3_omni_smoke.sbatch`)

2026-08-14 로컬 실측: barge-in 시나리오(발화 → 답변 중 끼어들기)가 실컴포넌트로
동작 확인됨. 잘린 턴의 히스토리에 실제 재생된 문장만 남는 것까지 검증
(`scripts/local/session_smoke_wsl.sh`).

## Phase 3 — Scale

- [x] 부하 테스트 하네스: `benchmarks/run_concurrency_bench.py` (N 세션 동시 실행)
- [x] latency profiling: 세션 수별 p50/p95 (`metrics/aggregate.py`)
- [x] GPU utilization / memory 트래킹 (`metrics/resources.py`)
- [ ] 1 / 10 / 50 세션 실측 (H100) — 로컬은 4 세션까지 검증
- [ ] batching 전략 실험: ASR/TTS batch vs. latency 트레이드오프
- [ ] TTS 동시성 개선 — 아래 실측에서 드러난 최우선 병목
- [ ] (선택) autoscaling / 멀티 GPU 시나리오 정리

### 2026-08-14 로컬 실측에서 드러난 것

RTX 5090 한 장에 vLLM(Qwen3-8B) + CosyVoice 3 + faster-whisper를 함께 올리고
WebSocket 세션을 1/2/4개 동시에 돌린 결과 (warmup 1회 제외, p50/p95 초):

| 세션 | asr_final | llm_ttft | tts_ttfa | e2e_response |
|---|---|---|---|---|
| 1 | 0.26 | 0.04 | 4.85 | 5.15 |
| 2 | 0.60 | 0.04 | 10.40 | 11.05 |
| 4 | 0.89 / 0.96 | 0.05 | 21.14 / 50.31 | 22.09 / 51.28 |

- **TTS가 유일한 동시성 병목이다.** `tts_ttfa`가 세션 수에 정비례해 늘고
  (4.85 → 10.40 → 21.14) e2e를 그대로 지배한다. 4세션에서는 p95가 p50의
  2배 이상으로 벌어져 tail이 무너진다.
- **LLM 서빙은 사실상 공짜다.** `llm_ttft`가 0.04초로 세션 수와 무관하게 평평하다
  — vLLM의 continuous batching이 제 역할을 한다.
- **ASR도 GPU에서는 저렴하다.** 4세션에서도 1초 미만. 단 `num_workers=1`이면
  ctranslate2가 요청을 직렬화한다 (4동시가 단일의 3.95배 → `num_workers=4`에서 2.12배).
- **콜드 스타트를 분리해야 한다.** warmup 없이 재면 첫 세션 `asr_final`이
  12.6초로 튄다(이후 0.26초). 벤치마크에 `--warmup`을 넣은 이유.

→ Phase 3에서 먼저 볼 것은 **TTS batching과 인스턴스 다중화**. LLM 쪽 최적화는
우선순위가 낮다.

## nobody-flux와의 관계

- `core/interfaces.py`의 시그니처를 바꿀 때는 양쪽 레포에 동시 반영
- 벤치마크 fixture와 지표 정의 공유 → Edge vs Server 비교 표 작성이 최종 산출물

## 실험 라운드 기록 (2026-08-19)

- `docs/experiments.md` — 후보별 임계값과 판정 결과
- `docs/measurement-lessons.md` — 하네스 결함 5건과 오독할 뻔한 사례 3건
- `docs/next-steps.md` — 다음에 바로 이어서 할 일 (명령 포함)
